"""Replay credit for WebShop training.

After each rollout, a few failed trajectories are replayed: the exact state at their earliest search /
product-choice steps is restored (reset to the same goal, re-execute the logged actions, rebuild the
same prompt; checked token by token against the logged prompt), the current policy samples
`n_cand` actions there, and the policy plays each branch to the end. Actions whose first branch
succeeds get `confirm` more branches. The branch success rate Q(a) of each action gives a step-level
advantage at that state, normalised over the sampled actions and the logged one (same form as
GiGPO's step advantage, but over counterfactual branches from one state rather than over states that
happen to coincide):

    logged row:  advantage = episode advantage (GRPO) + w * step advantage
    branch rows: advantage = w * step advantage   (added to the batch; they are policy samples)

Options (all off by default = the setting of the first comparison):
    credit=product  a branch counts as a success if it won or ended on a product some branch won with
                    from this state: the replayed steps choose the search / product, so losing later on
                    the options must not count against them (in the first runs half of the losing
                    branches had bought the same product as a winning one)
    min_samples=m   at states with a success, every action (the logged one too) gets m branches, so no
                    action is judged on one branch while the others get confirm + 1
    drop_zero       branch rows with step advantage 0 are not added

replay3 options (the "is the signal itself useful" run, cost not matched):
    logged_sample=False  the logged action's Q comes only from fresh forced branches; the logged branch
                    is not reused (it was selected for failing)
    enum_products=K at product-choice states, also force one branch for each of the first K products on
                    the page (late in training the policy samples the logged product ~95% of the time)
    norm=mean       advantage = (Q(a) - V(s)) * scale, V = mean Q over the on-policy samples (logged + policy
                    samples); no division by the per-state std, so 1 win of 4 is not worth as much as 4 of 4
    scale=batch     scale = 1 / std of episode success over the batch (GRPO units); or a number
    combine=replace the logged row gets the replay advantage instead of GRPO + replay advantage
    zero_after_flip when an alternative beats the logged action by flip_gap and the logged run never got back
                    onto a winning product, the later (valid) rows of that run lose their GRPO penalty
    forced_rows     with norm=mean: enumerated actions with positive advantage that the policy did not sample
                    become rows too (the policy's reasoning at the state, action swapped); off-policy
    drop_invalid    policy-sample rows with an invalid action are not added (their penalty would be lost)

replay4 options (replay3f replayed half its states on tasks no branch could solve, and at product states the
policy samples the logged product ~4.5 of 5 times, so Q(logged) = V and the logged row got advantage 0):
    mixed_only      replay only failed trajectories whose group (same task) has a success
    base=all        with norm=mean: V = mean Q over every action tried at the state, the enumerated
                    products too (default on_policy: logged + policy samples)
    enum_topup=False min_samples tops up only the on-policy actions and the enumerated products that won;
                    an enumerated product that lost its one branch keeps it (in the first replay4 check a
                    third of all branches were top-ups of such products, all of them lost)

Usage in the trainer: `batch, metrics = replay.run(batch, ...)` right after the rollout,
`batch = replay.apply(batch)` right after compute_advantage.
"""
import json
import re
import uuid
from collections import defaultdict, deque
from types import SimpleNamespace

import numpy as np
import ray
import torch

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.utils.dataset.rl_dataset import collate_fn
from agent_system.memory import SimpleMemory
from agent_system.environments.env_manager import WebshopEnvironmentManager
from agent_system.multi_turn_rollout.utils import to_list_of_dict

PRODUCT = re.compile(r'^click\[b0[0-9a-z]{8}\]$')


def is_decision(action):
    """Search queries and product choices: where 85% of the decisive mistakes were in our study."""
    return action.startswith('search[') or bool(PRODUCT.match(action))


def last_product(actions):
    p = None
    for a in actions:
        if PRODUCT.match(a):
            p = a
    return p


def step_advantages(values, eps=1e-6):
    """(v - mean) / std over one state's samples; all zero if they are all equal."""
    v = np.asarray(values, dtype=np.float64)
    std = v.std(ddof=1) if len(v) > 1 else 0.0
    return np.zeros_like(v) if std < eps else (v - v.mean()) / (std + eps)


class WebshopReplay:
    def __init__(self, config, tokenizer, collector, envs):
        self.cfg = config.algorithm.replay
        self.tokenizer = tokenizer
        self.collector = collector
        self.workers = envs.envs._workers  # the training env workers, idle between rollouts
        self.worker_seeds = envs.envs._worker_seeds
        self.projection_f = envs.projection_f
        self.max_steps = config.env.max_steps
        self.rng = np.random.RandomState(config.env.seed)
        # used only for its prompt-building methods, so prompts are built exactly as in the rollout
        self.fmt = WebshopEnvironmentManager.__new__(WebshopEnvironmentManager)
        self.fmt.config = config
        self.mismatches = []  # (logged prompt ids, restored prompt ids) of failed restores, for debugging
        self.calls = 0

    # ---------------------------------------------------------------- prompts
    def _format(self, task, raw_obs):
        self.fmt.tasks = [task] * len(raw_obs)
        return self.fmt.format_obs(raw_obs)

    def _text(self, task, records, obs, info):
        """Prompt at the current step; records = [(formatted obs, env action)] of the earlier steps."""
        self.fmt.tasks = [task]
        self.fmt.memory = SimpleMemory()
        self.fmt.memory.reset(batch_size=1)
        for o, a in records:
            self.fmt.memory.store({'text_obs': [o], 'action': [a]})
        return self.fmt.build_text_obs([obs], [info], init=not records)[0]

    def _generate(self, slots, actor_rollout_wg, meta_info):
        n = len(slots)
        gen = SimpleNamespace(non_tensor_batch={
            'raw_prompt': np.array([None] * n, dtype=object),
            'data_source': np.array([s['data_source'] for s in slots], dtype=object)})
        obs = {'text': [s['text'] for s in slots], 'anchor': [s['obs'] for s in slots]}
        rows = [self.collector.preprocess_single_sample(item=i, gen_batch=gen, obs=obs) for i in range(n)]
        batch = DataProto.from_single_dict(collate_fn(rows), meta_info=meta_info)
        pop = [k for k in ('raw_prompt_ids', 'raw_prompt') if k in batch.non_tensor_batch]
        batch_input = batch.pop(batch_keys=['input_ids', 'attention_mask', 'position_ids'], non_tensor_batch_keys=pop)
        batch_input.meta_info = meta_info
        padded, pad_size = pad_dataproto_to_divisor(batch_input, actor_rollout_wg.world_size)
        output = unpad_dataproto(actor_rollout_wg.generate_sequences(padded), pad_size=pad_size)
        return batch.union(output)

    # ---------------------------------------------------------------- branches
    def _restore(self, slots):
        results = ray.get([self.workers[s['w']].restore.remote(s['goal_idx'], s['prefix']) for s in slots])
        for s, r in zip(slots, results):
            if r is None:  # the logged prefix ended the episode: cannot happen for a logged state
                s['done'], s['bad'] = True, True
                continue
            obs_list, info_list = r
            s['task'] = self.fmt.extract_task([obs_list[0]])[0]
            fobs = self._format(s['task'], obs_list)
            s['records'] = list(zip(fobs[:-1], s['prefix']))
            s['obs'], s['info'], s['t'] = fobs[-1], info_list[-1], len(s['prefix'])
            s['text'] = self._text(s['task'], s['records'], s['obs'], s['info'])

    def _advance(self, slots, actor_rollout_wg, meta_info, stats):
        """One step of every running slot. At its first step a slot either samples from the policy
        (its row at the replayed state is kept) or takes s['force']."""
        sampled = [s for s in slots if not (s['fresh'] and s['force'] is not None)]
        if sampled:
            batch = self._generate(sampled, actor_rollout_wg, meta_info)
            stats['llm_calls'] += len(sampled)
            texts = self.tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)
            actions, valids = self.projection_f(list(texts))
            rows = to_list_of_dict(batch) if any(s['fresh'] for s in sampled) else None
            for k, s in enumerate(sampled):
                s['act'] = actions[k]
                if s['fresh']:
                    if not np.array_equal(rows[k]['prompts'].numpy(), s['src_prompt']):
                        s['done'], s['bad'] = True, True  # restored prompt differs from the logged one
                        self.mismatches.append((s['src_prompt'], rows[k]['prompts'].numpy()))
                    s['row'], s['valid'], s['first_act'] = rows[k], valids[k], actions[k]
        for s in slots:
            if s['fresh'] and s['force'] is not None:
                s['act'] = s['first_act'] = s['force']
            s['fresh'] = False
        slots = [s for s in slots if not s['done']]
        results = ray.get([self.workers[s['w']].step.remote(s['act']) for s in slots])
        for s, (obs, _, done, info) in zip(slots, results):
            s['records'].append((s['obs'], s['act']))
            s['t'] += 1
            s['obs'], s['info'] = self._format(s['task'], [obs])[0], info
            if done or s['t'] >= self.max_steps:
                s['done'], s['won'] = True, bool(info.get('won', False))
            else:
                s['text'] = self._text(s['task'], s['records'], s['obs'], s['info'])

    def _branches(self, slots, actor_rollout_wg, meta_info, stats):
        """Play every slot to the end of its episode. A slot needs a worker with the seed of the worker
        that logged its trajectory; waiting slots start as soon as such a worker is free, and all
        running slots share each generation call."""
        free, queue = defaultdict(list), defaultdict(deque)
        for w, seed in enumerate(self.worker_seeds):
            free[seed].append(w)
        for s in slots:
            assert s['goal_seed'] in free, f"no env worker with seed {s['goal_seed']}"
            queue[s['goal_seed']].append(s)
        running = []
        while running or any(queue.values()):
            start = []
            for seed, q in queue.items():
                while q and free[seed]:
                    s = q.popleft()
                    s.update(w=free[seed].pop(), done=False, bad=False, won=False, fresh=True)
                    start.append(s)
            self._restore(start)
            running += start
            self._advance([s for s in running if not s['done']], actor_rollout_wg, meta_info, stats)
            for s in running:
                if s['done']:
                    free[s['goal_seed']].append(s['w'])
            running = [s for s in running if not s['done']]
        stats['branches'] += len(slots)

    # ---------------------------------------------------------------- replay3 helpers
    def _page_products(self, prompt_ids):
        """Product links on the current page, in page order, read from the admissible-action list of the
        logged prompt (the same list the policy saw)."""
        text = self.tokenizer.decode(prompt_ids, skip_special_tokens=True)
        block = text.rsplit('Your admissible actions of the current situation are:', 1)[-1].split('\n].', 1)[0]
        out = []
        for a in re.findall(r"'(click\[[^\]\n]*\])',", block):
            a = a.lower()
            if PRODUCT.match(a) and a not in out:
                out.append(a)
        return out

    def _with_action(self, row, action):
        """Tensors of `row` (a policy sample at the replayed state) with its <action> replaced by
        `action`; the reasoning text is kept. None if the new response does not fit."""
        P, R = row['prompts'].shape[-1], row['responses'].shape[-1]
        n_old = int(row['attention_mask'][P:].sum())
        text = self.tokenizer.decode(row['responses'][:n_old], skip_special_tokens=True)
        new, k = re.subn(r'<action>.*?</action>', f'<action>{action}</action>', text, count=1, flags=re.S)
        if not k:
            new = text + f'<action>{action}</action>'
        ids = self.tokenizer.encode(new, add_special_tokens=False)
        last = int(row['responses'][n_old - 1]) if n_old else None
        if last is not None and last in self.tokenizer.all_special_ids:
            ids.append(last)  # the end-of-turn token the policy emitted
        if len(ids) > R:
            return None
        pad = self.tokenizer.pad_token_id
        resp = torch.full((R,), pad, dtype=row['responses'].dtype)
        resp[:len(ids)] = torch.tensor(ids, dtype=row['responses'].dtype)
        attn = row['attention_mask'].clone()
        attn[P:] = 0
        attn[P:P + len(ids)] = 1
        out = dict(row)
        out.update(responses=resp, input_ids=torch.cat([row['prompts'], resp]), attention_mask=attn)
        return out

    # ---------------------------------------------------------------- public
    def run(self, batch, actor_rollout_wg, meta_info):
        cfg, nt = self.cfg, batch.non_tensor_batch
        n = len(batch)
        nt['replay_key'] = np.array([''] * n, dtype=object)
        nt['replay_row'] = np.array([False] * n, dtype=object)
        nt['replay_adv'] = np.array([0.0] * n, dtype=object)
        nt['replay_op'] = np.array([''] * n, dtype=object)  # add | set | zero, read by apply()
        logged_sample = cfg.get('logged_sample', True)
        n_enum = int(cfg.get('enum_products', 0))
        norm = cfg.get('norm', 'std')
        combine = cfg.get('combine', 'add')

        trajs = defaultdict(dict)  # traj_uid -> {step: row}
        for i in range(n):
            trajs[nt['traj_uid'][i]][int(nt['step_idx'][i])] = i
        won = lambda rows: float(nt['episode_rewards'][rows[0]]) > 0
        solved = {nt['uid'][rows[0]] for rows in trajs.values() if won(rows)}  # groups with a success
        failed = [u for u, rows in trajs.items() if not won(rows)
                  and (not cfg.get('mixed_only', False) or nt['uid'][rows[0]] in solved)]
        chosen = [failed[j] for j in self.rng.permutation(len(failed))[:cfg.n_traj]]

        scale = cfg.get('scale', 1.0)
        if scale == 'batch':  # Q differences in GRPO units: 1 / std of episode success over the batch
            succ = [float(nt['episode_rewards'][rows[0]]) > 0 for rows in trajs.values()]
            scale = 1.0 / max(float(np.std(succ, ddof=1)) if len(succ) > 1 else 0.0, 0.25)
        scale = float(scale)

        states = []
        for u in chosen:
            rows, picked = trajs[u], 0
            for t in sorted(rows):
                i = rows[t]
                if picked == cfg.max_states:
                    break
                if t < self.max_steps - 1 and bool(nt['is_action_valid'][i]) and is_decision(nt['env_action'][i]):
                    prefix = [nt['env_action'][rows[s]] for s in range(t)]
                    states.append(dict(row=i, t=t, prefix=prefix, key=f'{u}:{t}', uid=u,
                                       logged_acts=[nt['env_action'][rows[s]] for s in sorted(rows) if s >= t]))
                    picked += 1

        stats = defaultdict(float)
        stats['trajectories'], stats['states'] = len(chosen), len(states)
        stats['failed_candidates'] = len(failed)
        stats['scale'] = scale

        def branch_outcome(s):
            return float(s['won']), last_product(r[1] for r in s.get('records', [])[s['state']['t']:])

        def slot(st, force=None):
            i = st['row']
            return dict(state=st, force=force, prefix=st['prefix'], goal_seed=int(nt['goal_seed'][i]),
                        goal_idx=int(nt['goal_idx'][i]), data_source=nt['data_source'][i],
                        src_prompt=batch.batch['prompts'][i].numpy())

        # round 1: n_cand policy samples per state, one branch each; optionally one forced branch for the
        # logged action (instead of reusing the logged branch, which was selected for failing) and for
        # every product on the page (the policy rarely samples a second product)
        round1 = []
        for st in states:
            orig = nt['env_action'][st['row']]
            forced = [] if logged_sample else [orig]
            if n_enum and PRODUCT.match(orig):
                forced += [a for a in self._page_products(batch.batch['prompts'][st['row']])[:n_enum] if a != orig]
            st['forced'] = forced
            round1 += [slot(st) for _ in range(cfg.n_cand)] + [slot(st, force=a) for a in forced]
        self._branches(round1, actor_rollout_wg, meta_info, stats)
        for st in states:
            mine = [s for s in round1 if s['state'] is st]
            st['slots'] = [s for s in mine if s['force'] is None]  # policy samples: these become rows
            st['ok'] = not any(s['bad'] for s in mine)
            stats['restore_fail'] += not st['ok']
            outcomes = defaultdict(list)  # action -> [(won, last product clicked)] of its branches
            if logged_sample:
                outcomes[nt['env_action'][st['row']]].append((0.0, last_product(st['logged_acts'])))  # the logged branch, which failed
            for s in mine:
                outcomes[s['first_act']].append(branch_outcome(s))
            st['outcomes'] = outcomes
            stats['alt_actions'] += len(set(outcomes) - {nt['env_action'][st['row']]})

        # round 2: confirm every action whose branch succeeded; with min_samples, top up every action
        # at a state with a success
        round2 = []
        for st in states:
            if not st['ok'] or not any(w for o in st['outcomes'].values() for w, _ in o):
                continue
            onpol = {nt['env_action'][st['row']]} | {s['first_act'] for s in st['slots']}
            for a, o in st['outcomes'].items():
                won_any = any(w for w, _ in o)
                k = cfg.confirm if won_any else 0
                m = cfg.get('min_samples', 0) if (cfg.get('enum_topup', True) or a in onpol or won_any) else 0
                round2 += [slot(st, force=a) for _ in range(max(k, m - len(o)))]
        self._branches(round2, actor_rollout_wg, meta_info, stats)
        for s in round2:
            s['state']['outcomes'][s['force']].append(branch_outcome(s))

        self.calls += 1
        dump = open(cfg.dump, 'a') if cfg.get('dump') else None  # one JSON line per replayed state, for analysis
        new_rows, zero = [], set()
        for st in states:
            if not st['ok']:
                continue
            won_products = {p for o in st['outcomes'].values() for w, p in o if w and p}
            if cfg.get('credit', 'won') == 'product':
                q = {a: float(np.mean([w or p in won_products for w, p in o])) for a, o in st['outcomes'].items()}
            else:
                q = {a: float(np.mean([w for w, _ in o])) for a, o in st['outcomes'].items()}
            orig = nt['env_action'][st['row']]
            stats['states_with_success'] += max(q.values()) > 0
            alt = max((v for a, v in q.items() if a != orig), default=0.0)
            stats['flips'] += alt >= 0.75
            on_policy = [q[orig]] + [q[s['first_act']] for s in st['slots']]
            if norm == 'std':
                adv = step_advantages(on_policy)
                adv_of = None
            else:  # Q(a) - V(s), V = mean Q over the on-policy samples (logged + policy samples), in GRPO units
                base = float(np.mean(list(q.values()) if cfg.get('base', 'on_policy') == 'all' else on_policy))
                adv_of = {a: (v - base) * scale for a, v in q.items()}
                adv = np.array([adv_of[orig]] + [adv_of[s['first_act']] for s in st['slots']])
            # the decision at t is to blame and the logged run never got back onto a winning product:
            # the later steps of the logged run could not have saved it, so they keep no penalty
            lost = not (last_product(st['logged_acts']) in won_products)
            flip = alt - q[orig] >= cfg.get('flip_gap', 0.5)
            zeroed = []
            if cfg.get('zero_after_flip', False) and flip and lost:
                zeroed = [j for t, j in trajs[st['uid']].items() if t > st['t']]
                zero.update(zeroed)
            stats['flips_zeroing'] += bool(zeroed)
            i = st['row']
            if dump is not None:
                dump.write(json.dumps(dict(
                    call=self.calls, key=st['key'], goal_seed=int(nt['goal_seed'][i]), goal_idx=int(nt['goal_idx'][i]),
                    t=st['t'], task=st['slots'][0].get('task'), prefix=list(st['prefix']), logged=orig,
                    logged_traj=[nt['env_action'][j] for _, j in sorted(trajs[st['uid']].items())],
                    outcomes={a: [w for w, _ in o] for a, o in st['outcomes'].items()},
                    products={a: [p for _, p in o] for a, o in st['outcomes'].items()}, q=q, adv_logged=float(adv[0]),
                    forced=st['forced'], adv_of=adv_of, flip=bool(flip), lost=bool(lost), zeroed=len(zeroed),
                    cands=[dict(act=s['first_act'], won=bool(s['won']), adv=float(a), branch=[r[1] for r in s['records'][st['t']:]],
                                text=self.tokenizer.decode(s['row']['responses'], skip_special_tokens=True))
                           for s, a in zip(st['slots'], adv[1:])])) + '\n')
            nt['replay_key'][i], nt['replay_adv'][i] = st['key'], cfg.step_advantage_w * adv[0]
            nt['replay_op'][i] = 'set' if combine == 'replace' else 'add'
            state_uid = str(uuid.uuid4())

            def add_row(s_row, act, valid, won, a):
                row = {k: s_row[k] for k in batch.batch.keys()}
                over = dict(uid=state_uid, traj_uid=str(uuid.uuid4()), step_idx=st['t'], env_action=act,
                            is_action_valid=bool(valid), active_masks=True, rewards=0.0,
                            episode_rewards=10.0 * won, anchor_obs=s_row.get('anchor_obs', nt['anchor_obs'][i]),
                            replay_key=st['key'], replay_row=True, replay_adv=cfg.step_advantage_w * a, replay_op='set')
                for k in nt:  # same element types as the logged rows (np.bool_, not bool: the trainer calls .astype)
                    x = nt[k][i]
                    row[k] = (type(x)(over[k]) if isinstance(x, (np.generic, int, float)) else over[k]) if k in over else x
                new_rows.append(row)

            for s, a in zip(st['slots'], adv[1:]):
                if cfg.get('drop_zero', False) and a == 0:
                    continue
                if cfg.get('drop_invalid', False) and not s['valid']:
                    stats['dropped_invalid'] += 1
                    continue
                add_row(s['row'], s['first_act'], s['valid'], s['won'], a)
            if cfg.get('forced_rows', False) and adv_of is not None:
                # enumerated actions the policy did not sample but that beat V(s): the policy's own
                # reasoning at this state with the better action swapped in
                sampled = {orig} | {s['first_act'] for s in st['slots']}
                tmpl = next((s['row'] for s in st['slots'] if s['valid']), None)
                for act in st['forced']:
                    if act in sampled or adv_of[act] <= 0 or tmpl is None:
                        continue
                    r = self._with_action(tmpl, act)
                    if r is None:
                        stats['forced_too_long'] += 1
                        continue
                    add_row(r, act, True, q[act] > 0, adv_of[act])
                    stats['forced_rows'] += 1
        for j in zero:
            if nt['replay_op'][j] == '' and bool(nt['is_action_valid'][j]):  # keep the invalid-action penalty
                nt['replay_op'][j] = 'zero'
        stats['rows_zeroed'] = sum(nt['replay_op'][j] == 'zero' for j in zero)
        stats['rows_added'] = len(new_rows)
        if dump is not None:
            dump.close()

        if new_rows:
            batch = DataProto.concat([batch, DataProto.from_single_dict(collate_fn(new_rows), meta_info=batch.meta_info)])
        return batch, {f'replay/{k}': float(v) for k, v in stats.items()}

    @staticmethod
    def apply(batch):
        """Overwrite / add the replay step advantages after compute_advantage.
        op add: GRPO + replay; set: replay only; zero: GRPO with its penalty removed (max(adv, 0))."""
        nt = batch.non_tensor_batch
        if 'replay_key' not in nt:
            return batch
        adv, mask = batch.batch['advantages'], batch.batch['response_mask']
        before = adv.clone()
        keyed = nt['replay_key'] != ''
        if 'replay_op' in nt:
            ops = np.where(keyed & (nt['replay_op'] == ''), 'add', nt['replay_op'])
        else:
            ops = np.where(keyed, np.where(nt['replay_row'].astype(bool), 'set', 'add'), '')
        for i in np.nonzero(ops != '')[0]:
            v = float(nt['replay_adv'][i]) * mask[i]
            if ops[i] == 'set':
                adv[i] = v
            elif ops[i] == 'add':
                adv[i] = adv[i] + v
            elif ops[i] == 'zero':
                adv[i] = torch.clamp(adv[i], min=0.0)
        batch.batch['advantages'] = adv
        batch.batch['returns'] = adv.clone()
        # DIAG: how much of the token-mean policy-gradient weight sum |A| comes from replay
        m = mask.float()
        added = nt['replay_row'].astype(bool)
        orig = ~added
        def S(a, rows):
            r = torch.as_tensor(np.asarray(rows, dtype=bool))
            return float((a[r].abs() * m[r]).sum()) if r.any() else 0.0
        def nz(a, rows):
            r = torch.as_tensor(np.asarray(rows, dtype=bool))
            return int(((a[r].abs() * m[r]).sum(-1) > 0).sum()) if r.any() else 0
        is_set = orig & (ops == 'set'); is_add = orig & (ops == 'add'); is_zero = ops == 'zero'
        d = dict(rows=len(adv), orig_rows=int(orig.sum()), added_rows=int(added.sum()), tokens=float(m.sum()),
                 tok_added=float(m[torch.as_tensor(added)].sum()),
                 S_after=S(adv, np.ones(len(adv), bool)), S_grpo_orig=S(before, orig), S_after_orig=S(adv, orig),
                 S_added=S(adv, added), S_set_before=S(before, is_set), S_set_after=S(adv, is_set),
                 S_add_after=S(adv, is_add), S_zero_before=S(before, is_zero), S_zero_after=S(adv, is_zero),
                 change_orig=S(adv - before, orig), n_set=int(is_set.sum()), n_zero=int(is_zero.sum()),
                 nz_grpo_orig=nz(before, orig), nz_added=nz(adv, added), nz_set_after=nz(adv, is_set))
        print('REPLAY_DIAG ' + json.dumps(d), flush=True)
        return batch
