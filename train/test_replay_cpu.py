"""CPU test of replay credit inside verl-agent: real WebShop env workers and verl-agent's own rollout
loop, with a scripted random policy in place of the LLM.

Checks that every restored state reproduces the logged prompt token by token (with more branches per
goal seed than workers of that seed, so branches queue), that forced branches run, that the replay
rows have the batch's layout, and that the advantages land on the right rows after GRPO; then the replay2, replay3,
replay4 and replay5 (subtree credit) options.
Run from the verl-agent root with its env: python /path/to/test_replay_cpu.py MODEL_PATH
"""
import copy
import json
import os
import re
import sys
import time
import traceback

import numpy as np
import ray
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from verl import DataProto
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
from agent_system.environments import make_envs
from agent_system.multi_turn_rollout import TrajectoryCollector
from agent_system.replay import WebshopReplay
from agent_system.replay.webshop_replay import PRODUCT, step_advantages

ACTIONS = re.compile(r"^'(search\[<your query>\]|click\[[^\n]*\])',$", flags=re.M)


class ScriptedPolicy:
    """Stands in for actor_rollout_wg: a random admissible action, in the <think>/<action> format."""
    world_size = 2

    def __init__(self, tokenizer, response_length, seed=0):
        self.tok, self.R, self.rng = tokenizer, response_length, np.random.RandomState(seed)

    def act(self, prompt):
        actions = ACTIONS.findall(prompt)
        a = actions[self.rng.randint(len(actions))] if actions else 'click[back to search]'
        if a.startswith('search'):
            task = re.search(r'Your task is to: (.*?)\.\n', prompt).group(1).split()
            a = 'search[' + ' '.join(self.rng.choice(task, size=min(4, len(task)), replace=False)) + ']'
        return f'<think>scripted</think><action>{a}</action>'

    def generate_sequences(self, batch):
        prompts, pmask = batch.batch['input_ids'], batch.batch['attention_mask']
        texts = [self.act(t) for t in self.tok.batch_decode(prompts, skip_special_tokens=True)]
        ids = [self.tok.encode(t)[:self.R] for t in texts]
        resp = torch.full((len(ids), self.R), self.tok.pad_token_id, dtype=torch.long)
        rmask = torch.zeros_like(resp)
        for i, x in enumerate(ids):
            resp[i, :len(x)], rmask[i, :len(x)] = torch.tensor(x), 1
        attn = torch.cat([pmask, rmask], dim=1)
        pos = torch.clamp(torch.cumsum(attn, dim=1) - 1, min=0)
        return DataProto.from_single_dict({'prompts': prompts, 'responses': resp,
                                           'input_ids': torch.cat([prompts, resp], dim=1),
                                           'attention_mask': attn, 'position_ids': pos})


def config(model):
    c = OmegaConf.load('verl/trainer/config/ppo_trainer.yaml')
    c.data.update(train_batch_size=4, val_batch_size=1, max_prompt_length=4096, max_response_length=64,
                  return_raw_chat=True)
    c.env.update(env_name='Webshop', max_steps=15, history_length=2, seed=0)
    c.env.rollout.n = 4
    c.algorithm.replay.update(enable=True, n_traj=4, max_states=2, n_cand=3, confirm=2, dump='/tmp/replay_dump_test.jsonl')
    c.actor_rollout_ref.model.path = model
    return c


def main(model):
    t0 = time.time()
    import agent_system.replay.webshop_replay as wr
    print('replay code:', wr.__file__)
    ray.init(num_cpus=4, include_dashboard=False)
    cfg = config(model)
    tok = AutoTokenizer.from_pretrained(model)
    envs, _ = make_envs(cfg)
    collector = TrajectoryCollector(config=cfg, tokenizer=tok)
    policy = ScriptedPolicy(tok, cfg.data.max_response_length)
    n = cfg.data.train_batch_size
    gen_batch = DataProto.from_single_dict({'input_ids': torch.zeros(n, 1, dtype=torch.long),
                                            'raw_prompt': np.array([None] * n, dtype=object),
                                            'data_source': np.array(['webshop'] * n, dtype=object)})
    batch = collector.multi_turn_loop(gen_batch=gen_batch, actor_rollout_wg=policy, envs=envs, is_train=True)
    print(f'rollout: {len(batch)} step rows, {len(set(batch.non_tensor_batch["traj_uid"]))} trajectories, '
          f'{time.time() - t0:.0f} s')

    if os.path.exists(cfg.algorithm.replay.dump):
        os.remove(cfg.algorithm.replay.dump)
    replay = WebshopReplay(cfg, tok, collector, envs)
    orig_branches = replay._branches

    def branches(slots, *a):  # pretend the first round-1 branch succeeded, to exercise round 2
        orig_branches(slots, *a)
        if slots and slots[0]['force'] is None:
            slots[0]['won'] = True
    replay._branches = branches

    batch0 = copy.deepcopy(batch)
    n0 = len(batch)
    dtypes = {k: v.dtype for k, v in batch.non_tensor_batch.items()}
    batch, m = replay.run(batch, policy, {})
    print({k: v for k, v in m.items()})
    for src, got in replay.mismatches[:3]:
        a, b = tok.decode(src, skip_special_tokens=True), tok.decode(got, skip_special_tokens=True)
        j = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
        print(f'--- prompt mismatch at char {j} of {len(a)} / {len(b)}\nlogged:   ...{a[max(0, j - 300):j + 300]!r}\n'
              f'restored: ...{b[max(0, j - 300):j + 300]!r}')
    assert m['replay/states'] > 0 and m['replay/restore_fail'] == 0, 'restore did not reproduce the logged prompt'
    assert m['replay/rows_added'] == m['replay/states'] * cfg.algorithm.replay.n_cand
    assert m['replay/branches'] >= m['replay/states'] * cfg.algorithm.replay.n_cand + cfg.algorithm.replay.confirm
    assert len(batch) == n0 + m['replay/rows_added']
    nt = batch.non_tensor_batch
    assert all(v.dtype == dtypes[k] for k, v in nt.items() if k in dtypes), 'replay rows changed a column dtype'
    bad = [k for k in dtypes if {type(x) for x in nt[k][n0:]} - {type(x) for x in nt[k][:n0]}]
    assert not bad, 'replay rows have other element types: ' + '; '.join(
        f'{k} logged {sorted({type(x).__name__ for x in nt[k][:n0]})} replay {sorted({type(x).__name__ for x in nt[k][n0:]})}'
        for k in bad)
    for i in range(len(batch)):  # what apply_invalid_action_penalty does to each row
        nt['is_action_valid'][i].astype(np.float32)

    # GRPO as in the trainer, then the replay advantages
    R = cfg.data.max_response_length
    mask = batch.batch['attention_mask'][:, -R:].float()
    last = mask.sum(-1).long() - 1
    scores = torch.zeros_like(mask)
    scores[torch.arange(len(batch)), last] = torch.tensor([float(x) for x in nt['episode_rewards']])
    adv, _ = compute_grpo_outcome_advantage(scores, mask, nt['uid'], nt['traj_uid'])
    batch.batch['advantages'], batch.batch['response_mask'] = adv.clone(), mask
    batch = replay.apply(batch)
    for i in range(len(batch)):
        want = adv[i]
        if nt['replay_key'][i]:
            v = float(nt['replay_adv'][i]) * mask[i]
            want = v if nt['replay_row'][i] else adv[i] + v
        assert torch.allclose(batch.batch['advantages'][i], want)
    keyed = [i for i in range(n0) if nt['replay_key'][i]]
    assert len(keyed) == m['replay/states']
    assert np.allclose(step_advantages([0, 0, 0]), 0) and step_advantages([0, 1, 1, 0])[1] > 0
    d = [json.loads(x) for x in open(cfg.algorithm.replay.dump)]
    assert len(d) == m['replay/states'] and all(len(x['cands']) == cfg.algorithm.replay.n_cand for x in d)
    print('dump example:', json.dumps(d[0])[:600])
    print(f'default options OK: {len(keyed)} replayed states, {int(m["replay/rows_added"])} rows added, '
          f'{time.time() - t0:.0f} s')

    # credit=product, min_samples, drop_zero on the same rollout
    os.remove(cfg.algorithm.replay.dump)
    cfg.algorithm.replay.update(credit='product', min_samples=3, drop_zero=True)
    replay = WebshopReplay(cfg, tok, collector, envs)
    orig_branches = replay._branches
    replay._branches = branches
    batch, m = replay.run(batch0, policy, {})
    print({k: v for k, v in m.items()})
    nt = batch.non_tensor_batch
    assert m['replay/restore_fail'] == 0 and len(batch) == n0 + m['replay/rows_added']
    assert all(float(x) != 0 for x in nt['replay_adv'][n0:]), 'drop_zero added a zero-advantage row'
    d = [json.loads(x) for x in open(cfg.algorithm.replay.dump)]
    succ = [x for x in d if any(w for o in x['outcomes'].values() for w in o)]
    assert succ and all(len(o) >= 3 for x in succ for o in x['outcomes'].values()), 'min_samples not met'
    for x in d:  # product credit: a branch that ended on a winning product counts as a success
        won = {p for a in x['outcomes'] for w, p in zip(x['outcomes'][a], x['products'][a]) if w and p}
        for a in x['outcomes']:
            want = np.mean([bool(w) or p in won for w, p in zip(x['outcomes'][a], x['products'][a])])
            assert abs(x['q'][a] - want) < 1e-9
    print(f'OK: {len(succ)} states with a success, {int(m["replay/rows_added"])} rows added, {time.time() - t0:.0f} s')

    # replay3: fresh logged branches, enumerated products, Q - V, replace, zero after flip, forced rows
    os.remove(cfg.algorithm.replay.dump)
    cfg.algorithm.replay.update(credit='won', min_samples=3, drop_zero=True, logged_sample=False, enum_products=4,
                                norm='mean', scale='batch', combine='replace', zero_after_flip=True,
                                forced_rows=True, drop_invalid=True, max_states=3, flip_gap=0.2)
    replay = WebshopReplay(cfg, tok, collector, envs)
    orig_branches = replay._branches

    def branches3(slots, *a):  # first policy branch and first forced product branch of round 1 "won"
        orig_branches(slots, *a)
        if slots and slots[0]['force'] is None:
            slots[0]['won'] = True
            seen = set()
            for s in slots:
                st = id(s['state'])
                if s['force'] is not None and PRODUCT.match(s['force']) and st not in seen and s['force'] != s['state']['logged_acts'][0]:
                    s['won'] = True
                    seen.add(st)
    replay._branches = branches3

    # page products and action swap on a logged product-choice row
    nt0 = batch0.non_tensor_batch
    pi = next((i for i in range(n0) if PRODUCT.match(nt0['env_action'][i])), None)
    if pi is not None:
        page = replay._page_products(batch0.batch['prompts'][pi])
        assert nt0['env_action'][pi] in page, (nt0['env_action'][pi], page)
        alt = next(a for a in page + ['click[b000000000]'] if a != nt0['env_action'][pi])
        row = {k: batch0.batch[k][pi] for k in batch0.batch.keys()}
        new = replay._with_action(row, alt)
        P = row['prompts'].shape[-1]
        acts, valids = replay.projection_f([tok.decode(new['responses'], skip_special_tokens=True)])
        assert acts[0] == alt and valids[0], (acts, tok.decode(new['responses']))
        assert torch.equal(new['input_ids'][:P], row['input_ids'][:P]) and torch.equal(new['input_ids'][P:], new['responses'])
        assert int(new['attention_mask'][P:].sum()) == int((new['responses'] != tok.pad_token_id).sum())
        assert torch.equal(new['attention_mask'][:P], row['attention_mask'][:P])
        print(f'swap OK: {nt0["env_action"][pi]} -> {alt}; page has {len(page)} products')

    batch, m = replay.run(copy.deepcopy(batch0), policy, {})
    print({k: v for k, v in m.items()})
    nt = batch.non_tensor_batch
    assert m['replay/restore_fail'] == 0 and len(batch) == n0 + m['replay/rows_added']
    assert m['replay/alt_actions'] > 0 and m['replay/flips_zeroing'] > 0 and m['replay/rows_zeroed'] > 0
    d = [json.loads(x) for x in open(cfg.algorithm.replay.dump)]
    scale = m['replay/scale']
    for x in d:
        on = [x['q'][x['logged']]] + [x['q'][c['act']] for c in x['cands']]
        base = np.mean(on)
        assert abs(x['adv_logged'] - (x['q'][x['logged']] - base) * scale) < 1e-9
        for c in x['cands']:
            assert abs(c['adv'] - (x['q'][c['act']] - base) * scale) < 1e-9
        assert x['logged'] in x['forced'], 'logged action must get a fresh forced branch'
        if PRODUCT.match(x['logged']):
            assert len(x['forced']) > 1 and all(PRODUCT.match(a) for a in x['forced'])
        # no reused logged branch: the logged action has only fresh branches (forced + its policy samples + top-ups)
        n_fresh = 1 + sum(c['act'] == x['logged'] for c in x['cands'])
        assert len(x['outcomes'][x['logged']]) >= n_fresh
        if any(any(o) for o in x['outcomes'].values()):
            assert all(len(o) >= 3 for o in x['outcomes'].values()), 'min_samples not met'
    keyed = [i for i in range(n0) if nt['replay_key'][i]]
    assert all(nt['replay_op'][i] == 'set' for i in keyed)
    zeroed = [i for i in range(n0) if nt['replay_op'][i] == 'zero']
    assert all(bool(nt['is_action_valid'][i]) for i in zeroed)
    assert all(nt['replay_op'][i] == 'set' and float(nt['replay_adv'][i]) != 0 for i in range(n0, len(batch)))
    assert all(nt['is_action_valid'][i] for i in range(n0, len(batch))), 'drop_invalid added an invalid row'
    nt_ = nt
    for i in range(len(batch)):
        nt_['is_action_valid'][i].astype(np.float32)
    R = cfg.data.max_response_length
    mask = batch.batch['attention_mask'][:, -R:].float()
    last = mask.sum(-1).long() - 1
    scores = torch.zeros_like(mask)
    scores[torch.arange(len(batch)), last] = torch.tensor([float(x) for x in nt['episode_rewards']])
    adv, _ = compute_grpo_outcome_advantage(scores, mask, nt['uid'], nt['traj_uid'])
    adv = adv - 0.5 * mask  # make GRPO advantages nonzero so 'zero' is visible
    batch.batch['advantages'], batch.batch['response_mask'] = adv.clone(), mask
    batch = replay.apply(batch)
    for i in range(len(batch)):
        op = nt['replay_op'][i]
        want = {'set': float(nt['replay_adv'][i]) * mask[i], 'zero': torch.clamp(adv[i], min=0.0)}.get(op, adv[i])
        assert torch.allclose(batch.batch['advantages'][i], want), (i, op)
    print(f'replay3 OK: {len(keyed)} states, {len(zeroed)} rows zeroed, {int(m["replay/rows_added"])} rows added '
          f'({int(m.get("replay/forced_rows", 0))} forced), scale {scale:.2f}, {time.time() - t0:.0f} s')

    # replay4: only failed trajectories of groups with a success, V over every tried action, GRPO + replay
    if 'mixed_only' not in cfg.algorithm.replay:
        print('no replay4 options in this code, skipped')
        return
    os.remove(cfg.algorithm.replay.dump)
    cfg.algorithm.replay.update(mixed_only=True, base='all', combine='add', n_traj=16, enum_topup=False)
    replay = WebshopReplay(cfg, tok, collector, envs)
    orig_branches = replay._branches
    replay._branches = branches3
    b4 = copy.deepcopy(batch0)
    nt = b4.non_tensor_batch
    trajs = {}
    for i in range(n0):
        trajs.setdefault(nt['traj_uid'][i], []).append(i)
    groups = list(dict.fromkeys(nt['uid'][:n0]))
    won_traj = {}
    for g in groups[::2]:  # one trajectory of every other group "won" (the scripted policy never wins)
        u = next(u for u, rows in trajs.items() if nt['uid'][rows[0]] == g)
        won_traj[g] = u
        for i in trajs[u]:
            nt['episode_rewards'][i] = type(nt['episode_rewards'][i])(10.0)
    want_failed = {u for u, rows in trajs.items() if nt['uid'][rows[0]] in won_traj and u not in won_traj.values()}
    batch, m = replay.run(b4, policy, {})
    print({k: v for k, v in m.items()})
    nt = batch.non_tensor_batch
    assert m['replay/restore_fail'] == 0 and m['replay/states'] > 0 and len(batch) == n0 + m['replay/rows_added']
    assert m['replay/failed_candidates'] == len(want_failed), (m['replay/failed_candidates'], len(want_failed))
    keyed = [i for i in range(n0) if nt['replay_key'][i]]
    assert keyed and all(nt['traj_uid'][i] in want_failed for i in keyed), 'replayed a trajectory outside mixed groups'
    assert all(nt['replay_op'][i] == 'add' for i in keyed)
    d = [json.loads(x) for x in open(cfg.algorithm.replay.dump)]
    scale = m['replay/scale']
    for x in d:
        base = np.mean(list(x['q'].values()))  # V over every tried action, enumerated products too
        assert abs(x['adv_logged'] - (x['q'][x['logged']] - base) * scale) < 1e-9
        for c in x['cands']:
            assert abs(c['adv'] - (x['q'][c['act']] - base) * scale) < 1e-9
        onpol = {x['logged']} | {c['act'] for c in x['cands']}
        for a, o in x['outcomes'].items():  # enum_topup=False: a losing enumerated product keeps its one branch
            if a not in onpol and not any(o):
                assert len(o) == 1, (a, o)
            if any(any(v) for v in x['outcomes'].values()) and (a in onpol or any(o)):
                assert len(o) >= 3, 'min_samples not met'
    for i in range(len(batch)):
        nt['is_action_valid'][i].astype(np.float32)
    mask = batch.batch['attention_mask'][:, -R:].float()
    last = mask.sum(-1).long() - 1
    scores = torch.zeros_like(mask)
    scores[torch.arange(len(batch)), last] = torch.tensor([float(x) for x in nt['episode_rewards']])
    adv, _ = compute_grpo_outcome_advantage(scores, mask, nt['uid'], nt['traj_uid'])
    adv = adv - 0.5 * mask
    batch.batch['advantages'], batch.batch['response_mask'] = adv.clone(), mask
    batch = replay.apply(batch)
    for i in range(len(batch)):
        op = nt['replay_op'][i]
        v = float(nt['replay_adv'][i]) * mask[i]
        want = {'set': v, 'add': adv[i] + v, 'zero': torch.clamp(adv[i], min=0.0)}.get(op, adv[i])
        assert torch.allclose(batch.batch['advantages'][i], want), (i, op)
    assert 'ppo_num_mini_batches' not in batch.meta_info, 'match_updates is off by default'
    print(f'replay4 OK: {len(want_failed)} failed trajectories in mixed groups, {len(keyed)} states, '
          f'{int(m["replay/rows_added"])} rows added ({int(m.get("replay/forced_rows", 0))} forced), {time.time() - t0:.0f} s')

    # replay5: subtree credit (the later steps of the branches become rows), rows spread over the batch, trajectories
    # round-robin over tasks, forced rows credited on their <action> only (same mixed-group rollout as replay4)
    if 'tree' not in cfg.algorithm.replay:
        print('no replay5 options in this code, skipped')
        return
    from agent_system.replay.webshop_replay import round_robin, interleave_order
    rng = np.random.RandomState(1)
    groups = [['a1', 'a2', 'a3'], ['b1'], ['c1', 'c2']]
    for k in range(7):
        got = round_robin(groups, k, rng)
        cnt = [sum(x[0] == g for x in got) for g in 'abc']
        assert len(got) == min(k, 6) and all(c >= max(cnt) - 1 or c == len(g) for c, g in zip(cnt, groups)), (k, got)
    o = interleave_order(5, 2)
    assert sorted(o) == list(range(7)) and [j for j in o if j < 5] == list(range(5)) and o[0] < 5 and o[-1] < 5, o
    # match_updates: the patched actor cuts a rank's rows into a fixed number of near-equal mini-batches
    from verl.workers.actor.dp_actor import mini_batch_sizes
    from tensordict import TensorDict
    for n, k in [(852, 15), (508, 13), (100, 15), (40, 64), (10, 1)]:
        s = mini_batch_sizes(n, k, 2)
        assert sum(s) == n and len(s) == min(k, n // 2) and max(s) - min(s) <= 2 and all(x % 2 == 0 for x in s), (n, k, s)
    parts = TensorDict({'a': torch.arange(852)}, batch_size=[852]).split(mini_batch_sizes(852, 15, 2))
    assert len(parts) == 15 and torch.equal(torch.cat([p['a'] for p in parts]), torch.arange(852))
    os.remove(cfg.algorithm.replay.dump)
    tree_w = 0.5
    cfg.algorithm.replay.update(tree=True, tree_w=tree_w, mix_rows=True, pick='per_task', forced_action_only=True,
                                match_updates=64)
    replay = WebshopReplay(cfg, tok, collector, envs)
    orig_branches = replay._branches
    replay._branches = branches3
    b5 = copy.deepcopy(batch0)
    nt = b5.non_tensor_batch
    for u in won_traj.values():
        for i in trajs[u]:
            nt['episode_rewards'][i] = type(nt['episode_rewards'][i])(10.0)
    logged_order = [(nt['traj_uid'][i], int(nt['step_idx'][i])) for i in range(n0)]
    batch, m = replay.run(b5, policy, {})
    print({k: v for k, v in m.items()})
    nt = batch.non_tensor_batch
    assert m['replay/restore_fail'] == 0 and len(batch) == n0 + m['replay/rows_added']
    added = [i for i in range(len(batch)) if nt['replay_row'][i]]
    logged = [i for i in range(len(batch)) if not nt['replay_row'][i]]
    assert len(logged) == n0 and len(added) == m['replay/rows_added']
    # mix_rows: the logged rows keep their order, the added rows are spread over the batch
    assert [(nt['traj_uid'][i], int(nt['step_idx'][i])) for i in logged] == logged_order, 'mix_rows reordered the logged rows'
    half = len(batch) // 2
    assert len(added) < 2 or (min(added) < half <= max(added)), 'added rows were not spread over the batch'
    assert all(nt['traj_uid'][i] in want_failed for i in logged if nt['replay_key'][i]), 'replayed a trajectory outside mixed groups'
    tree_rows = [i for i in added if nt['replay_tree'][i]]
    assert m['replay/tree_rows'] > 0 and len(tree_rows) == m['replay/tree_rows'], (m['replay/tree_rows'], len(tree_rows))
    assert not any(nt['replay_tree'][i] for i in logged), 'a logged row is marked as a tree row'
    steps = {}
    for i in tree_rows:  # each branch's rows stay in step order (GiGPO's discounted returns read them in batch order)
        steps.setdefault(nt['traj_uid'][i], []).append(int(nt['step_idx'][i]))
    assert all(s == sorted(s) and len(set(s)) == len(s) for s in steps.values()), 'a branch has its rows out of order'
    bad = [k for k in dtypes if {type(nt[k][i]) for i in added} - {type(nt[k][i]) for i in logged}]
    assert not bad, f'added rows have other element types: {bad}'
    # forced_action_only: forced rows (the only ones with replay_from > 0) credit only from their '<action>' on
    forced = [i for i in added if int(nt['replay_from'][i]) > 0]
    assert all(not nt['replay_tree'][i] for i in forced)
    for i in forced:
        f, resp = int(nt['replay_from'][i]), batch.batch['responses'][i]
        head, tail = tok.decode(resp[:f], skip_special_tokens=True), tok.decode(resp[f:], skip_special_tokens=True)
        assert '<action>' not in head and '<action>' in tail[:10] and '</think' in head, (head, tail)
    assert len(forced) == m.get('replay/forced_rows', 0), (len(forced), m.get('replay/forced_rows'))
    d = {x['key']: x for x in map(json.loads, open(cfg.algorithm.replay.dump))}
    scale, w = m['replay/scale'], cfg.algorithm.replay.step_advantage_w
    by_key = {}
    for i in tree_rows:
        x = d[nt['replay_key'][i]]
        by_key.setdefault(x['key'], []).append(i)
        assert nt['replay_op'][i] == 'set' and int(nt['step_idx'][i]) > x['t'], (i, nt['step_idx'][i], x['t'])
        a = float(nt['replay_adv'][i]) / (w * tree_w * scale)  # = won - Q(first action) of its branch
        assert any(abs(a - e['adv']) < 1e-9 for e in x['tree']), (a, x['tree'])
        assert (a > 0) == (float(nt['episode_rewards'][i]) > 0), 'tree advantage sign does not match the branch outcome'
    for key, x in d.items():  # every informative branch contributes its valid later steps, one traj_uid per branch
        rows = by_key.get(key, [])
        assert len(rows) == sum(e['later_valid'] for e in x['tree']), (key, len(rows), x['tree'])
        assert len({nt['traj_uid'][i] for i in rows}) == sum(e['later_valid'] > 0 for e in x['tree'])
        for e in x['tree']:  # the group of e's first action has both outcomes and >= 2 branches
            o = x['outcomes'][e['act']]
            assert len(o) >= 2 and 0 < np.mean(o) < 1 and abs(e['adv'] - (float(e['won']) - np.mean(o))) < 1e-9, (e, o)
    for i in range(len(batch)):
        nt['is_action_valid'][i].astype(np.float32)
    mask = batch.batch['attention_mask'][:, -R:].float()
    last = mask.sum(-1).long() - 1
    scores = torch.zeros_like(mask)
    scores[torch.arange(len(batch)), last] = torch.tensor([float(x) for x in nt['episode_rewards']])
    adv, _ = compute_grpo_outcome_advantage(scores, mask, nt['uid'], nt['traj_uid'])
    adv = adv - 0.5 * mask
    batch.batch['advantages'], batch.batch['response_mask'] = adv.clone(), mask
    batch = replay.apply(batch)
    for i in range(len(batch)):
        op = nt['replay_op'][i]
        v = float(nt['replay_adv'][i]) * mask[i]
        v[:int(nt['replay_from'][i])] = 0.0
        want = {'set': v, 'add': adv[i] + v, 'zero': torch.clamp(adv[i], min=0.0)}.get(op, adv[i])
        assert torch.allclose(batch.batch['advantages'][i], want), (i, op)
    for i in forced:
        assert torch.all(batch.batch['advantages'][i][:int(nt['replay_from'][i])] == 0), 'a forced row kept credit on its <think>'
    assert batch.meta_info.get('ppo_num_mini_batches') == -(-n0 // 64), (batch.meta_info, n0)  # GRPO's step count
    print(f'replay5 OK: {len(tree_rows)} tree rows from {int(m["replay/tree_branches"])} branches in '
          f'{int(m["replay/tree_groups"])} groups, {len(forced)} forced rows credited on <action> only, '
          f'{int(m["replay/rows_added"])} rows added in all, {time.time() - t0:.0f} s')


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Exception:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)  # do not wait for the Ray env workers to shut down
