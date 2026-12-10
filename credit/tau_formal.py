"""Formal tau-bench retail ground truth and replay (pre-registered: results/tau_retail_formal/PREREGISTRATION.md).

Steps are 1-based: step j is the logged agent action in state s_{j-1}, leading to s_j (s_T: the failed end, value 0).
Value draws: from s_t the agent and the simulated user are sampled afresh until the episode ends (V(s_j) is the value of
the logged action at step j: the database is deterministic and the logged user replies are replayed exactly).
Candidate actions at s_{j-1}, shared by the ground truth and the methods, generated once per state and cached:
  policy     distinct actions among K = 8 agent samples at s_{j-1} (at most 2 plain replies), minus the logged action
  lookup     read-only lookups of entities already in the conversation but not yet looked up: get_order_details for
             order ids, get_user_details for user ids, get_product_details for product ids
  at most 20 candidates, policy ones first.
Alternative draws: from s_{j-1}, take the candidate, then sample agent and user afresh.

Ground truth (gt): candidate steps j: V(s_j) <= 0.25 and the mean of V(s_j) .. V(s_{j+4}) <= 0.25 (16 draws per state).
Scan the first 6 candidate steps in order; every candidate gets 4 draws, those with >= 2 wins 12 more; a flip needs one
with >= 12 of 16. Earliest flip = the first scanned step with a flip.
Replay (method): the same candidate rule on its own value curve with 2 draws per state (phase mv, reps 0-1); at each of
its first 6 candidate steps, one draw per candidate; a winning candidate continues until 6 wins (accept) or 2 losses
(reject); after an accepted candidate, fresh draws of V(s_j) until 6 losses (accept) or 3 wins (reject). Blame = the
first step with both accepted; else its first candidate step; else none. Phases keep ground truth and methods apart.

Usage:
  python3 tau_formal.py sample --source PILOT_DIR --out DIR [--n-mixed 24] [--n-fail 10] [--bar 8]
  python3 tau_formal.py run --tau-dir DIR --source PILOT_DIR --out DIR --agent-url URL --user-url URL --shard i/n
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import threading
import traceback

from tau_retail import ContextOverflow, Retail, stable_seed

GT_V, M_V = 16, 4
CAP = 6
K_PROP, MAX_RESPOND, MAX_CANDS = 8, 2, 20
LOST, WINDOW = 0.25, 5
SAMPLE_SEED = 20261207


def key(row):
    return '%03d-%d' % (row['task'], row['k'])


def write_json(path, obj):
    tmp = path.with_name('%s.%d.%d.tmp' % (path.name, os.getpid(), threading.get_ident()))
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + '\n')
    tmp.replace(path)


def load_rows(source):
    return {key(r): r for r in (json.loads(p.read_text()) for p in sorted((source / 'episodes').glob('*.json')))}


# ----------------------------------------------------------------------------------------------------------- sample
def cmd_sample(args):
    rows = load_rows(args.source)
    by_task = {}
    for r in rows.values():
        by_task.setdefault(r['task'], []).append(r)
    excluded = set()
    vc = args.source / 'value_curve' / 'curve_manifest.json'
    if vc.exists():  # tasks whose value curves were looked at in the pilot
        excluded = {int(r['game']) for r in json.loads(vc.read_text())['runs']}
    strata = {'mixed': [], 'fail': []}
    for t, rs in sorted(by_task.items()):
        nf = sum(not r['won'] for r in rs)
        if len(rs) == 4 and nf and t not in excluded:
            strata['mixed' if nf < 4 else 'fail'].append(t)
    rng = random.Random(SAMPLE_SEED)
    picked = {}
    for name, n in (('mixed', args.n_mixed), ('fail', args.n_fail)):
        tasks = sorted(rng.sample(strata[name], min(n, len(strata[name]))))
        picked[name] = [key(rng.choice(sorted((r for r in by_task[t] if not r['won']), key=key))) for t in tasks]
    out = dict(source=str(args.source), seed=SAMPLE_SEED, excluded_tasks=sorted(excluded),
               population_tasks={k: len(v) for k, v in strata.items()}, runs=picked['mixed'] + picked['fail'],
               stratum={k: s for s, ks in picked.items() for k in ks}, steps={k: len(rows[k]['steps']) for s in picked.values() for k in s},
               gt_value_draws=GT_V, method_value_draws=M_V, cap=CAP, k_proposals=K_PROP, max_candidates=MAX_CANDS)
    if args.bar is not None:  # ground-truth bar (wins of 16) fixed in the sample; the run defaults to 12 without it
        out['gt_bar'] = args.bar
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / 'sample.json'
    if path.exists():
        raise SystemExit('%s exists; the sample is fixed' % path)
    path.write_text(json.dumps(out, indent=1) + '\n')
    print('%d mixed + %d always-fail runs (population %s); sha256 %s' % (
        len(picked['mixed']), len(picked['fail']), out['population_tasks'], hashlib.sha256(path.read_bytes()).hexdigest()))


def cmd_sample_confirm(args):
    """Confirmation sample (results/tau_retail_confirm): every failed pilot run of the mixed tasks that neither the
    pilot value curves nor the earlier samples (--not-in) used; ground-truth bar --bar wins of 16. No randomness."""
    rows = load_rows(args.source)
    by_task = {}
    for r in rows.values():
        by_task.setdefault(r['task'], []).append(r)
    vc = args.source / 'value_curve' / 'curve_manifest.json'
    excluded = {int(r['game']) for r in json.loads(vc.read_text())['runs']} if vc.exists() else set()
    for f in args.not_in:
        excluded |= {rows[k]['task'] for k in json.loads(Path(f).read_text())['runs']}
    tasks = [t for t, rs in sorted(by_task.items())
             if len(rs) == 4 and 0 < sum(not r['won'] for r in rs) < 4 and t not in excluded]
    runs = [key(r) for t in tasks for r in sorted(by_task[t], key=key) if not r['won']]
    out = dict(source=str(args.source), excluded_tasks=sorted(excluded), tasks=tasks, runs=runs,
               stratum={k: 'mixed' for k in runs}, steps={k: len(rows[k]['steps']) for k in runs}, gt_bar=args.bar,
               gt_value_draws=GT_V, method_value_draws=M_V, cap=CAP, k_proposals=K_PROP, max_candidates=MAX_CANDS)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / 'sample.json'
    if path.exists():
        raise SystemExit('%s exists; the sample is fixed' % path)
    path.write_text(json.dumps(out, indent=1) + '\n')
    print('%d runs of %d mixed tasks, bar %d; sha256 %s' % (len(runs), len(tasks), args.bar,
                                                          hashlib.sha256(path.read_bytes()).hexdigest()))


# -------------------------------------------------------------------------------------------------------------- run
ORDER = re.compile(r'#?(W\d{7})\b')            # users often drop the '#'; the tools need it
PRODUCT = re.compile(r'"product_id": "(\d+)"')
USERID = re.compile(r'\b([a-z]+_[a-z]+_\d{4})\b')  # e.g. noah_ito_3850, also as a bare tool output


def canon(name, kwargs):
    if name == 'respond':  # replies count as the same action when their text is the same
        kwargs = (kwargs.get('content') or '').strip() if isinstance(kwargs, dict) else kwargs
    return json.dumps([name, kwargs], sort_keys=True)


def overflow(env):
    """Marks a draw whose continuation outgrew a context window (scored as a loss, see Retail.run): True for the
    agent's window, 'user' for the simulated user's."""
    v = getattr(env, 'context_overflow', False)
    return dict(context_overflow=v) if v else {}


class Run:
    """All draws of one failed run: one JSONL file, appended by this run's thread only."""

    def __init__(self, rt, pool, args, row):
        self.rt, self.pool, self.args, self.row, self.T = rt, pool, args, row, len(row['steps'])
        self.dir = args.out / 'runs' / key(row)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file = self.dir / 'draws.jsonl'
        self.draws = {}
        if self.file.exists():
            for line in self.file.read_text().splitlines():
                d = json.loads(line)
                self.draws[self.id(d)] = d
        cp = self.dir / 'candidates.json'
        self.cands = {int(j): v for j, v in json.loads(cp.read_text()).items()} if cp.exists() else {}

    @staticmethod
    def id(d):
        return (d['kind'], d['phase'], d['t'], d.get('cand'), d['rep'])

    # --- draws
    def _value(self, t, rep, phase):
        env, messages = self.rt.restore(self.row, t, all_hashes=False)
        parts = (self.args.seed, phase, self.row['task'], self.row['k'], t, rep)
        env.user.seed_parts = parts
        reward, calls, _ = self.rt.run(env, messages, t, parts)
        return dict(kind='v', phase=phase, t=t, rep=rep, calls=calls, user_calls=env.user.calls, won=reward == 1.0,
                    **overflow(env))

    def _alt(self, t, cand, rep, phase):
        env, messages = self.rt.restore(self.row, t, all_hashes=False)
        parts = (self.args.seed, phase, self.row['task'], self.row['k'], t, cand['id'], rep)
        env.user.seed_parts = parts
        action = self.rt.Action(name=cand['name'], kwargs=cand['kwargs'])
        try:
            res = env.step(action)
        except ContextOverflow:  # a candidate reply the simulated user can no longer answer: a loss, as in Retail.run
            env.context_overflow = 'user'
            res = None
        if res is None:
            reward, calls = 0.0, 0
        elif res.done:
            self.rt.extend(messages, json.loads(json.dumps(cand['msg'])), action, res.observation)
            reward, calls = res.reward, 0
        else:
            self.rt.extend(messages, json.loads(json.dumps(cand['msg'])), action, res.observation)
            reward, calls, _ = self.rt.run(env, messages, t + 1, parts)
        return dict(kind='a', phase=phase, t=t, cand=cand['id'], rep=rep, calls=calls, user_calls=env.user.calls,
                    won=reward == 1.0, **overflow(env))

    def _job(self, spec):
        try:
            if spec[0] == 'v':
                return self._value(*spec[1:])
            return self._alt(*spec[1:])
        except Exception:
            return dict(error=traceback.format_exc()[-2000:])

    def get(self, specs):
        """specs: ('v', t, rep, phase) or ('a', t, cand, rep, phase); runs the missing ones in the shared pool."""
        ids = [(s[0], s[-1], s[1], s[2]['id'] if s[0] == 'a' else None, s[-2]) for s in specs]
        todo = [s for s, i in zip(specs, ids) if i not in self.draws]
        if todo:
            with open(self.file, 'a') as f:
                for d in self.pool.map(self._job, todo):
                    if 'error' in d:
                        raise RuntimeError('%s: %s' % (key(self.row), d['error']))
                    self.draws[self.id(d)] = d
                    f.write(json.dumps(d) + '\n')
                    f.flush()
        return [self.draws[i] for i in ids]

    def curve(self, phase, reps):
        ds = self.get([('v', t, r, phase) for t in range(self.T) for r in reps])
        wins = [0] * self.T
        for d in ds:
            wins[d['t']] += d['won']
        return [w / len(reps) for w in wins] + [0.0]

    # --- candidates at s_t (before step t+1)
    def candidates(self, t):
        if t in self.cands:
            return self.cands[t]
        env, messages = self.rt.restore(self.row, t, all_hashes=False)
        logged = self.row['steps'][t]['action']
        seen = {canon(logged['name'], logged['kwargs'])}
        out, responds, calls = [], 0, 0
        for i in range(K_PROP):
            msg, action = self.rt.act(env, messages, stable_seed(self.args.seed, 'prop', self.row['task'], self.row['k'], t, i))
            calls += 1
            c = canon(action.name, action.kwargs)
            if action.name == self.rt.RESPOND:
                if responds >= MAX_RESPOND or c in seen:
                    continue
                responds += 1
            elif c in seen:
                continue
            seen.add(c)
            out.append(dict(source='policy', name=action.name, kwargs=action.kwargs, msg=msg))
        # read-only lookups of entities in the conversation that were not looked up yet
        text = '\n'.join(m.get('content') or '' for m in messages)
        done = {canon(s['action']['name'], s['action']['kwargs']) for s in self.row['steps'][:t]}
        lookups = [('get_order_details', {'order_id': '#' + o}) for o in sorted(set(ORDER.findall(text)))]
        lookups += [('get_user_details', {'user_id': u}) for u in sorted(set(USERID.findall(text)))]
        lookups += [('get_product_details', {'product_id': p}) for p in sorted(set(PRODUCT.findall(text)))]
        for name, kw in lookups:
            c = canon(name, kw)
            if c in seen or c in done:
                continue
            seen.add(c)
            cid = 'alt_' + hashlib.sha1(c.encode()).hexdigest()[:12]
            out.append(dict(source='lookup', name=name, kwargs=kw, msg={
                'role': 'assistant', 'content': None,
                'tool_calls': [{'id': cid, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(kw)}}]}))
        out = out[:MAX_CANDS]
        for c in out:
            c['id'] = 'c' + hashlib.sha1(canon(c['name'], c['kwargs']).encode()).hexdigest()[:10]
        self.cands[t] = dict(list=out, proposal_calls=calls)
        write_json(self.dir / 'candidates.json', {str(k): v for k, v in self.cands.items()})
        return self.cands[t]


def candidate_steps(v):
    out = []
    for j in range(1, len(v)):
        w = v[j:j + WINDOW]
        if v[j] <= LOST and sum(w) / len(w) <= LOST:
            out.append(j)
    return out


def gt_scan(run):
    v = run.curve('gtv', range(GT_V))
    steps, flip = [], None
    for j in candidate_steps(v)[:CAP]:
        t = j - 1
        cl = run.candidates(t)['list']
        wins = {c['id']: 0 for c in cl}
        for d in run.get([('a', t, c, r, 'gta') for c in cl for r in range(4)]):
            wins[d['cand']] += d['won']
        good = [c for c in cl if wins[c['id']] >= 2]
        for d in run.get([('a', t, c, r, 'gta') for c in good for r in range(4, 16)]):
            wins[d['cand']] += d['won']
        rescue = [dict(id=c['id'], source=c['source'], name=c['name'], kwargs=c['kwargs'], wins=wins[c['id']])
                  for c in good if wins[c['id']] >= run.args.bar]
        steps.append(dict(step=j, candidates=len(cl), confirmed=len(good), rescuing=rescue))
        if rescue:
            flip = j
            break
    return dict(v=v, candidates=candidate_steps(v), scanned=steps, flip=flip)


def sequential(run, make, stop_win, stop_loss):
    w = l = n = 0
    while w < stop_win and l < stop_loss:
        batch = min(stop_win - w, stop_loss - l)
        for d in run.get([make(n + i) for i in range(batch)]):
            w += d['won']
            l += not d['won']
        n += batch
    return w, l


def replay_scan(run):
    v = run.curve('mv', range(2))
    cands = candidate_steps(v)
    steps, flip = [], None
    for j in cands[:CAP]:
        t = j - 1
        cl = run.candidates(t)['list']
        first = run.get([('a', t, c, 0, 'ma') for c in cl])
        accepted = None
        for c, d in zip(cl, first):
            if d['won']:
                w, l = sequential(run, lambda n, c=c: ('a', t, c, n + 1, 'ma'), 5, 2)
                if w >= 5:
                    accepted = c
                    break
        orig = None
        if accepted and j == run.T:
            # s_T is the end of the logged run, which failed: the logged action's value is 0 by definition (as in the
            # curve's last entry), and the state cannot be restored as a live one, since the episode is over.
            w, l = 0, 6
            orig = dict(wins=w, losses=l, accepted=True, terminal=True)
        elif accepted:
            w, l = sequential(run, lambda n: ('v', j, n, 'mc'), 3, 6)
            orig = dict(wins=w, losses=l, accepted=l >= 6)
        steps.append(dict(step=j, candidates=len(cl), screen_wins=sum(d['won'] for d in first),
                          accepted=dict(id=accepted['id'], source=accepted['source'], name=accepted['name'])
                          if accepted else None, original=orig))
        if accepted and orig['accepted']:
            flip = j
            break
    return dict(v=v, candidates=cands, scanned=steps, flip=flip, blame=flip or (cands[0] if cands else None))


def cmd_run(args):
    sample = json.loads((args.out / 'sample.json').read_text())
    man = json.loads((args.source / 'manifest.json').read_text())
    for name in ('temperature', 'user_temperature', 'seed', 'split'):
        setattr(args, name, man[name])
    args.bar = sample.get('gt_bar', 12)  # wins of 16 a candidate needs for a ground-truth flip; fixed in the sample
    rt = Retail(args)
    assert args.agent_sampling == man['agent_sampling'] and args.user_sampling == man['user_sampling']
    rows = load_rows(args.source)
    i, n = map(int, args.shard.split('/'))
    mine = [rows[k] for k in sample['runs'][i::n]]
    if args.only:  # a subset of this shard's runs (to spread unfinished runs over several jobs)
        mine = [r for r in mine if key(r) in args.only.split(',')]
    print('shard %s: %s' % (args.shard, [key(r) for r in mine]), flush=True)

    def one(row):
        try:
            run = Run(rt, pool, args, row)
            label = run.dir / 'label.json'
            if label.exists():
                return
            run.curve('mv', range(M_V))
            gt = gt_scan(run)
            rp = replay_scan(run)
            calls = {}
            for d in run.draws.values():
                calls[d['phase']] = calls.get(d['phase'], 0) + d['calls']
            calls['proposals'] = sum(c['proposal_calls'] for c in run.cands.values())
            write_json(label, dict(key=key(row), stratum=sample['stratum'][key(row)], steps=run.T, gt_bar=args.bar, gt=gt, replay=rp,
                                   calls_by_phase=calls))
            print('%s %s: gt flip %s (candidate steps %s) | replay flip %s blame %s | calls %s' % (
                key(row), sample['stratum'][key(row)], gt['flip'], gt['candidates'][:6], rp['flip'], rp['blame'], calls),
                flush=True)
        except Exception:
            print('FAILED %s\n%s' % (key(row), traceback.format_exc()[-3000:]), flush=True)

    with ThreadPoolExecutor(args.workers) as pool, ThreadPoolExecutor(args.threads) as runs:
        list(runs.map(one, mine))
    print('shard %s done' % args.shard, flush=True)



def replay_cost(label, draws):
    """Replay's agent + user calls on a run (as analysis/tau_confirm_report.py counts them): its 2-draw value curve,
    candidate and logged-action checks, and 8 proposal calls per scanned step."""
    c = sum(d['calls'] + d.get('user_calls', 0) for d in draws
            if (d['kind'] == 'v' and d['phase'] == 'mv' and d['rep'] < 2) or d['phase'] in ('ma', 'mc'))
    return c + 8 * len(label['replay']['scanned'])


def cmd_topup(args):
    """Extra method value draws (phase mv, passes M_V..) so that the VinePPO-style baseline can get replay's own cost on
    every run (results/matched_cost/PLAN.md): full passes until their cost covers the run's replay cost, at most
    --max-k passes. Runs must have their label already."""
    sample = json.loads((args.out / 'sample.json').read_text())
    man = json.loads((args.source / 'manifest.json').read_text())
    for name in ('temperature', 'user_temperature', 'seed', 'split'):
        setattr(args, name, man[name])
    rt = Retail(args)
    assert args.agent_sampling == man['agent_sampling'] and args.user_sampling == man['user_sampling']
    rows = load_rows(args.source)
    i, n = map(int, args.shard.split('/'))
    mine = [rows[k] for k in sample['runs'][i::n]]
    if args.only:
        mine = [r for r in mine if key(r) in args.only.split(',')]

    def one(row):
        try:
            run = Run(rt, pool, args, row)
            label = json.loads((run.dir / 'label.json').read_text())
            budget = replay_cost(label, list(run.draws.values()))
            K = M_V
            while K < args.max_k:
                spent = sum(d['calls'] + d.get('user_calls', 0) for d in run.draws.values()
                            if d['kind'] == 'v' and d['phase'] == 'mv' and d['rep'] < K)
                if spent >= budget:
                    break
                run.curve('mv', range(K + 1))
                K += 1
            print('%s: replay cost %d, mv passes %d' % (key(row), budget, K), flush=True)
        except Exception:
            print('FAILED %s\n%s' % (key(row), traceback.format_exc()[-3000:]), flush=True)

    with ThreadPoolExecutor(args.workers) as pool, ThreadPoolExecutor(args.threads) as runs:
        list(runs.map(one, mine))
    print('topup shard %s done' % args.shard, flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sample')
    s.add_argument('--source', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--n-mixed', type=int, default=24)
    s.add_argument('--n-fail', type=int, default=10)
    s.add_argument('--bar', type=int, default=None, help='ground-truth bar, wins of 16 (default: the run uses 12)')
    c = sub.add_parser('sample-confirm')
    c.add_argument('--source', type=Path, required=True)
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--not-in', nargs='+', default=[], help='earlier sample.json files whose tasks are excluded')
    c.add_argument('--bar', type=int, required=True)
    r = sub.add_parser('run')
    for a in ('--tau-dir', '--source', '--out'):
        r.add_argument(a, type=Path, required=True)
    r.add_argument('--agent-url', required=True)
    r.add_argument('--user-url', required=True)
    r.add_argument('--shard', default='0/1')
    r.add_argument('--workers', type=int, default=48)
    r.add_argument('--threads', type=int, default=4)
    r.add_argument('--only', default='', help='comma-separated run keys of this shard to do')
    r.add_argument('--tau-commit', default='')
    t = sub.add_parser('topup', parents=[], add_help=True)
    for a_ in r._actions[1:]:
        t._add_action(a_)
    t.add_argument('--max-k', type=int, default=10)
    a = p.parse_args()
    {'sample': cmd_sample, 'sample-confirm': cmd_sample_confirm, 'run': cmd_run, 'topup': cmd_topup}[a.cmd](a)
