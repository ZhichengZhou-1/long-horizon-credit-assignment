"""Formal ALFWorld ground truth and replay on one fixed policy (pre-registered: results/alfworld_mix30/PREREGISTRATION.md).

Steps are 1-based: step j is the logged action taken in state s_{j-1}, leading to s_j (s_T: the failed end, value 0).
Value draws: from state s_t the policy samples every action (V(s_t); V(s_j) is the value of the logged action at step
j because the environment is deterministic). Alternative draws: from s_{j-1}, take action a', then the policy.

  sample  fixed sample of failed runs of mixed games (1-3 of 4 episodes failed), one run per game
  run     all draws for the runs of one shard (resumable): value curves for the ground truth (phase gtv, 16 per state)
          and for the methods (phase mv, 4 per state), then the ground-truth scan and the replay scan.

Ground truth (gt): candidate steps j: V(s_j) <= 0.25 and the mean of V(s_j) .. V(s_{j+4}) <= 0.25 (the run stays lost).
Scan the first CAP candidates in order; at s_{j-1} screen every other admissible action with 4 draws, give those with
>= 2 wins 12 more; flip if one reaches >= 12 of 16 (0.75). Earliest flip = first candidate with a flip.
Replay (method): the same candidate rule on its own value curve with 2 draws per state (mv reps 0-1). At s_{j-1}: one
draw per alternative; each alternative that wins continues until 6 wins (accept) or 2 losses (reject). If one is
accepted, confirm the logged action: fresh policy draws from s_j until 6 losses (accept) or 3 wins (reject). Flip if
both are accepted. Earliest flip = first candidate with a flip; without one, replay blames its first candidate (else
none). Separate seed phases keep the ground truth and the methods independent.

Usage:
  python3 alfworld_formal.py sample --source PILOT_DIR --out DIR [--n 30] [--exclude-games 9,45,92]
  python3 alfworld_formal.py run --source PILOT_DIR --out DIR --base-url URL --shard i/n [--workers 32] [--threads 3]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
from multiprocessing import Pool
import os
from pathlib import Path
import random
import threading
import traceback

from alfworld_env import restore
from alfworld_pilot import act, continuation
from policy_client import stable_seed

GT_V, M_V = 16, 4          # value draws per state: ground truth, methods
CAP = 5                    # candidate steps scanned at most
LOST, WINDOW = 0.25, 5     # candidate rule
SAMPLE_SEED = 20261206


def key(row):
    return '%03d-%d' % (row['idx'], row['k'])


def load_rows(source):
    return {key(r): r for r in (json.loads(p.read_text()) for p in sorted((source / 'episodes').glob('*.json')))}


def write_json(path, obj):
    tmp = path.with_name('%s.%d.%d.tmp' % (path.name, os.getpid(), threading.get_ident()))
    tmp.write_text(json.dumps(obj, indent=1) + '\n')
    tmp.replace(path)


# ----------------------------------------------------------------------------------------------------------- sample
def cmd_sample(args):
    rows = load_rows(args.source)
    by_game = {}
    for r in rows.values():
        by_game.setdefault(r['idx'], []).append(r)
    excluded = sorted(int(x) for x in args.exclude_games.split(',') if x)
    mixed = sorted(i for i, rs in by_game.items() if len(rs) == 4 and 1 <= sum(not r['won'] for r in rs) <= 3)
    pool = [i for i in mixed if i not in excluded]
    rng = random.Random(SAMPLE_SEED)
    games = sorted(rng.sample(pool, min(args.n, len(pool))))
    picked = [key(rng.choice(sorted((r for r in by_game[i] if not r['won']), key=key))) for i in games]
    manifest = json.loads((args.source / 'manifest.json').read_text())
    out = dict(source=str(args.source), policy=manifest['model'], seed=SAMPLE_SEED, mixed_games=len(mixed),
               excluded_games=excluded, pool_games=len(pool), runs=picked,
               steps={k: len(rows[k]['steps']) for k in picked}, gt_value_draws=GT_V, method_value_draws=M_V,
               cap=CAP, lost=LOST, window=WINDOW)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / 'sample.json'
    if path.exists():
        raise SystemExit('%s exists; the sample is fixed' % path)
    path.write_text(json.dumps(out, indent=1) + '\n')
    print('%d runs from %d of %d mixed games; sha256 %s' % (len(picked), len(pool), len(mixed),
                                                           hashlib.sha256(path.read_bytes()).hexdigest()))


# -------------------------------------------------------------------------------------------------------------- run
def value_draw(args, row, t, rep, phase):
    ep = restore(row, t)
    try:
        calls = 0
        while not ep.done:
            step = act(ep, args, stable_seed(args.seed, phase, row['idx'], row['k'], t, rep, calls))
            ep.step(step['action'])
            calls += 1
        return dict(kind='v', phase=phase, t=t, rep=rep, calls=calls, won=bool(ep.state.won))
    finally:
        ep.close()


def alt_draw(args, row, t, action, rep, phase):
    d = continuation(args, row, t, action, rep, phase)
    # calls = policy (LLM) calls; the forced first action costs none
    return dict(kind='a', phase=phase, t=t, action=action, rep=rep, calls=d['calls'], won=d['won'])


def _job(args, job):
    row, kind, rest = job
    try:
        return (value_draw if kind == 'v' else alt_draw)(args, row, *rest)
    except Exception:
        return dict(error=traceback.format_exc()[-2000:])


class Run:
    """All draws of one failed run: one JSONL file, appended by this run's thread only."""

    def __init__(self, args, pool, row):
        self.args, self.pool, self.row, self.T = args, pool, row, len(row['steps'])
        self.dir = args.out / 'runs' / key(row)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file = self.dir / 'draws.jsonl'
        self.draws = {}
        if self.file.exists():
            for line in self.file.read_text().splitlines():
                d = json.loads(line)
                self.draws[self.id(d)] = d

    @staticmethod
    def id(d):
        return (d['kind'], d['phase'], d['t'], d.get('action'), d['rep'])

    def get(self, specs):
        """specs: [('v', t, rep, phase) | ('a', t, action, rep, phase)] -> draws, running the missing ones."""
        ids = [(s[0], s[-1], s[1], s[2] if s[0] == 'a' else None, s[-2]) for s in specs]
        todo = [(self.row, s[0], s[1:]) for s, i in zip(specs, ids) if i not in self.draws]
        if todo:
            with open(self.file, 'a') as f:
                for d in self.pool.imap_unordered(partial(_job, self.args), todo, chunksize=1):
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

    def state(self, t):
        return self.row['initial'] if t == 0 else self.row['steps'][t - 1]['after']

    def alternatives(self, j):
        orig = self.row['steps'][j - 1]['action']
        return [a for a in dict.fromkeys(self.state(j - 1)['actions']) if a not in (orig, 'help')]


def candidates(v):
    """1-based steps j with V(s_j) <= LOST and mean V(s_j..s_{j+WINDOW-1}) <= LOST (v includes s_T = 0)."""
    out = []
    for j in range(1, len(v)):
        w = v[j:j + WINDOW]
        if v[j] <= LOST and sum(w) / len(w) <= LOST:
            out.append(j)
    return out


def gt_scan(run):
    v = run.curve('gtv', range(GT_V))
    cands = candidates(v)
    steps = []
    flip = None
    for j in cands[:CAP]:
        alts = run.alternatives(j)
        t = j - 1
        screen = run.get([('a', t, a, r, 'gta') for a in alts for r in range(4)])
        wins = {a: 0 for a in alts}
        for d in screen:
            wins[d['action']] += d['won']
        good = [a for a in alts if wins[a] >= 2]
        more = run.get([('a', t, a, r, 'gta') for a in good for r in range(4, 16)])
        for d in more:
            wins[d['action']] += d['won']
        rescue = sorted((a for a in good if wins[a] >= 12), key=lambda a: -wins[a])
        steps.append(dict(step=j, alternatives=len(alts), confirmed=len(good),
                          best={a: wins[a] for a in sorted(good, key=lambda a: -wins[a])[:3]}, rescuing=rescue))
        if rescue:
            flip = j
            break
    return dict(v=v, candidates=cands, scanned=steps, flip=flip)


def sequential(run, make, stop_win, stop_loss):
    """Draw one by one (in small batches) until stop_win wins or stop_loss losses; returns (wins, losses)."""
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
    cands = candidates(v)
    steps = []
    flip = None
    for j in cands[:CAP]:
        alts = run.alternatives(j)
        t = j - 1
        first = run.get([('a', t, a, 0, 'ma') for a in alts])
        accepted = []
        for d in first:
            if d['won']:
                a = d['action']
                w, l = sequential(run, lambda n, a=a: ('a', t, a, n + 1, 'ma'), 5, 2)  # 1 + 5 more wins = 6
                if w >= 5:
                    accepted.append(a)
                    break  # one confirmed alternative is enough
        orig = None
        if accepted:
            w, l = sequential(run, lambda n: ('v', j, n, 'mc'), 3, 6)
            orig = dict(wins=w, losses=l, accepted=l >= 6)
        steps.append(dict(step=j, alternatives=len(alts), screen_wins=sum(d['won'] for d in first),
                          accepted=accepted, original=orig))
        if accepted and orig['accepted']:
            flip = j
            break
    return dict(v=v, candidates=cands, scanned=steps, flip=flip, blame=flip or (cands[0] if cands else None))


def cmd_run(args):
    sample = json.loads((args.out / 'sample.json').read_text())
    manifest = json.loads((args.source / 'manifest.json').read_text())
    for name in ('model', 'temperature', 'max_tokens', 'seed'):
        setattr(args, name, manifest[name])
    rows = load_rows(args.source)
    i, n = map(int, args.shard.split('/'))
    mine = [rows[k] for k in sample['runs'][i::n]]
    print('shard %s: %s' % (args.shard, [key(r) for r in mine]), flush=True)

    def one(pool, row):
        try:
            return scan(pool, row)
        except Exception:  # keep the shard's other runs going; the run resumes on the next submission
            print('FAILED %s\n%s' % (key(row), traceback.format_exc()[-3000:]), flush=True)
            return None

    def scan(pool, row):
        run = Run(args, pool, row)
        label = run.dir / 'label.json'
        if label.exists():
            return key(row)
        run.curve('mv', range(M_V))          # method value draws (VinePPO-style baseline uses all 4)
        gt = gt_scan(run)
        rp = replay_scan(run)
        calls = {}
        for d in run.draws.values():
            calls[d['phase']] = calls.get(d['phase'], 0) + d['calls']
        write_json(label, dict(key=key(row), steps=run.T, gt=gt, replay=rp, calls_by_phase=calls))
        print('%s gt flip %s (candidates %s) | replay flip %s blame %s | calls %s'
              % (key(row), gt['flip'], gt['candidates'][:6], rp['flip'], rp['blame'], calls), flush=True)
        return key(row)

    # fast_downward keeps a 35 MB copy of its library per loaded game until the process exits: recycle workers often.
    with Pool(args.workers, maxtasksperchild=2) as pool, ThreadPoolExecutor(args.threads) as ex:
        for k in ex.map(partial(one, pool), mine):
            print('done', k, flush=True)
    print('shard %s done' % args.shard, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sample')
    s.add_argument('--source', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--n', type=int, default=30)
    s.add_argument('--exclude-games', default='9,45,92')
    r = sub.add_parser('run')
    r.add_argument('--source', type=Path, required=True)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--base-url', required=True)
    r.add_argument('--shard', default='0/1')
    r.add_argument('--workers', type=int, default=32)
    r.add_argument('--threads', type=int, default=3)
    a = p.parse_args()
    {'sample': cmd_sample, 'run': cmd_run}[a.cmd](a)
