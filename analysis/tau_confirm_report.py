"""Report for the pre-registered tau-bench confirmation run (results/tau_retail_confirm/PREREGISTRATION.md).

Same draws and methods as the first formal run (credit/tau_formal.py), ground-truth bar from sample.json ('gt_bar').
Methods:
  replay, looser accept   PRIMARY. First of replay's scanned steps where a candidate won >= 3 of its sequential draws
                          before its 2nd loss; else replay's first candidate step; else none (as in
                          analysis/tau_relaxed_bar.py, where this rule was found)
  replay                  the pre-registered replay of the first run (6 wins before 2 losses, then the logged-action check)
  VinePPO-style K         largest one-step drop of the method value curve, K = 1, 2, 4 draws per state
  VinePPO-style K=4 sm.   largest drop between the means of the 5 states before and the 5 from the step on
  always step k, best fixed position (oracle, picked on the answers), GT value-curve drop (diagnostic)
Rates over runs with a ground-truth flip; 95% intervals from a cluster bootstrap over tasks (runs of one task are
resampled together; 2000 resamples, seed 0); paired differences the same way.

Usage: python3 tau_confirm_report.py DIR
"""
import collections
import json
import os
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alfworld_formal_report import largest_drop, smoothed_drop  # noqa: E402
from tau_formal_report import curve  # noqa: E402


def task_of(k):
    return int(k.split('-')[0])


def cboot(keys, f, n=2000, seed=0):
    """Mean of f over keys, and a 95% interval resampling whole tasks."""
    if not keys:
        return float('nan'), float('nan'), float('nan')
    by = collections.defaultdict(list)
    for k in keys:
        by[task_of(k)].append(f(k))
    tasks = sorted(by)
    est = statistics.mean(v for t in tasks for v in by[t])
    rng = random.Random(seed)
    bs = []
    for _ in range(n):
        vals = [v for t in (rng.choice(tasks) for _ in tasks) for v in by[t]]
        bs.append(statistics.mean(vals))
    bs.sort()
    return est, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def looser_accept(label, draws):
    wins = collections.Counter()
    for x in draws:
        if x['kind'] == 'a' and x['phase'] == 'ma':
            wins[(x['t'], x['cand'])] += x['won']
    for s in label['replay']['scanned']:
        if any(w >= 3 for (t, _), w in wins.items() if t == s['step'] - 1):
            return s['step']
    return None


def main(d):
    d = Path(d)
    sample = json.loads((d / 'sample.json').read_text())
    bar = sample.get('gt_bar', 12)
    runs = {}
    for k in sample['runs']:
        lp = d / 'runs' / k / 'label.json'
        if lp.exists():
            runs[k] = (json.loads(lp.read_text()),
                       [json.loads(x) for x in (d / 'runs' / k / 'draws.jsonl').read_text().splitlines()])
    print('tau-bench retail confirmation: %s; %d of %d runs finished (%d tasks); ground-truth bar %d of 16' % (
        d, len(runs), len(sample['runs']), len({task_of(k) for k in runs}), bar))
    ovf = collections.Counter((x['phase'], 'user' if x['context_overflow'] == 'user' else 'agent')
                              for _, dr in runs.values() for x in dr if x.get('context_overflow'))
    print('draws whose continuation outgrew a context window (scored as losses; phase, whose window): %d %s; runs %s' % (
        sum(ovf.values()), dict(ovf),
        sorted(k for k, (_, dr) in runs.items() if any(x.get('context_overflow') for x in dr))))
    gt, blame, cost, info = {}, collections.defaultdict(dict), collections.defaultdict(dict), {}
    for k, (label, draws) in runs.items():
        assert label.get('gt_bar', 12) == bar, k
        T = label['steps']
        gt[k] = label['gt']['flip']
        part = collections.Counter()
        for x in draws:
            part[x['phase']] += x['calls'] + x.get('user_calls', 0)
        rp = label['replay']
        rcost = curve(draws, 'mv', range(2), T)[1] + part['ma'] + part['mc'] + 8 * len(rp['scanned'])
        loose = looser_accept(label, draws)
        blame['replay, looser accept'][k] = loose or (rp['candidates'][0] if rp['candidates'] else None)
        cost['replay, looser accept'][k] = rcost  # upper bound: it needs at most the draws of the full replay
        blame['replay'][k] = rp['blame']
        cost['replay'][k] = rcost
        for K in (1, 2, 4):
            v, c = curve(draws, 'mv', range(K), T)
            blame['VinePPO-style K=%d' % K][k] = largest_drop(v)
            cost['VinePPO-style K=%d' % K][k] = c
        v4, c4 = curve(draws, 'mv', range(4), T)
        blame['VinePPO-style K=4, smoothed'][k] = smoothed_drop(v4)
        cost['VinePPO-style K=4, smoothed'][k] = c4
        vg, cg = curve(draws, 'gtv', range(16), T)
        blame['GT value curve, largest drop (diagnostic)'][k] = largest_drop(vg)
        cost['GT value curve, largest drop (diagnostic)'][k] = cg
        for s in (1, 2, 3):
            blame['always step %d' % s][k] = min(s, T)
        info[k] = dict(T=T, gt=label['gt'], rp=rp, vg=vg, gt_calls=cg + part['gta'], loose=loose)

    def hit(b, g, tol):
        return float(b is not None and g is not None and abs(b - g) <= tol)

    fmt = lambda x: '%3.0f%% [%3.0f, %3.0f]' % tuple(100 * v for v in x)
    ks = sorted(runs)
    flipped = [k for k in ks if gt[k] is not None]
    pos = collections.Counter(gt[k] for k in flipped)
    print('\nground-truth flip in %d of %d runs (%d of %d tasks); earliest flip steps %s; ground-truth cost %.0f calls/run' % (
        len(flipped), len(ks), len({task_of(k) for k in flipped}), len({task_of(k) for k in ks}),
        dict(sorted(pos.items())), statistics.mean(info[k]['gt_calls'] for k in ks) if ks else 0))
    print('\nper run: key | steps | GT flip (first candidate steps) | replay looser / replay | VinePPO K=4, smoothed | GT curve drop')
    for k in ks:
        print('  %-6s %2d | %-4s %-16s | %-4s / %-4s | %-4s %-4s | %s' % (
            k, info[k]['T'], gt[k], info[k]['gt']['candidates'][:4], blame['replay, looser accept'][k], blame['replay'][k],
            blame['VinePPO-style K=4'][k], blame['VinePPO-style K=4, smoothed'][k],
            blame['GT value curve, largest drop (diagnostic)'][k]))
    if not flipped:
        return
    best = max(pos, key=lambda s: (pos[s], -s))
    bl = dict(blame)
    bl['best fixed position (oracle: step %d)' % best] = {k: best for k in ks}
    print('\n%-46s %10s | %-18s %-18s %-18s' % ('method (runs with a ground-truth flip)', 'calls/run', 'exact',
                                                 'within 1', 'within 2'))
    for name in ['replay, looser accept', 'replay', 'VinePPO-style K=1', 'VinePPO-style K=2', 'VinePPO-style K=4',
                 'VinePPO-style K=4, smoothed', 'always step 1', 'always step 2', 'always step 3',
                 'best fixed position (oracle: step %d)' % best, 'GT value curve, largest drop (diagnostic)']:
        c = statistics.mean(cost[name][k] for k in ks) if name in cost else 0
        print('%-46s %10.0f | %s' % (name, c, ' '.join('%-18s' % fmt(cboot(flipped, lambda k, t=t: hit(bl[name][k], gt[k], t)))
                                                     for t in (0, 1, 2))))
    print()
    for a, o, tag in (('replay, looser accept', 'VinePPO-style K=4', 'PRIMARY'),
                      ('replay, looser accept', 'VinePPO-style K=4, smoothed', 'key secondary'),
                      ('replay', 'VinePPO-style K=4', ''), ('replay', 'VinePPO-style K=4, smoothed', ''),
                      ('replay, looser accept', 'replay', ''), ('replay, looser accept', 'always step 1', '')):
        parts = []
        for t in (0, 1, 2):
            e = cboot(flipped, lambda k, t=t: hit(blame[a][k], gt[k], t) - hit(blame[o][k], gt[k], t))
            parts.append('tol %d %+.0f [%+.0f, %+.0f]' % ((t,) + tuple(100 * v for v in e)))
        print('%-14s [%s] - [%s]: %s' % (tag, a, o, '   '.join(parts)))
    nf = [k for k in ks if gt[k] is None]
    print('\nruns without a ground-truth flip: %d; replay looser accept claimed a step on %d of them, replay a confirmed '
          'flip on %d' % (len(nf), sum(info[k]['loose'] is not None for k in nf),
                          sum(info[k]['rp']['flip'] is not None for k in nf)))
    src = collections.Counter()
    for k in flipped:
        kinds = {r['source'] for r in info[k]['gt']['scanned'][-1]['rescuing']}
        src['both' if len(kinds) > 1 else next(iter(kinds))] += 1
    print('rescuing candidates at ground-truth flips came from: %s' % dict(src))
    print('ground-truth value just before the flip step, V(s_{j-1}): %s' % sorted(
        round(info[k]['vg'][gt[k] - 1], 2) for k in flipped))


if __name__ == '__main__':
    main(sys.argv[1])
