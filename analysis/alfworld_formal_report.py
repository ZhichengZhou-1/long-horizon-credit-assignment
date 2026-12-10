"""Report for the pre-registered ALFWorld run (credit/alfworld_formal.py; results/alfworld_mix30/PREREGISTRATION.md).

Ground truth: label.json 'gt' (earliest flip after a lost-and-stays-lost step). Methods:
  replay                 label.json 'replay' blame (its own confirmed flip, else its first candidate)
  replay, flips only     blames only when it confirmed a flip (no blame otherwise)
  VinePPO-style K        largest one-step drop of the method value curve with K = 1, 2, 4 draws per state
  VinePPO-style K=4 sm.  largest drop between the means of the 5 states before and the 5 from the step on
  always step k, best fixed position (oracle, picked on the answers)
  GT value curve drop    diagnostic: largest one-step drop of the 16-draw ground-truth value curve
Rates over runs with a ground-truth flip: exact, within 1 and within 2 steps; bootstrap 95% intervals over runs
(2000 resamples, seed 0); paired differences replay - VinePPO-style. Cost: policy calls per run.

Usage: python3 alfworld_formal_report.py FORMAL_DIR
"""
import collections
import json
import random
import statistics
import sys
from pathlib import Path


def load(d):
    sample = json.loads((d / 'sample.json').read_text())
    runs = []
    for k in sample['runs']:
        lp = d / 'runs' / k / 'label.json'
        if not lp.exists():
            continue
        label = json.loads(lp.read_text())
        draws = [json.loads(x) for x in (d / 'runs' / k / 'draws.jsonl').read_text().splitlines()]
        runs.append((k, label, draws))
    return sample, runs


def curve(draws, phase, reps, T):
    wins, n = [0] * T, [0] * T
    calls = 0
    for x in draws:
        if x['kind'] == 'v' and x['phase'] == phase and x['rep'] in reps:
            wins[x['t']] += x['won']
            n[x['t']] += 1
            calls += x['calls']
    assert all(c == len(reps) for c in n), 'incomplete curve %s %s' % (phase, reps)
    return [w / len(reps) for w in wins] + [0.0], calls


def largest_drop(v):
    return max(range(1, len(v)), key=lambda j: (v[j - 1] - v[j], -j))


def smoothed_drop(v, w=5):
    return max(range(1, len(v)), key=lambda j: (sum(v[max(0, j - w):j]) / len(v[max(0, j - w):j])
                                                 - sum(v[j:j + w]) / len(v[j:j + w]), -j))


def boot(keys, f, n=2000, seed=0):
    if not keys:
        return float('nan'), float('nan'), float('nan')
    rng = random.Random(seed)
    est = statistics.mean(f(k) for k in keys)
    bs = sorted(statistics.mean(f(rng.choice(keys)) for _ in keys) for _ in range(n))
    return est, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def main(d):
    d = Path(d)
    sample, runs = load(d)
    print('ALFWorld formal run: %s, policy %s; %d of %d runs finished' % (d, sample['policy'], len(runs),
                                                                         len(sample['runs'])))
    gt, blame, cost = {}, collections.defaultdict(dict), collections.defaultdict(dict)
    info = {}
    for k, label, draws in runs:
        T = label['steps']
        gt[k] = label['gt']['flip']
        by_phase = collections.Counter()
        for x in draws:
            by_phase[x['phase']] += x['calls']
        mv2_calls = curve(draws, 'mv', range(2), T)[1]
        blame['replay'][k] = label['replay']['blame']
        cost['replay'][k] = mv2_calls + by_phase['ma'] + by_phase['mc']
        blame['replay, flips only'][k] = label['replay']['flip']
        cost['replay, flips only'][k] = cost['replay'][k]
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
        info[k] = dict(T=T, cands=label['gt']['candidates'], scanned=label['gt']['scanned'], gt_calls=cg + by_phase['gta'],
                       rp=label['replay'], vg=vg)
    flipped = sorted(k for k in gt if gt[k] is not None)
    # position baselines
    for s in (1, 2, 3):
        blame['always step %d' % s] = {k: min(s, info[k]['T']) for k in gt}
    pos = collections.Counter(gt[k] for k in flipped)
    best = max(pos, key=lambda s: (pos[s], -s)) if pos else 1
    blame['best fixed position (oracle: step %d)' % best] = {k: best for k in gt}

    print()
    print('ground truth: %d of %d runs have a flip; earliest flip steps %s' % (
        len(flipped), len(gt), dict(sorted(pos.items()))))
    nocand = [k for k in gt if not info[k]['cands']]
    print('runs with no lost-and-stays-lost step: %d; with candidates but no flip among the first 5: %d' % (
        len(nocand), len(gt) - len(flipped) - len(nocand)))
    print('ground-truth cost: %.0f policy calls per run (value curve 16 per state + alternatives)'
          % statistics.mean(info[k]['gt_calls'] for k in gt))
    print()
    print('per run: key | GT flip (first candidates) | replay flip / blame | VinePPO K=4 | GT-curve largest drop')
    for k in sorted(gt):
        print('  %s | %-4s %-18s | %-4s / %-4s | %-4s | %s' % (
            k, gt[k], info[k]['cands'][:4], info[k]['rp']['flip'], info[k]['rp']['blame'],
            blame['VinePPO-style K=4'][k], blame['GT value curve, largest drop (diagnostic)'][k]))

    def hit(b, g, tol):
        return float(b is not None and g is not None and abs(b - g) <= tol)

    print()
    print('=' * 110)
    print('EARLIEST FLIP over the %d runs with a ground-truth flip (bootstrap 95%%)' % len(flipped))
    print('=' * 110)
    print('%-44s %12s | %-18s %-18s %-18s' % ('method', 'calls/run', 'exact', 'within 1', 'within 2'))
    names = ['replay', 'replay, flips only', 'VinePPO-style K=1', 'VinePPO-style K=2', 'VinePPO-style K=4',
             'VinePPO-style K=4, smoothed'] + [n for n in blame if n.startswith(('always', 'best'))] + \
            ['GT value curve, largest drop (diagnostic)']
    fmt = lambda x: '%3.0f%% [%3.0f, %3.0f]' % tuple(100 * v for v in x)
    for name in names:
        c = statistics.mean(cost[name].values()) if name in cost else 0
        print('%-44s %12.0f | %s' % (name, c, ' '.join('%-18s' % fmt(boot(flipped, lambda k, t=t: hit(blame[name][k], gt[k], t)))
                                                      for t in (0, 1, 2))))
    print()
    for other in ('VinePPO-style K=4', 'VinePPO-style K=2', 'VinePPO-style K=4, smoothed'):
        for t in (0, 1, 2):
            x = boot(flipped, lambda k: hit(blame['replay'][k], gt[k], t) - hit(blame[other][k], gt[k], t))
            print('[replay] - [%s], tolerance %d: %+.0f pts [%+.0f, %+.0f]' % ((other, t) + tuple(100 * v for v in x)))
    print()
    print('by position of the ground-truth flip (not pre-registered; late flips may partly reflect the 50-step limit):')
    for name, ks in (('steps 1-25', [k for k in flipped if gt[k] <= 25]), ('steps 26-50', [k for k in flipped if gt[k] > 25])):
        print('  %-11s n=%2d | %s' % (name, len(ks), ' | '.join(
            '%s %s' % (m, '/'.join('%d' % sum(hit(blame[m][k], gt[k], t) for k in ks) for t in (0, 1, 2)))
            for m in ('replay', 'VinePPO-style K=4, smoothed', 'VinePPO-style K=2'))))
    print('  (hits exact/within 1/within 2)')
    errs = sorted(blame['replay'][k] - gt[k] for k in flipped if blame['replay'][k] is not None)
    print('replay blame - ground truth, steps: %s (earlier %d, same %d, later %d)'
          % (errs, sum(e < 0 for e in errs), sum(e == 0 for e in errs), sum(e > 0 for e in errs)))
    print('ground-truth value just before the flip step, V(s_{j-1}) with 16 draws: %s'
          % sorted(round(info[k]['vg'][gt[k] - 1], 2) for k in flipped))
    print()
    nf = [k for k in gt if gt[k] is None]
    print('runs without a ground-truth flip: %d; replay confirmed a flip on %d of them; on runs with a flip, replay '
          'confirmed one on %d of %d' % (len(nf), sum(blame['replay, flips only'][k] is not None for k in nf),
                                         sum(blame['replay, flips only'][k] is not None for k in flipped), len(flipped)))
    print('replay cost by part (mean calls/run): value curve 2/state %.0f, alternatives %.0f, logged-action confirm %.0f'
          % tuple(statistics.mean(v) for v in zip(*[(curve(dr, 'mv', range(2), lb['steps'])[1],
                                                       sum(x['calls'] for x in dr if x['phase'] == 'ma'),
                                                       sum(x['calls'] for x in dr if x['phase'] == 'mc'))
                                                      for _, lb, dr in runs])) if runs else ())


if __name__ == '__main__':
    main(sys.argv[1])
