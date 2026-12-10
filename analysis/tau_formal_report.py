"""Report for the pre-registered tau-bench retail run (credit/tau_formal.py; results/tau_retail_formal/PREREGISTRATION.md).

Ground truth: label.json 'gt' (earliest flip after a lost-and-stays-lost step). Methods:
  replay                 label.json 'replay' blame (its own confirmed flip, else its first candidate step)
  replay, flips only     blames only when it confirmed a flip
  VinePPO-style K        largest one-step drop of the method value curve, K = 1, 2, 4 draws per state
  VinePPO-style K=4 sm.  largest drop between the means of the 5 states before and the 5 from the step on
  always step k, best fixed position (oracle, picked on the answers of the stratum)
  GT value curve drop    diagnostic: largest one-step drop of the 16-draw ground-truth value curve
Rates over runs with a ground-truth flip, by stratum (mixed = primary, always-fail, pooled): exact, within 1 and within
2 steps, bootstrap 95% intervals over runs (2000 resamples, seed 0); paired differences replay - VinePPO-style.
Cost: agent + user calls per run (replay includes 8 proposal calls per state it scanned).
Also: where the rescuing candidates at ground-truth flips came from (policy samples, lookups).

Usage: python3 tau_formal_report.py FORMAL_DIR
"""
import collections
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alfworld_formal_report import boot, largest_drop, smoothed_drop  # noqa: E402


def curve(draws, phase, reps, T):
    wins, n, calls = [0] * T, [0] * T, 0
    for x in draws:
        if x['kind'] == 'v' and x['phase'] == phase and x['rep'] in reps:
            wins[x['t']] += x['won']
            n[x['t']] += 1
            calls += x['calls'] + x.get('user_calls', 0)
    assert all(c == len(reps) for c in n), 'incomplete curve %s %s' % (phase, reps)
    return [w / len(reps) for w in wins] + [0.0], calls


def main(d):
    d = Path(d)
    sample = json.loads((d / 'sample.json').read_text())
    runs = {}
    for k in sample['runs']:
        lp = d / 'runs' / k / 'label.json'
        if lp.exists():
            runs[k] = (json.loads(lp.read_text()),
                       [json.loads(x) for x in (d / 'runs' / k / 'draws.jsonl').read_text().splitlines()])
    print('tau-bench retail formal run: %s; %d of %d runs finished' % (d, len(runs), len(sample['runs'])))
    ovf = collections.Counter(x['phase'] for _, draws in runs.values() for x in draws if x.get('context_overflow'))
    print('draws whose continuation outgrew the agent context window (scored as losses): %d %s, in runs %s' % (
        sum(ovf.values()), dict(ovf),
        sorted(k for k, (_, draws) in runs.items() if any(x.get('context_overflow') for x in draws))))
    gt, blame, cost, info = {}, collections.defaultdict(dict), collections.defaultdict(dict), {}
    for k, (label, draws) in runs.items():
        T = label['steps']
        gt[k] = label['gt']['flip']
        part = collections.Counter()
        for x in draws:
            part[x['phase']] += x['calls'] + x.get('user_calls', 0)
        rp = label['replay']
        blame['replay'][k] = rp['blame']
        cost['replay'][k] = curve(draws, 'mv', range(2), T)[1] + part['ma'] + part['mc'] + 8 * len(rp['scanned'])
        blame['replay, flips only'][k] = rp['flip']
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
        info[k] = dict(T=T, stratum=label['stratum'], gt=label['gt'], rp=rp, vg=vg, gt_calls=cg + part['gta'])
        for s in (1, 2, 3):
            blame['always step %d' % s][k] = min(s, T)

    def hit(b, g, tol):
        return float(b is not None and g is not None and abs(b - g) <= tol)

    fmt = lambda x: '%3.0f%% [%3.0f, %3.0f]' % tuple(100 * v for v in x)
    for stratum in ('mixed', 'fail', 'all'):
        ks = sorted(k for k in gt if stratum == 'all' or info[k]['stratum'] == stratum)
        if not ks:
            continue
        flipped = [k for k in ks if gt[k] is not None]
        pos = collections.Counter(gt[k] for k in flipped)
        best = max(pos, key=lambda s: (pos[s], -s)) if pos else 1
        bl = dict(blame)
        bl['best fixed position (oracle: step %d)' % best] = {k: best for k in ks}
        print()
        print('=' * 112)
        print('%s: %d runs; ground-truth flip in %d; earliest flip steps %s' % (
            {'mixed': 'MIXED TASKS (primary)', 'fail': 'ALWAYS-FAIL TASKS', 'all': 'POOLED'}[stratum], len(ks),
            len(flipped), dict(sorted(pos.items()))))
        print('=' * 112)
        print('ground-truth cost %.0f calls per run; runs with no lost-and-stays-lost step %d' % (
            statistics.mean(info[k]['gt_calls'] for k in ks), sum(not info[k]['gt']['candidates'] for k in ks)))
        if stratum == 'mixed':
            print('per run: key | GT flip (first candidate steps) | replay flip / blame | VinePPO K=4 | GT curve drop')
            for k in ks:
                print('  %s %2d steps | %-4s %-16s | %-4s / %-4s | %-4s | %s' % (
                    k, info[k]['T'], gt[k], info[k]['gt']['candidates'][:4], info[k]['rp']['flip'], info[k]['rp']['blame'],
                    blame['VinePPO-style K=4'][k], blame['GT value curve, largest drop (diagnostic)'][k]))
        if not flipped:
            continue
        print('%-44s %12s | %-18s %-18s %-18s' % ('method (runs with a ground-truth flip)', 'calls/run', 'exact',
                                                     'within 1', 'within 2'))
        names = ['replay', 'replay, flips only', 'VinePPO-style K=1', 'VinePPO-style K=2', 'VinePPO-style K=4',
                 'VinePPO-style K=4, smoothed', 'always step 1', 'always step 2', 'always step 3',
                 'best fixed position (oracle: step %d)' % best, 'GT value curve, largest drop (diagnostic)']
        for name in names:
            c = statistics.mean(cost[name][k] for k in ks) if name in cost else 0
            print('%-44s %12.0f | %s' % (name, c, ' '.join('%-18s' % fmt(boot(flipped, lambda k, t=t: hit(bl[name][k], gt[k], t)))
                                                          for t in (0, 1, 2))))
        for other in ('VinePPO-style K=4', 'VinePPO-style K=4, smoothed', 'VinePPO-style K=2'):
            print('[replay] - [%s]: %s' % (other, '   '.join(
                'tol %d %+.0f [%+.0f, %+.0f]' % ((t,) + tuple(100 * v for v in boot(
                    flipped, lambda k, t=t: hit(blame['replay'][k], gt[k], t) - hit(blame[other][k], gt[k], t))))
                for t in (0, 1, 2))))
        nf = [k for k in ks if gt[k] is None]
        print('replay confirmed a flip on %d of %d runs without a ground-truth flip, and on %d of %d with one' % (
            sum(blame['replay, flips only'][k] is not None for k in nf), len(nf),
            sum(blame['replay, flips only'][k] is not None for k in flipped), len(flipped)))
        src = collections.Counter()
        for k in flipped:
            res = info[k]['gt']['scanned'][-1]['rescuing']
            kinds = {r['source'] for r in res}
            src['both' if len(kinds) > 1 else next(iter(kinds))] += 1
        acc = collections.Counter(s['accepted']['source'] for k in ks for s in info[k]['rp']['scanned']
                                  if s['accepted'] and s['original'] and s['original']['accepted'])
        print('rescuing candidates at ground-truth flips came from: %s; replay\'s confirmed flips used: %s' % (
            dict(src), dict(acc)))
        print('ground-truth value just before the flip step, V(s_{j-1}): %s' % sorted(
            round(info[k]['vg'][gt[k] - 1], 2) for k in flipped))


if __name__ == '__main__':
    main(sys.argv[1])
