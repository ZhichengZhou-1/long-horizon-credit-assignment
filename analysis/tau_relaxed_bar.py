"""EXPLORATORY (not pre-registered, written 2026-12-07 after the formal results): the tau-bench retail ground truth with
a lower rescue bar, from the draws already made (no new rollouts).

Pre-registered (credit/tau_formal.py gt_scan): at the first 6 lost-and-stays-lost steps j, every candidate at s_{j-1}
gets 4 draws, those with >= 2 wins 12 more; a flip needs a candidate with >= 12 of 16 wins. Here the bar b is swept
(12 = pre-registered, 10, 8, 6 of 16) over the same scanned steps and the same 16-draw candidates. Caveats: a candidate
that won < 2 of its first 4 draws was never drawn further, so at low bars some rescues are missed (a candidate with
true rate 0.5 fails that screen 31% of the time); scanning stopped at the pre-registered flip, which is also a flip at
every lower bar, so the earliest flip at a lower bar is always found among the scanned steps.

Methods are unchanged (replay blame, VinePPO-style curves, fixed positions; see tau_formal_report.py), plus one
variant from replay's own saved draws:
  replay, looser accept   first of replay's scanned steps where a candidate won >= 3 of its sequential draws before
                          its 2nd loss (pre-registered: 6 wins before 2 losses, then a check of the logged action);
                          else replay's first candidate step
Rates over runs with a flip at that bar, bootstrap 95% intervals over runs (2000 resamples, seed 0).

Usage: python3 tau_relaxed_bar.py FORMAL_DIR
"""
import collections
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alfworld_formal_report import boot, largest_drop, smoothed_drop  # noqa: E402
from tau_formal_report import curve  # noqa: E402

BARS = (12, 10, 8, 6)


def load(d):
    sample = json.loads((d / 'sample.json').read_text())
    runs = {}
    for k in sample['runs']:
        label = json.loads((d / 'runs' / k / 'label.json').read_text())
        draws = [json.loads(x) for x in (d / 'runs' / k / 'draws.jsonl').read_text().splitlines()]
        runs[k] = (label, draws)
    return runs


def main(d):
    runs = load(Path(d))
    info, blame = {}, collections.defaultdict(dict)
    for k, (label, draws) in runs.items():
        T = label['steps']
        alt = collections.defaultdict(lambda: [0, 0])  # (phase, t, cand) -> [wins, draws]
        for x in draws:
            if x['kind'] == 'a':
                a = alt[(x['phase'], x['t'], x['cand'])]
                a[0] += x['won']
                a[1] += 1
        best = {}  # GT scanned step j -> best wins of 16 among candidates drawn 16 times (-1 if none)
        for s in label['gt']['scanned']:
            t = s['step'] - 1
            best[s['step']] = max([w for (ph, tt, _), (w, n) in alt.items() if ph == 'gta' and tt == t and n == 16],
                                  default=-1)
        flips = {b: next((j for j in sorted(best) if best[j] >= b), None) for b in BARS}
        assert flips[12] == label['gt']['flip'], (k, flips, label['gt']['flip'])
        rp = label['replay']
        loose = next((s['step'] for s in rp['scanned'] if max(
            [w for (ph, tt, _), (w, n) in alt.items() if ph == 'ma' and tt == s['step'] - 1], default=0) >= 3), None)
        blame['replay'][k] = rp['blame']
        blame['replay, looser accept'][k] = loose or (rp['candidates'][0] if rp['candidates'] else None)
        for K in (2, 4):
            blame['VinePPO-style K=%d' % K][k] = largest_drop(curve(draws, 'mv', range(K), T)[0])
        blame['VinePPO-style K=4, smoothed'][k] = smoothed_drop(curve(draws, 'mv', range(4), T)[0])
        vg = curve(draws, 'gtv', range(16), T)[0]
        blame['GT value curve, largest drop (diagnostic)'][k] = largest_drop(vg)
        for s in (1, 2, 3):
            blame['always step %d' % s][k] = min(s, T)
        info[k] = dict(stratum=label['stratum'], flips=flips, best=best, v0=vg[0], replay_loose=loose)

    def hit(b, g, tol):
        return float(b is not None and g is not None and abs(b - g) <= tol)

    fmt = lambda x: '%3.0f%% [%3.0f, %3.0f]' % tuple(100 * v for v in x)
    print('EXPLORATORY, not pre-registered: tau-bench retail ground truth with a lower rescue bar (%d runs)' % len(runs))
    print('\nper mixed run: earliest flip at bar 12 / 10 / 8 / 6 of 16 | best rescue (wins of 16) per scanned step | '
          'V(s_0) | replay blame, looser accept')
    for k in sorted(info):
        if info[k]['stratum'] == 'mixed':
            i = info[k]
            print('  %s  %-4s %-4s %-4s %-4s | %-40s | %.2f | %s, %s' % (
                k, *[i['flips'][b] for b in BARS], {j: w for j, w in i['best'].items()}, i['v0'],
                blame['replay'][k], blame['replay, looser accept'][k]))
    for stratum in ('mixed', 'all'):
        ks = sorted(k for k in info if stratum == 'all' or info[k]['stratum'] == stratum)
        for b in BARS:
            gt = {k: info[k]['flips'][b] for k in ks}
            flipped = [k for k in ks if gt[k] is not None]
            pos = collections.Counter(gt[k] for k in flipped)
            print()
            print('=' * 112)
            print('%s, bar %d of 16%s: %d of %d runs have a flip; earliest flip steps %s' % (
                {'mixed': 'MIXED TASKS', 'all': 'POOLED (mixed + always-fail)'}[stratum], b,
                ' (pre-registered)' if b == 12 else '', len(flipped), len(ks), dict(sorted(pos.items()))))
            print('=' * 112)
            if len(flipped) < 2:
                continue
            bestpos = max(pos, key=lambda s: (pos[s], -s))
            bl = dict(blame)
            bl['best fixed position (oracle: step %d)' % bestpos] = {k: bestpos for k in ks}
            print('%-46s | %-18s %-18s %-18s' % ('method', 'exact', 'within 1', 'within 2'))
            for name in ['replay', 'replay, looser accept', 'VinePPO-style K=2', 'VinePPO-style K=4',
                         'VinePPO-style K=4, smoothed', 'always step 1', 'always step 2', 'always step 3',
                         'best fixed position (oracle: step %d)' % bestpos,
                         'GT value curve, largest drop (diagnostic)']:
                print('%-46s | %s' % (name, ' '.join('%-18s' % fmt(boot(flipped, lambda k, t=t: hit(bl[name][k], gt[k], t)))
                                                     for t in (0, 1, 2))))
            for a, o in (('replay', 'VinePPO-style K=4'), ('replay', 'VinePPO-style K=4, smoothed'),
                         ('replay', 'always step 1'), ('replay, looser accept', 'VinePPO-style K=4'),
                         ('replay, looser accept', 'VinePPO-style K=4, smoothed')):
                print('[%s] - [%s]: %s' % (a, o, '   '.join('tol %d %+.0f [%+.0f, %+.0f]' % ((t,) + tuple(
                    100 * v for v in boot(flipped, lambda k, t=t: hit(blame[a][k], gt[k], t) - hit(blame[o][k], gt[k], t))))
                    for t in (0, 1, 2))))


if __name__ == '__main__':
    main(sys.argv[1])
