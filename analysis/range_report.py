"""Decisive range (collapse range): does a method's blamed step fall in the stretch of a failed run where the
ground-truth success rate falls most? Added to the tau-bench and ALFWorld 32B pre-registrations on 2026-12-11
(results/tau_retail_32b/PREREGISTRATION.md, results/alfworld_retry_32b/PREREGISTRATION.md, 'Added secondary analysis').

Collapse range of a failed run, from its ground-truth value curve v (16 draws per state; v[T] = V(s_T) = 0; step j is
the logged action in state s_{j-1}): W = ceil(T / DIV) steps (DIV = 10; sensitivity DIV = 5); the W consecutive steps
a .. a+W-1 with the largest drop v[a-1] - v[a+W-1], ties to the earliest a. A run has a range only if that drop is at
least 0.25; runs without one are counted and left out.

A method hits the range when its blamed step lies in a .. a+W-1. The blames are those of matched_cost_report.py,
unchanged: replay (tau-bench: looser accept with --looser), VinePPO-style at matched cost (largest one-step drop and
the 5-state smoothed drop), VinePPO-style at fixed K. Chance = W / T, a step drawn uniformly from 1 .. T.

Reported: per method the in-range rate over runs with a range, and over those that also have a ground-truth flip;
replay minus VinePPO-style at matched cost, paired, 95% interval from the same bootstrap as the primary outcome
(runs of one task resampled together, 2000 resamples, seed 0); where the earliest flip lies relative to the range.
No directional hypothesis: the analysis is descriptive.

Usage: python3 range_report.py ENV DIR [--looser]    ENV: tau or alfworld
"""
import argparse
import collections
import json
import math
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alfworld_formal_report import largest_drop, smoothed_drop  # noqa: E402
from matched_cost_report import fixed_curve, matched_curve, replay_cost  # noqa: E402
from tau_confirm_report import cboot, looser_accept, task_of  # noqa: E402

MIN_DROP = 0.25
DIVS = (10, 5)  # main, sensitivity
MATCHED, SMOOTHED = 'VinePPO-style, matched cost', 'VinePPO-style, matched cost, smoothed'


def collapse_range(v, div):
    """(first step, last step, W) of the collapse range, or None if the largest drop is below MIN_DROP."""
    T = len(v) - 1
    W = math.ceil(T / div)
    a = max(range(1, T - W + 2), key=lambda s: (v[s - 1] - v[s + W - 1], -s))
    return (a, a + W - 1, W) if v[a - 1] - v[a + W - 1] >= MIN_DROP else None


def method_blames(env, key, label, draws, rname, looser):
    """Every method's blamed step on one run, computed exactly as in matched_cost_report.py."""
    T = label['steps']
    rp = label['replay']
    out = {}
    if looser:
        out[rname] = looser_accept(label, draws) or (rp['candidates'][0] if rp['candidates'] else None)
    else:
        out[rname] = rp['blame']
    v, _, _, _ = matched_curve(key, draws, T, replay_cost(env, label, draws))
    out[MATCHED] = largest_drop(v)
    out[SMOOTHED] = smoothed_drop(v)
    for K in range(1, 11):
        vk, _ = fixed_curve(draws, T, K)
        if vk is not None:
            out['VinePPO-style K=%d' % K] = largest_drop(vk)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('env', choices=['tau', 'alfworld'])
    ap.add_argument('dir', type=Path)
    ap.add_argument('--looser', action='store_true', help="tau-bench: replay = looser accept (the 32B run's primary)")
    a = ap.parse_args()
    sample = json.loads((a.dir / 'sample.json').read_text())
    rname = 'replay, looser accept' if a.looser else 'replay'
    gt, curve, blame = {}, {}, {}
    for k in sample['runs']:
        lp = a.dir / 'runs' / k / 'label.json'
        if not lp.exists():
            continue
        label = json.loads(lp.read_text())
        draws = [json.loads(x) for x in (a.dir / 'runs' / k / 'draws.jsonl').read_text().splitlines()]
        v = label['gt']['v']
        assert len(v) == label['steps'] + 1, (k, len(v), label['steps'])
        gt[k], curve[k] = label['gt']['flip'], v
        blame[k] = method_blames(a.env, k, label, draws, rname, a.looser)
    ks = sorted(gt)
    print('%s decisive (collapse) range: %s; %d of %d runs with a label; replay variant: %s; minimum drop %.2f' % (
        a.env, a.dir, len(ks), len(sample['runs']), rname, MIN_DROP))
    names = [rname, MATCHED, SMOOTHED] + ['VinePPO-style K=%d' % K for K in range(1, 11)]
    fmt = lambda x: '%3.0f%% [%3.0f, %3.0f]' % tuple(100 * y for y in x)
    for div in DIVS:
        rng = {k: collapse_range(curve[k], div) for k in ks}
        have = [k for k in ks if rng[k]]
        both = [k for k in have if gt[k] is not None]
        tag = 'MAIN' if div == DIVS[0] else 'sensitivity'
        print('\n=== %s: W = ceil(T / %d) ===' % (tag, div))
        print('runs with a range %d of %d (%d tasks); without: %s' % (
            len(have), len(ks), len({task_of(k) for k in have}), [k for k in ks if not rng[k]]))
        if not have:
            continue
        print('W: median %s, min %d, max %d; range start: median %s; drop: median %.2f' % (
            statistics.median(rng[k][2] for k in have), min(rng[k][2] for k in have), max(rng[k][2] for k in have),
            statistics.median(rng[k][0] for k in have),
            statistics.median(curve[k][rng[k][0] - 1] - curve[k][rng[k][1]] for k in have)))
        inr = lambda k, name: float(blame[k].get(name) is not None and rng[k][0] <= blame[k][name] <= rng[k][1])
        print('\n%-40s | %-28s | %-28s' % ('in range', 'runs with a range', 'runs with a range and a flip'))
        print('%-40s | %6d runs %-18s | %6d runs %-18s' % (
            'chance (W / T)', len(have), fmt(cboot(have, lambda k: rng[k][2] / len(curve[k][1:]))),
            len(both), fmt(cboot(both, lambda k: rng[k][2] / len(curve[k][1:]))) if both else '-'))
        for name in names:
            h1 = [k for k in have if name in blame[k]]
            h2 = [k for k in both if name in blame[k]]
            if not h1:
                continue
            print('%-40s | %6d runs %-18s | %6d runs %-18s' % (
                name, len(h1), fmt(cboot(h1, lambda k: inr(k, name))),
                len(h2), fmt(cboot(h2, lambda k: inr(k, name))) if h2 else '-'))
        print()
        for o in (MATCHED, SMOOTHED):
            parts = []
            for sub, lab in ((have, 'runs with a range'), (both, 'with a flip too')):
                if sub:
                    e = cboot(sub, lambda k: inr(k, rname) - inr(k, o))
                    parts.append('%s %+.0f [%+.0f, %+.0f]' % ((lab,) + tuple(100 * y for y in e)))
            print('[%s] - [%s]: %s' % (rname, o, '   '.join(parts)))
        if both:
            pos = collections.Counter('before' if gt[k] < rng[k][0] else 'after' if gt[k] > rng[k][1] else 'inside'
                                      for k in both)
            print('earliest flip vs range (%d runs with both): inside %d, before %d, after %d' % (
                len(both), pos['inside'], pos['before'], pos['after']))


if __name__ == '__main__':
    main()
