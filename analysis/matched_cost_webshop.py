"""WebShop: adaptive replay vs VinePPO-style state values at per-run matched cost (results/matched_cost/PLAN.md,
section 'WebShop cells'). Offline: uses the existing first-pass, reeval16 and GT_all rollouts only.

On each of R random draws (seed 0, as analysis/state_value_baseline.py), adaptive replay draws its rollouts and costs
c; VinePPO-style then gets c on that run: passes p = 0, 1, ... over states s_0 .. s_T (pool of s_0: the policy's own
t=0 queries; pool of s_{t+1}: rollouts of the logged action a_t, first pass then reeval16), in a random order seeded by
(run, p), adding rollout p of each pool that has one, stopping before the first rollout that would go above c. Runs
where the pools run out first are 'capped'. Both blame with ties at random (expected hit; primary) or to the
earliest step. Scoring, weighting and paired bootstrap: compare_credit.py / state_value_baseline.py.

Usage: python3 matched_cost_webshop.py GT_ALL_DIR MERGED_DIR SOURCE_EPISODES [--costs-only]
  MERGED_DIR holds branch_full, reeval16, hcapo_action, hcapo_response
"""
import argparse
import collections
import contextlib
import io
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_credit as cc  # noqa: E402
import state_value_baseline as sv  # noqa: E402

RULE = {'random': sv.PRIMARY, 'earliest': 'largest drop, ties -> earliest'}


def matched_values(k, pools, s0, budget):
    """V[0..T] from the rollouts bought with `budget`; (V, spent, rollouts per state, capped)."""
    states = [s0] + pools  # index 0: s_0; index t+1: s_{t+1}
    got = [[] for _ in states]
    spent, p = 0, 0
    while any(p < len(s) for s in states):
        order = list(range(len(states)))
        random.Random('%s-%d-%d' % (k[0], k[1], p)).shuffle(order)
        for i in order:
            if p >= len(states[i]):
                continue
            r = states[i][p]
            if spent + r['llm_calls'] > budget:
                return finish(got), spent, [len(g) for g in got], False
            spent += r['llm_calls']
            got[i].append(r)
        p += 1
    return finish(got), spent, [len(g) for g in got], True


def finish(got):
    V = [sum(r['won'] for r in g) / len(g) if g else None for g in got]
    if V[0] is None:  # no t=0 query rollouts: V(s_0) = Q(s_0, a_0), as state_value_baseline.state_values
        V[0] = V[1]
    return V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gt_all')
    ap.add_argument('merged')
    ap.add_argument('source')
    ap.add_argument('--costs-only', action='store_true')
    a = ap.parse_args()
    m = a.merged
    with contextlib.redirect_stdout(io.StringIO()):
        ctx = cc.main(a.gt_all, m + '/branch_full', m + '/hcapo_action/hcapo_scores.jsonl',
                      m + '/hcapo_response/hcapo_scores.jsonl', a.source)
    agg16 = sv.agg_rows(m + '/reeval16/branches.jsonl')
    agg1 = sv.by_m(ctx['agg1'])
    keys, gt, src = ctx['keys'], ctx['gt'], ctx['src']
    pools = {k: [sv.logged_pool(k, t, src, [agg1, agg16]) for t in range(ctx['T'][k])] for k in keys}
    s0 = {k: sv.s0_pool(k, ctx['plan1'], agg1, src) for k in keys}
    kind = {(p['idx'], p['k']): p['kind'] for p in ctx['plan16']}
    print('WebShop matched cost: GT %s; %d failed runs in the GT sample, %d with a GT flip' % (
        a.gt_all, len(keys), len(ctx['gt_first'])))

    stats = collections.defaultdict(list)

    def replay(k, rng, ties):
        return sv.replay_draw(k, sorted(gt[k]), ctx['plan1'], agg1, rng, adaptive=True, ties=ties)

    def vine(k, rng, ties, smoothed=False):
        _, _, c = replay(k, rng, ties)  # the same rng calls as the replay evaluation: the same draw, its cost
        V, spent, n, cap = matched_values(k, pools[k], s0[k], c)
        if ties == 'random' and not smoothed:
            stats[k].append((c, spent, sum(n) / len(n), cap))
        b, d = sv.vine_blame(V, sorted(gt[k]), RULE[ties])
        return b, d, spent

    ev = {}
    for ties in ('random', 'earliest'):
        ev[('replay', ties)] = sv.evaluate(ctx, lambda k, rng, t=ties: replay(k, rng, t), sv.R)
        ev[('vine', ties)] = sv.evaluate(ctx, lambda k, rng, t=ties: vine(k, rng, t), sv.R)
    capped = sorted(k for k in keys if any(x[3] for x in stats[k]))
    ratio = [statistics.mean(x[1] / x[0] for x in stats[k]) for k in keys]
    print('adaptive replay cost per run (mean over draws): mean %.0f; VinePPO rollouts per state at matched cost: '
          'mean %.1f (min %.1f, max %.1f); spent / budget mean %.3f' % (
              statistics.mean(statistics.mean(x[0] for x in stats[k]) for k in keys),
              statistics.mean(x[2] for k in keys for x in stats[k]), min(x[2] for k in keys for x in stats[k]),
              max(x[2] for k in keys for x in stats[k]), statistics.mean(ratio)))
    print('capped (pools ran out before the budget on at least one draw): %d of %d runs; with a GT flip: %d; '
          'share of all draws capped: %.2f' % (
              len(capped), len(keys), sum(k in ctx['gt_first'] for k in capped),
              statistics.mean(float(x[3]) for k in keys for x in stats[k])))
    if a.costs_only:
        return
    is_fail = lambda k: kind[k] == 'fail'
    is_mixed = lambda k: kind[k] == 'mixed'
    for ties in ('random', 'earliest'):
        r, v = ev[('replay', ties)], ev[('vine', ties)]
        sr, svv = sv.scores(ctx, r), sv.scores(ctx, v)
        d1, da = sv.paired(ctx, r, v)
        print('\nties %s%s' % (ties, ' (PRIMARY)' if ties == 'random' else ''))
        for name, e, s in (('adaptive replay', r, sr), ('VinePPO-style, matched cost', v, svv)):
            print('  %-30s %6.0f calls | first flip %-8s %s | any flip %-8s %s' % (
                name, e['cost'], sv.fmt_count(s['f1'], s['n_flip']), sv.pct(s['w_f1']),
                sv.fmt_count(s['fa'], s['n_flip']), sv.pct(s['w_fa'])))
        print('  replay - VinePPO: first flip %s, any flip %s' % (sv.dif(d1), sv.dif(da)))
        for lab, sub in (('always-fail', is_fail), ('mixed', is_mixed)):
            n = sum(1 for k in ctx['gt_first'] if sub(k))
            if n:
                print('    on %-11s (%2d runs with a flip): first flip replay %s, VinePPO %s, diff %s' % (
                    lab, n, sv.pct(sv.first_flip_in(ctx, r, sub)[2]), sv.pct(sv.first_flip_in(ctx, v, sub)[2]),
                    sv.dif(sv.paired(ctx, r, v, sub)[0])))


if __name__ == '__main__':
    main()
