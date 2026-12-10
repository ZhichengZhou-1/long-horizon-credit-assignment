"""Replay vs VinePPO-style state values at per-run matched cost (results/matched_cost/PLAN.md), for the cells run with
credit/tau_formal.py or credit/alfworld_formal.py (one draws.jsonl + label.json per failed run).

Per run r, replay's cost B_r is every LLM call it made there (tau-bench: agent + simulated user calls and 8 proposal
calls per scanned step; ALFWorld: policy calls). VinePPO-style gets the same B_r from the method value draws (phase
mv): passes p = 0, 1, ... over states s_0 .. s_{T-1} in a random order seeded by (run key, p), stopping before the
first draw that would go above B_r. V(s_T) = 0. Blame = largest one-step drop, ties to the earliest step; the 5-state
smoothed drop alongside. Runs whose budget is not used up when the drawn passes run out are 'capped'.

Rates over runs with a ground-truth flip; 95% intervals from a bootstrap over tasks (runs of one task resampled
together; 2000 resamples, seed 0); paired differences the same way.

Usage: python3 matched_cost_report.py ENV DIR [--costs-only]
  ENV: tau (replay variant: 'replay'; with --looser: tau-bench's looser accept) or alfworld
"""
import argparse
import collections
import json
import os
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alfworld_formal_report import largest_drop, smoothed_drop  # noqa: E402
from tau_confirm_report import cboot, looser_accept, task_of  # noqa: E402

PROPOSALS = {'tau': 8, 'alfworld': 0}  # policy calls per scanned step that propose candidates


def cost(x):
    return x['calls'] + x.get('user_calls', 0)


def replay_cost(env, label, draws):
    c = sum(cost(x) for x in draws
            if (x['kind'] == 'v' and x['phase'] == 'mv' and x['rep'] < 2) or x['phase'] in ('ma', 'mc'))
    return c + PROPOSALS[env] * len(label['replay'].get('scanned', []))


def matched_curve(key, draws, T, budget):
    """Value curve from the mv draws bought with `budget`; returns (v, spent, draws per state, capped)."""
    mv = {(x['t'], x['rep']): x for x in draws if x['kind'] == 'v' and x['phase'] == 'mv'}
    passes = 0
    while all((t, passes) in mv for t in range(T)):
        passes += 1
    wins, n, spent = [0] * T, [0] * T, 0
    for p in range(passes):
        order = list(range(T))
        random.Random('%s-%d' % (key, p)).shuffle(order)
        for t in order:
            x = mv[(t, p)]
            if spent + cost(x) > budget:
                return [w / m for w, m in zip(wins, n)] + [0.0], spent, n, False
            spent += cost(x)
            wins[t] += x['won']
            n[t] += 1
    return [w / m for w, m in zip(wins, n)] + [0.0], spent, n, True


def fixed_curve(draws, T, K):
    """VinePPO-style at fixed K (passes 0..K-1), or None if a state lacks them."""
    wins, n, c = [0] * T, [0] * T, 0
    for x in draws:
        if x['kind'] == 'v' and x['phase'] == 'mv' and x['rep'] < K:
            wins[x['t']] += x['won']
            n[x['t']] += 1
            c += cost(x)
    if any(m != K for m in n):
        return None, None
    return [w / K for w in wins] + [0.0], c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('env', choices=['tau', 'alfworld'])
    ap.add_argument('dir', type=Path)
    ap.add_argument('--looser', action='store_true', help="tau-bench: replay = looser accept (the confirmation's primary)")
    ap.add_argument('--costs-only', action='store_true', help='budgets and capping only, no accuracy')
    a = ap.parse_args()
    sample = json.loads((a.dir / 'sample.json').read_text())
    runs = {}
    for k in sample['runs']:
        lp = a.dir / 'runs' / k / 'label.json'
        if lp.exists():
            runs[k] = (json.loads(lp.read_text()),
                       [json.loads(x) for x in (a.dir / 'runs' / k / 'draws.jsonl').read_text().splitlines()])
    rname = 'replay, looser accept' if a.looser else 'replay'
    print('%s matched cost: %s; %d of %d runs with a label; replay variant: %s' % (
        a.env, a.dir, len(runs), len(sample['runs']), rname))
    gt, blame, spent, info = {}, collections.defaultdict(dict), collections.defaultdict(dict), {}
    capped, ratios, per_state = [], [], []
    for k, (label, draws) in sorted(runs.items()):
        T = label['steps']
        gt[k] = label['gt']['flip']
        B = replay_cost(a.env, label, draws)
        rp = label['replay']
        if a.looser:
            blame[rname][k] = looser_accept(label, draws) or (rp['candidates'][0] if rp['candidates'] else None)
        else:
            blame[rname][k] = rp['blame']
        spent[rname][k] = B
        v, s, n, cap = matched_curve(k, draws, T, B)
        blame['VinePPO-style, matched cost'][k] = largest_drop(v)
        blame['VinePPO-style, matched cost, smoothed'][k] = smoothed_drop(v)
        spent['VinePPO-style, matched cost'][k] = spent['VinePPO-style, matched cost, smoothed'][k] = s
        if cap:
            capped.append(k)
        v4, c4 = fixed_curve(draws, T, 4)
        ratios.append(B / c4)
        per_state.append(sum(n) / T)
        for K in range(1, 11):
            vk, ck = fixed_curve(draws, T, K)
            if vk is not None:
                blame['VinePPO-style K=%d' % K][k] = largest_drop(vk)
                spent['VinePPO-style K=%d' % K][k] = ck
        info[k] = dict(T=T, B=B, s=s, n=n, cap=cap)
    ks = sorted(runs)
    flipped = [k for k in ks if gt[k] is not None]
    print('runs %d (%d tasks), with a ground-truth flip %d' % (len(ks), len({task_of(k) for k in ks}), len(flipped)))
    print('replay cost per run: mean %.0f, min %d, max %d; replay / (VinePPO K=4 cost): min %.2f, median %.2f, max %.2f'
          % (statistics.mean(info[k]['B'] for k in ks), min(info[k]['B'] for k in ks), max(info[k]['B'] for k in ks),
             min(ratios), statistics.median(ratios), max(ratios)))
    print('VinePPO at matched cost: draws per state mean %.2f (min %.2f, max %.2f); spent / budget mean %.3f; '
          'capped (passes ran out first) %d runs %s' % (
              statistics.mean(per_state), min(per_state), max(per_state),
              statistics.mean(info[k]['s'] / info[k]['B'] for k in ks), len(capped), capped))
    if a.costs_only or not flipped:
        return

    def hit(b, g, tol):
        return float(b is not None and g is not None and abs(b - g) <= tol)

    fmt = lambda x: '%3.0f%% [%3.0f, %3.0f]' % tuple(100 * v for v in x)
    print('\n%-42s %10s %6s | %-18s %-18s %-18s' % ('method (runs with a ground-truth flip)', 'calls/run', 'runs',
                                                    'exact', 'within 1', 'within 2'))
    names = [rname, 'VinePPO-style, matched cost', 'VinePPO-style, matched cost, smoothed'] + [
        'VinePPO-style K=%d' % K for K in range(1, 11)]
    for name in names:
        have = [k for k in flipped if k in blame[name]]
        if not have:
            continue
        c = statistics.mean(spent[name][k] for k in ks if k in spent[name])
        print('%-42s %10.0f %6d | %s' % (name, c, len(have), ' '.join(
            '%-18s' % fmt(cboot(have, lambda k, t=t: hit(blame[name][k], gt[k], t))) for t in (0, 1, 2))))
    print()
    for o, tag in (('VinePPO-style, matched cost', 'PRIMARY'), ('VinePPO-style, matched cost, smoothed', 'secondary')):
        parts = []
        for t in (0, 1, 2):
            e = cboot(flipped, lambda k, t=t: hit(blame[rname][k], gt[k], t) - hit(blame[o][k], gt[k], t))
            parts.append('tol %d %+.0f [%+.0f, %+.0f]' % ((t,) + tuple(100 * v for v in e)))
        print('%-9s [%s] - [%s]: %s' % (tag, rname, o, '   '.join(parts)))
    # Split by task kind (the label's stratum: always-fail / mixed), exact hits, replay vs the primary comparison.
    o = 'VinePPO-style, matched cost'
    print('\nby task kind (exact):')
    smap = sample.get('stratum') if isinstance(sample.get('stratum'), dict) else {}
    kind = lambda k: runs[k][0].get('stratum') or smap.get(k)
    for st in sorted({kind(k) for k in flipped}, key=str):
        sub = [k for k in flipped if kind(k) == st]
        r = cboot(sub, lambda k: hit(blame[rname][k], gt[k], 0))
        v = cboot(sub, lambda k: hit(blame[o][k], gt[k], 0))
        e = cboot(sub, lambda k: hit(blame[rname][k], gt[k], 0) - hit(blame[o][k], gt[k], 0))
        print('  %-12s runs %3d (%2d tasks) | replay %s | matched %s | diff %+.0f [%+.0f, %+.0f]' % (
            st, len(sub), len({task_of(k) for k in sub}), fmt(r), fmt(v), *(100 * x for x in e)))


if __name__ == '__main__':
    main()
