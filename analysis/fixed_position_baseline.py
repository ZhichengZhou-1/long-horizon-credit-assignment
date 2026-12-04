"""Fixed-position baselines: blame the same step position in every failed run (offline, stdlib only).

Earliest flips cluster at the start of an episode: step 1 is the search query and step 2 is nearly always the first
product click. How far does a pure position prior get, and does replay beat the best one?
Rows added to compare_credit.py's table (same ground truth, stratum weighting, bootstrap 95% intervals):
  always step s                    s = 1, 2, 3 (1-based; a run with fewer steps blames its last step)
  position prior, leave-one-out    for each run, the position that is most often the earliest flip among the OTHER
                                   runs with a flip in this sample (weighted by stratum); needs their labels
  position prior by task kind, LOO the same, but only over other runs of the same task kind (the policy always fails
                                   the task / sometimes solves it; known from its logged episodes)
  best fixed position (oracle)     the one position with the highest weighted earliest-flip rate in this very sample,
                                   picked on the answers it is scored against (upper bound for any fixed position)
  best position per task kind (oracle)  the same, one position per task kind (upper bound for a kind-aware prior; a
                                   leave-one-out prior can fall far below it when two positions are nearly tied)
Then: where the earliest flips are and where replay blames, what the agent did at steps 1 and 2, earliest-flip and
any-flip rates by task kind, and paired differences replay minus each fixed-position row. Without strata (a reeval.py
ground truth such as GT_3) the intervals resample runs.

Usage: python3 fixed_position_baseline.py REEVAL_DIR FIRST_RUN_DIR HCAPO_ACTION_JSONL HCAPO_RESPONSE_JSONL SOURCE_EPISODES
"""
import collections
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_credit as cc  # noqa: E402
from independent_gt import weighted_rate  # noqa: E402

FIXED = (1, 2, 3)
LOO = 'position prior, leave-one-out'
LOO_KIND = 'position prior by task kind, LOO'
ORACLE = 'best fixed position (oracle)'
ORACLE_KIND = 'best position per task kind (oracle)'
REPLAY = ('replay M=4, all candidates', 'replay adaptive (1 + 3 to confirm)', 'replay M=1')


def action_type(a):
    if a.startswith('search'):
        return 'search'
    if re.match(r'^click\[b0[0-9a-z]{8}\]$', a):
        return 'product click'
    if a == 'click[buy now]':
        return 'buy now'
    if a in ('click[next >]', 'click[< prev]', 'click[back to search]'):
        return 'page navigation'
    return 'other click'


def main(reeval, first, hc_action, hc_resp, source):
    info = {}

    def extra(ctx):
        keys, T, gt_first, strata = ctx['keys'], ctx['T'], ctx['gt_first'], ctx['strata']
        n_by = collections.Counter(strata[k] for k in keys) if strata else None
        w = {k: ctx['sizes'][strata[k]] / n_by[strata[k]] if strata else 1.0 for k in keys}
        at = lambda s, k: min(s, T[k] - 1)  # 0-based position s, clipped to the run's last step
        out = collections.OrderedDict()
        for s in FIXED:
            out['always step %d' % s] = ({k: at(s - 1, k) for k in keys}, None, 0, '-')
        kind = {(p['idx'], p['k']): p['kind'] for p in ctx['plan16']}
        pos = collections.defaultdict(collections.Counter)  # task kind ('all' = any) -> weighted earliest-flip positions
        for k, t in gt_first.items():
            pos['all'][t] += w[k]
            pos[kind[k]][t] += w[k]
        chosen = {}
        for name, by_kind in ((LOO, False), (LOO_KIND, True)):
            blame, chosen[name] = {}, collections.Counter()
            for k in keys:
                c = pos[kind[k] if by_kind else 'all'].copy()
                if k in gt_first:
                    c[gt_first[k]] -= w[k]
                s = min(c, key=lambda t: (-c[t], t)) if +c else 0
                chosen[name][(kind[k], s + 1)] += 1
                blame[k] = at(s, k)
            out[name] = (blame, None, 0, '-')
        rate = lambda s, kd: sum(w[k] for k, t in gt_first.items() if at(s, k) == t and kd in ('all', kind[k]))
        best = {kd: min(range(max(T.values())), key=lambda s: (-rate(s, kd), s)) for kd in set(kind.values()) | {'all'}}
        out[ORACLE] = ({k: at(best['all'], k) for k in keys}, None, 0, '-')
        out[ORACLE_KIND] = ({k: at(best[kind[k]], k) for k in keys}, None, 0, '-')
        info.update(w=w, chosen=chosen, oracle={kd: s + 1 for kd, s in best.items() if kd != 'success'})
        return out

    ctx = cc.main(reeval, first, hc_action, hc_resp, source, extra=extra)
    keys, gt_first, gt_flips, strata, T = ctx['keys'], ctx['gt_first'], ctx['gt_flips'], ctx['strata'], ctx['T']
    sizes = ctx['sizes'] if strata else {'all': len(keys)}
    strata = strata or {k: 'all' for k in keys}
    w = info['w']
    kind = {(p['idx'], p['k']): p['kind'] for p in ctx['plan16']}
    blame = {name: b for name, b, _ in ctx['table']}
    groups = [('all', lambda k: True)] + [(kd, (lambda kd: lambda k: kind[k] == kd)(kd))
                                          for kd in ('fail', 'mixed') if any(kind[k] == kd for k in gt_first)]
    wr = lambda num, den: weighted_rate(keys, strata, sizes, num, den)
    fmt = lambda x: '%3.0f%% [%3.0f, %3.0f]' % tuple(100 * v for v in x)
    weighted = ctx['strata'] and 'weighted to all %d failed runs by stratum' % sum(sizes.values())

    def share(counter):
        tot = sum(counter.values())
        return ', '.join('step %d: %.0f%%' % (s + 1, 100 * n / tot) for s, n in counter.most_common(5))

    print()
    print('=' * 100)
    print('WHERE THE DECISIVE STEPS ARE (1-based; %s)' % (weighted or 'counts over all runs of this ground truth'))
    print('=' * 100)
    first_pos, first_n = collections.Counter(), collections.Counter()
    for k, t in gt_first.items():
        first_pos[t] += w[k]
        first_n[t + 1] += 1
    print('earliest flip step, %d runs with a flip:    %s' % (len(gt_first), share(first_pos)))
    print('    (runs in the sample: %s)' % ', '.join('step %d: %d' % x for x in sorted(first_n.items())))
    for name in REPLAY[:2]:
        c = collections.Counter()
        for k in keys:
            b = blame[name][k]
            for t, p in (b.items() if isinstance(b, dict) else [(b, 1.0)]):
                c[t] += p * w[k]
        print('%-40s   %s' % ('%s blames, all %d failed runs:' % (name.split(',')[0].split(' (')[0], len(keys)), share(c)))
    for s in (1, 2):
        c = collections.Counter(action_type(ctx['src'][k]['steps'][s - 1]['action']) for k in keys if T[k] >= s)
        print('agent action at step %d (runs in the sample): %s' % (s, dict(c.most_common())))
    for name in (LOO, LOO_KIND):
        print('%s chose: %s' % (name, ', '.join('%s runs step %d: %d' % (kd, s, n)
                                                 for (kd, s), n in sorted(info['chosen'][name].items()))))
    print('oracle positions: %s' % ', '.join('%s step %d' % x for x in sorted(info['oracle'].items())))

    rows = ['first product click'] + ['always step %d' % s for s in FIXED] + [LOO, LOO_KIND, ORACLE, ORACLE_KIND] + list(REPLAY)
    for title, target in (('EARLIEST FLIP', lambda k: {gt_first[k]}), ('ANY FLIP', lambda k: set(gt_flips[k]))):
        print()
        print('=' * 100)
        print('%s by task kind (%s, 95%% bootstrap)' % (title, weighted or 'runs resampled'))
        print('=' * 100)
        print('%-40s %s' % ('', '   '.join('%-24s' % ('%s (with flip %d)' % (g, sum(1 for k in gt_first if f(k))))
                                          for g, f in groups)))
        if title == 'EARLIEST FLIP':
            print('%-40s %s' % ('uniform (chance level)', '   '.join(
                '%-24s' % fmt(wr(lambda k: 1 / T[k], lambda k, f=f: k in gt_first and f(k))) for _, f in groups)))
        for name in rows:
            b = blame[name]
            print('%-40s %s' % (name, '   '.join('%-24s' % fmt(wr(lambda k: cc.hit(b.get(k), target(k)),
                                                                    lambda k, f=f: k in gt_first and f(k)))
                                                for _, f in groups)))

    print()
    print('=' * 100)
    print('PAIRED: replay minus fixed position, earliest flip (points, 95% bootstrap)')
    print('=' * 100)
    for r in REPLAY[:2]:
        for b in ['always step 1', 'always step 2', LOO, LOO_KIND, ORACLE, ORACLE_KIND]:
            d = lambda k: cc.hit(blame[r].get(k), {gt_first[k]}) - cc.hit(blame[b].get(k), {gt_first[k]})
            print('[%s] - [%s]: %s' % (r, b, '   '.join('%s %+.0f [%+.0f, %+.0f]' % ((g,) + tuple(
                100 * v for v in wr(d, lambda k, f=f: k in gt_first and f(k)))) for g, f in groups)))


if __name__ == '__main__':
    main(*sys.argv[1:6])
