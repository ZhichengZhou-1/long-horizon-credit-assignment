"""Per-step importance instead of one decisive step: how concentrated is it, and how well do methods rank the steps?

Two ground-truth notions for step j (state s_{j-1}, logged action a_j), from success rates:
  harm    V(s_{j-1}) - V(s_j): how much success the logged action lost. Over a failed run the harms sum to V(s_0).
  regret  max_a Q(s_{j-1}, a) - Q(s_{j-1}, a_j): how much more a different action would have won.
WebShop GT_all: Q of every candidate at every step, 16 draws; V(s_j) = Q(s_{j-1}, a_j) (deterministic environment);
V(s_0) = the task's success rate over its 4 logged episodes (they share the start state).
ALFWorld (results/alfworld_mix30): V(s_t) from 16 policy draws per state; regret is measured only at scanned steps,
so only harm.

1. Concentration of each run's positive importance: share of the largest step; effective number of steps
   (sum^2 / sum of squares). Noise spreads importance over more steps, more so for long, noisy curves (ALFWorld);
   the split-half reliability below says how much of a per-step ground truth is signal. For ALFWorld also the same
   on segments of 5 and 10 steps (segment harm = V at its start - V at its end), where noise cancels inside a segment.
2. Ranking: per-run Spearman between a method's per-step scores and each ground truth (runs where the ground truth
   is not constant), next to the ground truth's own split-half reliability (8 vs 8 draws, 50 random splits).
   Top-3 coverage: share of the ground truth's positive importance in the method's 3 highest-scored steps.
   WebShop methods (first pass, independent seeds): replay M=4 and adaptive (regret estimates); VinePPO-style harm
   from K = 1, 2, 4 continuations of the logged action (V(s_0) from the 4 logged episodes, as for the ground truth).
WebShop rates are weighted to all failed runs by stratum with bootstrap 95% intervals (independent_gt.weighted_rate).

Usage: python3 step_importance.py BENCH_DATA_DIR   (default ~/lhca-bench-data)
"""
import collections
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_credit import spearman  # noqa: E402
from independent_gt import weighted_rate  # noqa: E402

SPLITS = 50


def load(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def pos(xs):
    return [max(0.0, x) for x in xs]


def concentration(xs):
    p = pos(xs)
    s = sum(p)
    if s <= 0:
        return None
    return dict(top1=max(p) / s, eff=s * s / sum(x * x for x in p))


def segments(v, w):
    """Harm of consecutive w-step segments: V(s_a) - V(s_min(a+w, T)) (v: V(s_0..s_T))."""
    T = len(v) - 1
    return [v[a] - v[min(a + w, T)] for a in range(0, T, w)]


def top3(score, gt):
    p = pos(gt)
    s = sum(p)
    if s <= 0:
        return None
    order = sorted(range(len(score)), key=lambda j: (-score[j], j))[:3]
    return sum(p[j] for j in order) / s


def rho(a, b):
    return spearman(a, b) if len(set(b)) > 1 and len(set(a)) > 1 else None


# ------------------------------------------------------------------------------------------------------- WebShop
def webshop(name, reeval, first, source):
    src = {(e['idx'], e['k']): e for e in load(source)}
    v0_goal = collections.defaultdict(list)
    for e in src.values():
        v0_goal[e['idx']].append(e['won'])
    plan16 = [p for p in json.load(open(os.path.join(reeval, 'plan.json'))) if p['kind'] != 'success']
    sizes = json.load(open(os.path.join(reeval, 'sample.json')))['strata_sizes']
    by16 = collections.defaultdict(list)
    for r in load(os.path.join(reeval, 'branches.jsonl')):
        by16[(r['idx'], r['k'], r['t'], r['cand'])].append(r)
    by1 = collections.defaultdict(list)
    for r in load(os.path.join(first, 'branches.jsonl')):
        by1[(r['idx'], r['t'], r['cand'])].append(r)
    steps = collections.defaultdict(dict)
    strata = {}
    for p in plan16:
        steps[(p['idx'], p['k'])][p['t']] = p
        strata[(p['idx'], p['k'])] = p['stratum']
    keys = sorted(steps)
    rng = random.Random(0)
    runs = {}
    for k in keys:
        T = len(src[k]['steps'])
        assert sorted(steps[k]) == list(range(T)), k
        v0 = statistics.mean(v0_goal[k[0]])
        ps = [steps[k][t] for t in range(T)]
        draws16 = [{c: [r['won'] for r in by16[(k[0], k[1], t, c)]] for c in p['cands']} for t, p in enumerate(ps)]
        orig = [p['orig'] for p in ps]

        def gt_from(d):
            q = [{c: statistics.mean(w) for c, w in dt.items() if w} for dt in d]
            qo = [q[t][orig[t]] for t in range(T)]
            v = [v0] + qo                                   # V(s_0) .. V(s_T)
            return dict(regret=[max(q[t].values()) - qo[t] for t in range(T)],
                        harm=[v[j - 1] - v[j] for j in range(1, T + 1)], v=v)
        gt = gt_from(draws16)
        halves = []
        for _ in range(SPLITS):
            a, b = [], []
            for dt in draws16:
                da, db = {}, {}
                for c, w in dt.items():
                    w = w[:]
                    rng.shuffle(w)
                    da[c], db[c] = w[:len(w) // 2], w[len(w) // 2:]
                a.append(da)
                b.append(db)
            halves.append((gt_from(a), gt_from(b)))
        # first-pass methods
        q1 = [{c: [r for r in by1[(k[0], t, c)]] for c in steps[k][t]['cands']} for t in range(T)]
        for t in range(T):  # the first pass and GT_all must describe the same steps
            assert orig[t] in q1[t] and q1[t][orig[t]], (k, t)
        m = {}
        mean = lambda rows: statistics.mean(r['won'] for r in rows) if rows else None
        reg4 = []
        for t in range(T):
            q = {c: mean([r for r in rows if r['m'] < 4]) for c, rows in q1[t].items()}
            q = {c: x for c, x in q.items() if x is not None}
            reg4.append(max(q.values()) - q[orig[t]])
        m['replay M=4 (regret)'] = reg4
        regad = []
        for t in range(T):
            first_s = {c: [r for r in rows if r['m'] == 0] for c, rows in q1[t].items()}
            o = first_s[orig[t]]
            hits = [c for c in first_s if c != orig[t] and first_s[c] and first_s[c][0]['won'] and o and not o[0]['won']]
            use = dict(first_s)
            for c in hits + ([orig[t]] if hits else []):
                use[c] = [r for r in q1[t][c] if r['m'] < 4]
            q = {c: mean(rows) for c, rows in use.items() if rows}
            regad.append(max(q.values()) - q[orig[t]])
        m['replay adaptive (regret)'] = regad
        for K in (1, 2, 4):
            qo = [mean([r for r in q1[t][orig[t]] if r['m'] < K]) for t in range(T)]
            v = [v0] + qo
            m['VinePPO-style K=%d (harm)' % K] = [v[j - 1] - v[j] for j in range(1, T + 1)]
        runs[k] = dict(T=T, v0=v0, gt=gt, halves=halves, m=m)
    return dict(name=name, keys=keys, strata=strata, sizes=sizes, runs=runs)


# ------------------------------------------------------------------------------------------------------ ALFWorld
def alfworld(name, d):
    sample = json.load(open(os.path.join(d, 'sample.json')))
    rng = random.Random(0)
    runs = {}
    for k in sample['runs']:
        draws = load(os.path.join(d, 'runs', k, 'draws.jsonl'))
        T = json.load(open(os.path.join(d, 'runs', k, 'label.json')))['steps']
        gw = collections.defaultdict(list)
        mw = collections.defaultdict(dict)
        for x in draws:
            if x['kind'] == 'v' and x['phase'] == 'gtv':
                gw[x['t']].append(x['won'])
            if x['kind'] == 'v' and x['phase'] == 'mv':
                mw[x['t']][x['rep']] = x['won']

        def gt_from(w):
            v = [statistics.mean(w[t]) for t in range(T)] + [0.0]
            return dict(harm=[v[j - 1] - v[j] for j in range(1, T + 1)], v=v)
        gt = gt_from(gw)
        halves = []
        for _ in range(SPLITS):
            a, b = {}, {}
            for t in range(T):
                w = gw[t][:]
                rng.shuffle(w)
                a[t], b[t] = w[:8], w[8:]
            halves.append((gt_from(a), gt_from(b)))
        m = {}
        for K in (1, 2, 4):
            v = [statistics.mean(mw[t][r] for r in range(K)) for t in range(T)] + [0.0]
            m['VinePPO-style K=%d (harm)' % K] = [v[j - 1] - v[j] for j in range(1, T + 1)]
        runs[k] = dict(T=T, v0=gt['v'][0], gt=gt, halves=halves, m=m)
    keys = sorted(runs)
    return dict(name=name, keys=keys, strata=None, sizes=None, runs=runs)


# -------------------------------------------------------------------------------------------------------- report
def summarize(data, notions):
    keys, runs = data['keys'], data['runs']
    if data['strata']:
        wr = lambda num, den: weighted_rate(keys, data['strata'], data['sizes'], num, den)
    else:
        def wr(num, den):
            ks = [k for k in keys if den(k)]
            if not ks:
                return float('nan'), float('nan'), float('nan')
            rng = random.Random(0)
            est = statistics.mean(num(k) for k in ks)
            bs = sorted(statistics.mean(num(rng.choice(ks)) for _ in ks) for _ in range(2000))
            return est, bs[50], bs[1949]
    f = lambda x, p=False: ('%3.0f%% [%3.0f, %3.0f]' % tuple(100 * v for v in x)) if p else '%.2f [%.2f, %.2f]' % x
    print('=' * 110)
    print('%s: %d failed runs%s' % (data['name'], len(keys), ', weighted to %d by stratum' % sum(data['sizes'].values())
                                     if data['strata'] else ''))
    print('=' * 110)
    for notion in notions:
        conc = {k: concentration(runs[k]['gt'][notion]) for k in keys}
        has = lambda k, c=conc: c[k] is not None
        print('%-7s concentration (runs with any positive %s: %d of %d): largest step %s of the run\'s total, '
              'effective number of steps %s' % (notion, notion, sum(map(has, keys)), len(keys),
                                                f(wr(lambda k: conc[k]['top1'], has), True),
                                                f(wr(lambda k: conc[k]['eff'], has))))
        rel = {}
        for k in keys:
            rs = [rho(a[notion], b[notion]) for a, b in runs[k]['halves']]
            rs = [r for r in rs if r is not None]
            rel[k] = statistics.mean(rs) if rs else None
        print('        ground-truth split-half reliability (Spearman, 8 vs 8 draws): %s over %d runs' % (
            f(wr(lambda k: rel[k], lambda k: rel[k] is not None)), sum(rel[k] is not None for k in keys)))
        for mname in runs[keys[0]]['m']:
            r = {k: rho(runs[k]['m'][mname], runs[k]['gt'][notion]) for k in keys}
            c3 = {k: top3(runs[k]['m'][mname], runs[k]['gt'][notion]) for k in keys}
            print('        %-30s Spearman %s (n=%d) | top-3 coverage %s' % (
                mname, f(wr(lambda k: r[k], lambda k: r[k] is not None)), sum(r[k] is not None for k in keys),
                f(wr(lambda k: c3[k], lambda k: c3[k] is not None), True)))
        print()
    if 'regret' in notions:
        rr = {k: rho(runs[k]['gt']['harm'], runs[k]['gt']['regret']) for k in keys}
        zero_harm = {k: concentration(runs[k]['gt']['harm']) is None for k in keys}
        print('harm vs regret in the ground truth: per-run Spearman %s (n=%d); runs with no positive harm at all '
              '(nothing to lose, e.g. always-fail tasks): %d of %d' % (
                  f(wr(lambda k: rr[k], lambda k: rr[k] is not None)), sum(rr[k] is not None for k in keys),
                  sum(zero_harm.values()), len(keys)))
        print()


def main(root):
    G = os.path.join(root, 'merged_0_99+100_349+350_599')
    D = os.path.join(root, 'grpo1.5b_s0_150')
    M = os.path.join(D, 'merged')
    summarize(webshop('WebShop, GiGPO-7B (GT_all)', os.path.join(root, 'reeval_all'), os.path.join(G, 'branch_full'),
                      os.path.join(G, 'gigpo_eval/gigpo7b_t1.0/episodes.jsonl')), ('regret', 'harm'))
    summarize(webshop('WebShop, GRPO-1.5B (GT_all main sample)', os.path.join(D, 'reeval_all'),
                      os.path.join(M, 'branch_full'), os.path.join(M, 'policy_eval/t1.0/episodes.jsonl')),
              ('regret', 'harm'))
    summarize(webshop('WebShop, GRPO-1.5B (GT_all always-fail batch)', os.path.join(D, 'reeval_all_af'),
                      os.path.join(M, 'branch_full'), os.path.join(M, 'policy_eval/t1.0/episodes.jsonl')),
              ('regret', 'harm'))
    alf = alfworld('ALFWorld, mix30 (formal sample, mixed games)', os.path.join(root, 'alfworld_mix30'))
    summarize(alf, ('harm',))
    for w in (5, 10):
        seg = dict(alf, name='ALFWorld, mix30, segments of %d steps' % w, runs={
            k: dict(r, gt=dict(harm=segments(r['gt']['v'], w)),
                    halves=[(dict(harm=segments(a['v'], w)), dict(harm=segments(b['v'], w))) for a, b in r['halves']],
                    m={n: segments([r['v0']] + [r['v0'] - sum(x[:j + 1]) for j in range(len(x))], w)
                       for n, x in r['m'].items()})
            for k, r in alf['runs'].items()})
        summarize(seg, ('harm',))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/lhca-bench-data'))
