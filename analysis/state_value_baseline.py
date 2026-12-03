"""VinePPO-style Monte Carlo state values vs action-level replay at matched rollout budgets (reviewer point 2).

Offline: uses only rollouts that already exist. VinePPO (Kazemnejad et al., 2024) drops the critic and estimates
V(s_t) as the mean return of K policy rollouts from s_t; the step advantage is A_t = r_t + V(s_{t+1}) - V(s_t).
WebShop's success is terminal and binary, so A_t = V(s_{t+1}) - V(s_t), and the step a state-value method blames
in a failed run is the one with the largest value drop V(s_t) - V(s_{t+1}). The values, independent of GT_all:
  V(s_{t+1}) = success rate of the logged action a_t forced at s_t and then the policy. WebShop transitions are
               deterministic, so these are policy rollouts from s_{t+1}: first pass (4) + reeval16 (16), K <= 20.
  V(s_0)     = success rate of the policy-sampled alternative queries at t=0 (first pass: up to 4 queries x 4
               rollouts, round robin). The logged query is left out because the run was selected for failing.
  V(s_T)     = 0 (the logged last action replays the failure exactly; it falls out of the data).
Blame rules: largest drop with ties split at random (expected hit; primary) / earliest / latest; first drop >= 0.5
or >= 0.25; first 'state flip' V(s_t) >= 0.75 and V(s_{t+1}) <= 0.25 (the GT flip rule with the policy's own value
in place of the best alternative). The rules with a 'first' fall back to the largest drop. The per-step score for
the Spearman correlation with GT regret is the drop.
Oracle state value: the same estimator on GT_all's own M=16 rollouts of the logged action (and of every t=0 query).
It shares rollouts with the labels (a GT flip needs GT's q_success(logged) <= 0.25, which is exactly V(s_{t+1})),
so it is an optimistic reference for VinePPO at any budget.

Budgets are continuation LLM calls (llm_calls in branches.jsonl), counted as in compare_credit.py; both methods
also spend about one call per policy-sampled query (proposals), which is left out for both (< 1% of a budget).
Sub-budgets average R random subsets: VinePPO K of the 20 rollouts per state (and of the t=0 query rollouts);
replay M of the 4 first-pass rollouts per (state, candidate) and c random alternatives per state; adaptive replay
= 1 random rollout per candidate, all 4 for the logged action and for alternatives that won while it lost.
Scoring is compare_credit.py's (same GT, flip rule, stratum weighting, bootstrap 95% intervals). Runs are also
split by task kind: always-fail tasks (0 of 4 policy episodes won) vs mixed tasks.

Usage: python3 state_value_baseline.py REEVAL_ALL_DIR FIRST_RUN_DIR REEVAL16_DIR HCAPO_ACTION_JSONL
    HCAPO_RESPONSE_JSONL SOURCE_EPISODES RUDDER_JSONL OUT_PREFIX
Prints everything (tee it to OUT_PREFIX.txt) and writes OUT_PREFIX.json and OUT_PREFIX_curve.csv.
"""
import collections
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_credit as cc  # noqa: E402
from independent_gt import weighted_rate  # noqa: E402

R = 200  # random subsets per sub-budget
SEED = 0
KS = (1, 2, 4, 8, 12, 16, 20)  # VinePPO rollouts per state
MATCH_KS = (4, 8, 12, 16, 20)
RULES = ('largest drop, ties at random', 'largest drop, ties -> earliest', 'largest drop, ties -> latest',
         'first drop >= 0.5', 'first drop >= 0.25', 'first state flip (0.75 -> 0.25)')
PRIMARY = RULES[0]
REPLAY_GRID = [  # label, M rollouts per candidate, c random alternatives per state (None = all), adaptive
    ('replay M=1, 1 alternative/state', 1, 1, False),
    ('replay M=1, 2 alternatives/state', 1, 2, False),
    ('replay M=1, 3 alternatives/state', 1, 3, False),
    ('replay M=1, 5 alternatives/state', 1, 5, False),
    ('replay M=1, 7 alternatives/state', 1, 7, False),
    ('replay M=1, 9 alternatives/state', 1, 9, False),
    ('replay M=1, all candidates', 1, None, False),
    ('replay adaptive (1 + 3 to confirm)', 1, None, True),
    ('replay M=2, all candidates', 2, None, False),
    ('replay M=3, all candidates', 3, None, False),
    ('replay M=4, all candidates', 4, None, False),
]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def by_m(agg):
    """Rows per (idx, t, cand) sorted by sample index m. branches.jsonl is in completion order, so without this
    'the first K rows' would favour short rollouts."""
    out = collections.defaultdict(list)
    for key, v in agg.items():
        out[key] = sorted(v, key=lambda r: r['m'])
    return out


def agg_rows(path):
    return by_m(cc.q_stats(cc.load(path)))


# ---------------------------------------------------------------- state values (VinePPO-style)

def logged_pool(k, t, src, aggs):
    """Rollouts of the logged action at s_t, i.e. policy rollouts from s_{t+1}, in the order of `aggs`."""
    a = src[k]['steps'][t]['action']
    return [r for agg in aggs for r in agg[(k[0], t, a)]]


def s0_pool(k, plan, agg, src, with_logged=False):
    """Rollouts of the policy-sampled alternative queries at t=0, round robin over the queries
    (with_logged: the logged query counts as one more sampled query; sensitivity check only)."""
    orig = src[k]['steps'][0]['action']
    by = [agg[(k[0], 0, c)] for c in plan[(k[0], 0)]['cands'] if c != orig or with_logged]
    return [b[m] for m in range(max([len(b) for b in by] or [0])) for b in by if m < len(b)]


def pick(rows, n, rng):
    if n is None or n >= len(rows):
        return list(rows)
    return rng.sample(rows, n) if rng else rows[:n]


def state_values(pools, s0, K=None, rng=None, field='won'):
    """V[0..T] from K rollouts per state (first K, or a random K with rng) and the continuation calls they cost."""
    T = len(pools)
    V, calls = [None] * (T + 1), 0
    for t in range(T):
        rs = pick(pools[t], K, rng)
        V[t + 1] = sum(r[field] for r in rs) / len(rs)
        calls += sum(r['llm_calls'] for r in rs)
    rs = pick(s0, K, rng)
    V[0] = sum(r[field] for r in rs) / len(rs) if rs else V[1]  # no alternative query: V(s_0) = Q(s_0, a_0)
    calls += sum(r['llm_calls'] for r in rs)
    return V, calls


def split_max(score):
    """{t: s} -> {t: p}, ties for the maximum split evenly."""
    m = max(score.values())
    ties = [t for t, s in score.items() if s == m]
    return {t: 1.0 / len(ties) for t in ties}


def vine_blame(V, steps, rule):
    """Blame {t: p} and per-step drop for one run."""
    d = {t: round(V[t] - V[t + 1], 9) for t in steps}
    first = None
    if rule == 'largest drop, ties -> earliest':
        return {max(d, key=lambda t: (d[t], -t)): 1.0}, d
    if rule == 'largest drop, ties -> latest':
        return {max(d, key=lambda t: (d[t], t)): 1.0}, d
    if rule.startswith('first drop >= '):
        delta = float(rule.split('>= ')[1])
        first = next((t for t in sorted(d) if d[t] >= delta), None)
    elif rule.startswith('first state flip'):
        first = next((t for t in sorted(d) if V[t] >= cc.FLIP_HI and V[t + 1] <= cc.FLIP_LO), None)
    return ({first: 1.0} if first is not None else split_max(d)), d


# ---------------------------------------------------------------- replay, subsampled

def replay_draw(k, steps, plan1, agg1, rng, M=4, c=None, adaptive=False, ties='earliest'):
    """compare_credit.py's replay on a subset: blame = earliest claimed flip, else the largest regret."""
    est, calls = {}, 0
    for t in steps:
        p = plan1[(k[0], t)]
        orig = p['orig']
        alts = [x for x in p['cands'] if x != orig]
        if c is not None and c < len(alts):
            alts = rng.sample(alts, c) if rng else alts[:c]
        use = {x: pick(agg1[(k[0], t, x)], 1 if adaptive else M, rng) for x in [orig] + alts}
        if adaptive:
            o = use[orig]
            hits = [x for x in alts if use[x] and use[x][0]['won'] and o and not o[0]['won']]
            for x in hits + ([orig] if hits else []):
                use[x] = list(agg1[(k[0], t, x)])
        calls += sum(r['llm_calls'] for v in use.values() for r in v)
        e = cc.point_est({x: [(r['reward'], r['won']) for r in v] for x, v in use.items()}, orig)
        if e:
            est[t] = e
    score = {t: e['regret'] for t, e in est.items()}
    flips = [t for t in sorted(est) if est[t]['flip']]
    if flips:
        b = {flips[0]: 1.0}
    elif ties == 'random':
        b = split_max(score)
    else:
        b = {max(score, key=lambda t: (score[t], -t)): 1.0}
    return b, score, calls


# ---------------------------------------------------------------- evaluation

def evaluate(ctx, draw, n_draws):
    """draw(k, rng) -> (blame {t: p}, score {t: s}, calls); averaged over n_draws subsets (rng None if 1)."""
    gt = ctx['gt']
    rng = random.Random(SEED) if n_draws > 1 else None
    out = {'blame': {}, 'rho': {}, 'rho0': {}, 'calls': {}}
    for k in ctx['keys']:
        acc, rhos, calls = collections.Counter(), [], []
        for _ in range(n_draws):
            b, s, c = draw(k, rng)
            for t, p in b.items():
                acc[t] += p / n_draws
            ts = sorted(set(s) & set(gt[k]))
            rhos.append(cc.spearman([s[t] for t in ts], [gt[k][t]['regret'] for t in ts]))
            calls.append(c)
        out['blame'][k] = dict(acc)
        if any(r is not None for r in rhos):
            out['rho'][k] = mean(r for r in rhos if r is not None)
        out['rho0'][k] = mean(r if r is not None else 0.0 for r in rhos)
        out['calls'][k] = mean(calls)
    out['cost'] = mean(out['calls'].values())
    return out


def scores(ctx, ev, den_extra=lambda k: True):
    """Counts and weighted rates [CI] like compare_credit.py; den_extra restricts to a subset (e.g. a task kind)."""
    gt_first, gt_flips, gt_top = ctx['gt_first'], ctx['gt_flips'], ctx['gt_top']
    b = ev['blame']
    wr = lambda num, den: weighted_rate(ctx['keys'], ctx['strata'], ctx['sizes'], num, den)
    has_f = lambda k: k in gt_first and den_extra(k)
    has_t = lambda k: k in gt_top and den_extra(k)
    s = {'f1': sum(cc.hit(b.get(k), {t}) for k, t in gt_first.items() if den_extra(k)),
         'fa': sum(cc.hit(b.get(k), gt_flips[k]) for k in gt_first if den_extra(k)),
         'tp': sum(cc.hit(b.get(k), {t}) for k, t in gt_top.items() if den_extra(k)),
         'n_flip': sum(1 for k in gt_first if den_extra(k)), 'n_top': sum(1 for k in gt_top if den_extra(k)),
         'w_f1': wr(lambda k: cc.hit(b.get(k), {gt_first[k]}), has_f),
         'w_fa': wr(lambda k: cc.hit(b.get(k), gt_flips[k]), has_f),
         'w_tp': wr(lambda k: cc.hit(b.get(k), {gt_top[k]}), has_t),
         'cost': ev['cost']}
    rho = {k: v for k, v in ev['rho'].items() if den_extra(k)}
    s['rho'], s['rho_n'] = mean(rho.values()), len(rho)
    s['w_rho'] = wr(lambda k: ev['rho'][k], lambda k: k in ev['rho'] and den_extra(k)) if rho else None
    s['w_rho0'] = wr(lambda k: ev['rho0'][k], lambda k: den_extra(k)) if ev['rho0'] else None
    return s


def first_flip_in(ctx, ev, sub):
    """First-flip hits (expected count, n, weighted rate [CI]) on the runs where sub(k) holds."""
    gt_first = ctx['gt_first']
    num = lambda k: cc.hit(ev['blame'].get(k), {gt_first[k]})
    return (sum(num(k) for k in gt_first if sub(k)), sum(1 for k in gt_first if sub(k)),
            weighted_rate(ctx['keys'], ctx['strata'], ctx['sizes'], num, lambda k: k in gt_first and sub(k)))


def paired(ctx, ev_a, ev_b, sub=lambda k: True):
    """Weighted first-flip / any-flip difference a - b with a paired bootstrap interval (same resampled runs)."""
    gt_first, gt_flips = ctx['gt_first'], ctx['gt_flips']
    wr = lambda num: weighted_rate(ctx['keys'], ctx['strata'], ctx['sizes'], num, lambda k: k in gt_first and sub(k))
    h = lambda ev, k, steps: cc.hit(ev['blame'].get(k), steps)
    return (wr(lambda k: h(ev_a, k, {gt_first[k]}) - h(ev_b, k, {gt_first[k]})),
            wr(lambda k: h(ev_a, k, gt_flips[k]) - h(ev_b, k, gt_flips[k])))


pct = lambda r: '%3.0f%% [%3.0f, %3.0f]' % tuple(100 * x for x in r)
dif = lambda r: '%+4.0f pts [%+4.0f, %+4.0f]' % tuple(100 * x for x in r)


def fmt_count(x, n):
    return ('%d/%d' % (x, n)) if abs(x - round(x)) < 1e-9 else ('%.1f/%d' % (x, n))


def as_ev(blame, cost):
    """A compare_credit.py method (one blamed step per run, or {t: p}) in evaluate()'s format."""
    return {'blame': {k: (b if isinstance(b, dict) else {b: 1.0}) for k, b in blame.items()},
            'rho': {}, 'rho0': {}, 'cost': cost}


def main(reeval_all, first, reeval16, hc_action, hc_resp, source, rudder, out_prefix):
    agg16 = agg_rows(os.path.join(reeval16, 'branches.jsonl'))
    state = {}

    def vine_rows(ctx):
        """Deterministic rows for compare_credit.py's table (first K rollouts, as its replay rows use m < M)."""
        src, keys, gt = ctx['src'], ctx['keys'], ctx['gt']
        agg1 = by_m(ctx['agg1'])
        aggA = by_m(ctx['agg16'])  # GT_all's branches (compare_credit names the GT run's aggregate agg16)
        planA = {(p['idx'], p['t']): p for p in ctx['plan16']}
        pools = {k: [logged_pool(k, t, src, [agg1, agg16]) for t in range(ctx['T'][k])] for k in keys}
        s0 = {k: s0_pool(k, ctx['plan1'], agg1, src) for k in keys}
        poolsA = {k: [logged_pool(k, t, src, [aggA]) for t in range(ctx['T'][k])] for k in keys}
        s0A = {k: s0_pool(k, planA, aggA, src) for k in keys}
        state.update(agg1=agg1, pools=pools, s0=s0, poolsA=poolsA, s0A=s0A)
        rows = collections.OrderedDict()
        for name, K, P, S, rule in (('VinePPO-style K=4, ties random', 4, pools, s0, PRIMARY),
                                    ('VinePPO-style K=20, ties random', 20, pools, s0, PRIMARY),
                                    ('VinePPO-style K=20, ties earliest', 20, pools, s0,
                                     'largest drop, ties -> earliest'),
                                    ('VinePPO-style K=20, first drop >= 0.5', 20, pools, s0, 'first drop >= 0.5'),
                                    ('oracle state value (GT_all), ties random', None, poolsA, s0A, PRIMARY)):
            blame, score, calls = {}, {}, []
            for k in keys:
                V, c = state_values(P[k], S[k], K)
                blame[k], score[k] = vine_blame(V, sorted(gt[k]), rule)
                calls.append(c)
            rows[name] = (blame, score, mean(calls), 'calls' if K else 'GTcalls')
        return rows

    print('=' * 100)
    print('1. MAIN TABLE: compare_credit.py with VinePPO-style rows added (first K rollouts; ties at random = expected hits)')
    print('=' * 100)
    ctx = cc.main(reeval_all, first, hc_action, hc_resp, source, rudder, extra=vine_rows)
    keys, gt, T, src = ctx['keys'], ctx['gt'], ctx['T'], ctx['src']
    kind = {(p['idx'], p['k']): p['kind'] for p in ctx['plan16']}
    is_fail, is_mixed = (lambda k: kind[k] == 'fail'), (lambda k: kind[k] == 'mixed')
    report = {'R': R, 'seed': SEED, 'curve': [], 'matched': [], 'kind': {}, 'diag': {}}
    uniform = {'blame': {k: {t: 1.0 / T[k] for t in range(T[k])} for k in keys}, 'rho': {}, 'rho0': {}, 'cost': 0}
    report['chance_first_flip'] = {name: first_flip_in(ctx, uniform, sub) for name, sub in
                                   (('all', lambda k: True), ('always_fail', is_fail), ('mixed', is_mixed))}

    # ------------------------------------------------------------ 2. accuracy vs budget
    print()
    print('=' * 100)
    print('2. ACCURACY VS BUDGET (expected over %d random subsets per point; same GT, flip rule and weighting)' % R)
    print('=' * 100)
    curve = collections.OrderedDict()
    for rule in RULES:
        for K in KS:
            def draw(k, rng, K=K, rule=rule):
                V, c = state_values(state['pools'][k], state['s0'][k], K, rng)
                b, d = vine_blame(V, sorted(gt[k]), rule)
                return b, d, c
            curve[('VinePPO', rule, K)] = evaluate(ctx, draw, R)

        def draw_oracle(k, rng, rule=rule):
            V, c = state_values(state['poolsA'][k], state['s0A'][k])
            b, d = vine_blame(V, sorted(gt[k]), rule)
            return b, d, c
        curve[('oracle', rule, 16)] = evaluate(ctx, draw_oracle, 1)
    for ties in ('earliest', 'random'):
        for label, M, c, adaptive in REPLAY_GRID:
            def draw(k, rng, M=M, c=c, adaptive=adaptive, ties=ties):
                return replay_draw(k, sorted(gt[k]), ctx['plan1'], state['agg1'], rng, M, c, adaptive, ties)
            curve[('replay', ties, label)] = evaluate(ctx, draw, R)
    # sanity: deterministic subsets reproduce compare_credit.py's replay rows
    for label, M, adaptive in (('replay M=4, all candidates', 4, False), ('replay M=1', 1, False),
                               ('replay adaptive (1 + 3 to confirm)', 1, True)):
        ev = evaluate(ctx, lambda k, rng, M=M, a=adaptive: replay_draw(k, sorted(gt[k]), ctx['plan1'], state['agg1'],
                                                                         None, M, None, a), 1)
        ref = ctx['methods'][label][0]
        same = all(ev['blame'][k] == {ref[k]: 1.0} for k in keys)
        print('check: deterministic %s here == compare_credit.py: %s (%.0f calls)' % (label, same, ev['cost']))

    hdr = '%-44s %-34s %9s | %-22s %-22s %-22s %s'
    print()
    print(hdr % ('method', 'blame rule / config', 'calls', 'first flip (x/32, w%)', 'any flip', 'top regret',
                 'spearman: mean (n) | w, undefined=0'))
    rows_csv = []
    for key, ev in curve.items():
        s = scores(ctx, ev)
        meth, rule, cfg = key
        if meth == 'VinePPO':
            name, conf = 'VinePPO-style K=%d' % cfg, rule
        elif meth == 'oracle':
            name, conf = 'oracle state value (GT_all M=16)', rule
        else:
            name, conf = cfg, 'no flip claimed: ties -> %s' % rule
        print(hdr % (name, conf, '%.0f' % s['cost'],
                     '%-7s %s' % (fmt_count(s['f1'], s['n_flip']), pct(s['w_f1'])),
                     '%-7s %s' % (fmt_count(s['fa'], s['n_flip']), pct(s['w_fa'])),
                     '%-7s %s' % (fmt_count(s['tp'], s['n_top']), pct(s['w_tp'])),
                     ('%.2f (%d) | %.2f' % (s['rho'], s['rho_n'], s['w_rho0'][0])) if s['rho'] is not None else '-'))
        row = {'method': name, 'rule': conf, 'calls': s['cost'], 'first_flip': s['f1'], 'any_flip': s['fa'],
               'top_regret': s['tp'], 'n_flip': s['n_flip'], 'n_top': s['n_top'],
               'w_first': s['w_f1'], 'w_any': s['w_fa'], 'w_top': s['w_tp'],
               'spearman': s['rho'], 'spearman_n': s['rho_n'], 'w_spearman': s['w_rho'], 'w_spearman_undef0': s['w_rho0']}
        for kd, sub in (('always_fail', is_fail), ('mixed', is_mixed)):
            row['first_flip_' + kd], row['n_flip_' + kd], row['w_first_' + kd] = first_flip_in(ctx, ev, sub)
        rows_csv.append(row)
        report['curve'].append(row)

    # ------------------------------------------------------------ 3. matched budgets
    print()
    print('=' * 100)
    print('3. MATCHED BUDGETS: replay given at most the budget of VinePPO-style K (the replay config with the largest')
    print('   cost <= it; no selection on accuracy). Paired difference replay - VinePPO, weighted, paired bootstrap.')
    print('   Both use the same tie rule; primary = ties at random.')
    print('=' * 100)
    def pair_line(vlabel, ev_v, rlabel, ev_r, ties, K):
        sv, sr = scores(ctx, ev_v), scores(ctx, ev_r)
        d1, da = paired(ctx, ev_r, ev_v)
        d1f, d1m = paired(ctx, ev_r, ev_v, is_fail)[0], paired(ctx, ev_r, ev_v, is_mixed)[0]
        print('   %-24s %5.0f calls: first flip %-7s %s | %-36s %5.0f calls: %-7s %s'
              % (vlabel, ev_v['cost'], fmt_count(sv['f1'], sv['n_flip']), pct(sv['w_f1']), rlabel, ev_r['cost'],
                 fmt_count(sr['f1'], sr['n_flip']), pct(sr['w_f1'])))
        print('   %-24s replay - VinePPO: first flip %s, any flip %s; first flip on always-fail %s, on mixed %s'
              % ('', dif(d1), dif(da), dif(d1f), dif(d1m)))
        report['matched'].append({'ties': ties, 'K': K, 'vine': vlabel, 'vine_calls': ev_v['cost'], 'replay': rlabel,
                                  'replay_calls': ev_r['cost'], 'vine_first': sv['w_f1'], 'replay_first': sr['w_f1'],
                                  'vine_first_n': sv['f1'], 'replay_first_n': sr['f1'], 'diff_first': d1,
                                  'diff_any': da, 'diff_first_always_fail': d1f, 'diff_first_mixed': d1m})

    for ties, vrule in (('random', PRIMARY), ('earliest', 'largest drop, ties -> earliest')):
        print('-- tie rule: %s (VinePPO rule: %s)' % (ties, vrule))
        grid = sorted(((curve[('replay', ties, lab)]['cost'], lab) for lab, _, _, _ in REPLAY_GRID))
        for K in MATCH_KS:
            ev_v = curve[('VinePPO', vrule, K)]
            below = [g for g in grid if g[0] <= ev_v['cost']]
            if not below:
                print('   K=%d: no replay config this cheap' % K)
                continue
            pair_line('VinePPO K=%d' % K, ev_v, below[-1][1], curve[('replay', ties, below[-1][1])], ties, K)
        print('   named pairs (replay at about half / the same budget; optimistic oracle vs cheap replay):')
        for rlabel, vkey, vlabel in (('replay M=1, all candidates', ('VinePPO', vrule, 20), 'VinePPO K=20'),
                                     ('replay adaptive (1 + 3 to confirm)', ('VinePPO', vrule, 12), 'VinePPO K=12'),
                                     ('replay M=1, all candidates', ('oracle', vrule, 16), 'oracle (GT_all M=16)'),
                                     ('replay M=1, 5 alternatives/state', ('oracle', vrule, 16), 'oracle (GT_all M=16)')):
            pair_line(vlabel, curve[vkey], rlabel, curve[('replay', ties, rlabel)], ties, vlabel)

    # ------------------------------------------------------------ 4. always-fail vs mixed tasks
    print()
    print('=' * 100)
    print('4. ALWAYS-FAIL TASKS (0/4 policy episodes won) vs MIXED TASKS (1-3/4)')
    print('=' * 100)
    by_kind = collections.Counter(kind[k] for k in keys)
    flip_kind = collections.Counter(kind[k] for k in ctx['gt_first'])
    print('failed runs: %s; with a GT_all flip step: %s' % (dict(by_kind), dict(flip_kind)))
    sel = [(lab, curve[('replay', 'random', lab)]) for lab in
           ('replay M=4, all candidates', 'replay M=2, all candidates', 'replay adaptive (1 + 3 to confirm)',
            'replay M=1, all candidates', 'replay M=1, 3 alternatives/state', 'replay M=1, 1 alternative/state')]
    sel += [('VinePPO-style K=%d' % K, curve[('VinePPO', PRIMARY, K)]) for K in (4, 8, 20)]
    sel += [('oracle state value (GT_all M=16)', curve[('oracle', PRIMARY, 16)]), ('uniform (chance level)', uniform)]
    sel += [(lab, as_ev(ctx['methods'][lab][0], ctx['methods'][lab][2])) for lab in
            ('first product click', 'last step', 'RUDDER-style (LSTM return decomposition)',
             'HCAPO action: own outcome, high ratio', 'HCAPO response: success hindsight, low ratio')
            if lab in ctx['methods']]
    khdr = '%-46s %6s | %-26s %-26s | %-26s %-26s'
    print(khdr % ('method (replay/VinePPO: expected over subsets)', 'calls', 'always-fail: first flip',
                  'mixed: first flip', 'always-fail: any flip', 'mixed: any flip'))
    for label, ev in sel:
        sf = scores(ctx, ev, lambda k: kind[k] == 'fail')
        sm = scores(ctx, ev, lambda k: kind[k] == 'mixed')
        print(khdr % (label, '%.0f' % ev['cost'],
                      '%-7s %s' % (fmt_count(sf['f1'], sf['n_flip']), pct(sf['w_f1'])),
                      '%-7s %s' % (fmt_count(sm['f1'], sm['n_flip']), pct(sm['w_f1'])),
                      '%-7s %s' % (fmt_count(sf['fa'], sf['n_flip']), pct(sf['w_fa'])),
                      '%-7s %s' % (fmt_count(sm['fa'], sm['n_flip']), pct(sm['w_fa']))))
        report['kind'][label] = {'fail': {x: sf[x] for x in ('f1', 'fa', 'n_flip', 'w_f1', 'w_fa', 'cost')},
                                 'mixed': {x: sm[x] for x in ('f1', 'fa', 'n_flip', 'w_f1', 'w_fa', 'cost')}}

    # value diagnostics: are the state values flat on always-fail tasks? what is V at the GT flip step?
    print()
    print('state values (all K=20 rollouts; oracle = GT_all\'s 16), per failed run:')
    dh = '%-10s %-8s %4s | %-10s %-10s %-14s | %-26s %-26s'
    print(dh % ('values', 'kind', 'runs', 'mean V(s_t)', 'max V(s_t)', 'max drop<0.25',
                'GT first flip t*: V(s_t*)', 'share V(s_t*) >= 0.5'))
    for vname, P, S in (('K=20', state['pools'], state['s0']), ('oracle', state['poolsA'], state['s0A'])):
        for kd in ('fail', 'mixed'):
            ks = [k for k in keys if kind[k] == kd]
            if not ks:  # e.g. a sample of always-fail runs only
                continue
            Vs = {k: state_values(P[k], S[k])[0] for k in ks}
            flat = [k for k in ks if max(Vs[k][t] - Vs[k][t + 1] for t in range(T[k])) < 0.25]
            at = [Vs[k][ctx['gt_first'][k]] for k in ks if k in ctx['gt_first']]
            print(dh % (vname, kd, len(ks), '%.3f' % mean(mean(Vs[k][:T[k]]) for k in ks),
                        '%.3f' % mean(max(Vs[k]) for k in ks), '%d/%d' % (len(flat), len(ks)),
                        'mean %.3f (n=%d)' % (mean(at), len(at)) if at else '-',
                        '%d/%d' % (sum(v >= 0.5 for v in at), len(at)) if at else '-'))
            report['diag']['%s/%s' % (vname, kd)] = {
                'runs': len(ks), 'mean_V': mean(mean(Vs[k][:T[k]]) for k in ks), 'mean_max_V': mean(max(Vs[k]) for k in ks),
                'flat_runs': len(flat), 'V_at_first_flip': at}
    print('(at a GT flip step some alternative succeeds >= 0.75 by definition; V(s_t*) is what the policy itself gets'
          ' there, so a drop can only appear where the policy usually does better than its logged action)')

    # ------------------------------------------------------------ 5. sensitivity of the state-value baseline
    print()
    print('=' * 100)
    print('5. SENSITIVITY (VinePPO-style, largest drop, ties at random; K<20 expected over %d subsets)' % R)
    print('=' * 100)
    s0_variants = {
        'V(s_0) = alternative queries (main)': state['s0'],
        'V(s_0) also counts the logged query': {k: s0_pool(k, ctx['plan1'], state['agg1'], src, True) for k in keys},
        'no V(s_0): never blames t=0 by a drop': {k: [] for k in keys}}
    shdr = '%-40s %-14s %6s | %-22s %-22s %-22s %s'
    print(shdr % ('variant', 'values on', 'calls', 'first flip', 'any flip', 'top regret', 'spearman (n) | undef=0'))
    for vname, S0 in s0_variants.items():
        for field in ('won', 'reward'):
            for K in (4, 20):
                def draw(k, rng, K=K, S0=S0, field=field):
                    V, c = state_values(state['pools'][k], S0[k], K, rng, field)
                    b, d = vine_blame(V, sorted(gt[k]), PRIMARY)
                    return b, d, c
                ev = evaluate(ctx, draw, R if K < 20 else 1)
                s = scores(ctx, ev)
                fld = 'success' if field == 'won' else 'score (reward)'
                print(shdr % (vname, fld, '%.0f' % ev['cost'] if K else '-',
                              'K=%-2d %-7s %s' % (K, fmt_count(s['f1'], s['n_flip']), pct(s['w_f1'])),
                              '%-7s %s' % (fmt_count(s['fa'], s['n_flip']), pct(s['w_fa'])),
                              '%-7s %s' % (fmt_count(s['tp'], s['n_top']), pct(s['w_tp'])),
                              ('%.2f (%d) | %.2f' % (s['rho'], s['rho_n'], s['w_rho0'][0])) if s['rho'] is not None
                              else '-'))
                report.setdefault('sensitivity', []).append(
                    {'variant': vname, 'values': fld, 'K': K, 'calls': ev['cost'], 'first': s['f1'], 'w_first': s['w_f1'],
                     'any': s['fa'], 'top': s['tp'], 'spearman': s['rho'], 'spearman_n': s['rho_n']})
    for field in ('won', 'reward'):
        ev = evaluate(ctx, lambda k, rng, field=field: (lambda V: vine_blame(V[0], sorted(gt[k]), PRIMARY) + (V[1],))(
            state_values(state['poolsA'][k], state['s0A'][k], None, None, field)), 1)
        s = scores(ctx, ev)
        print(shdr % ('oracle (GT_all M=16 rollouts)', 'success' if field == 'won' else 'score (reward)',
                      '%.0f' % ev['cost'], '     %-7s %s' % (fmt_count(s['f1'], s['n_flip']), pct(s['w_f1'])),
                      '%-7s %s' % (fmt_count(s['fa'], s['n_flip']), pct(s['w_fa'])),
                      '%-7s %s' % (fmt_count(s['tp'], s['n_top']), pct(s['w_tp'])),
                      ('%.2f (%d) | %.2f' % (s['rho'], s['rho_n'], s['w_rho0'][0])) if s['rho'] is not None else '-'))

    # ------------------------------------------------------------ outputs
    with open(out_prefix + '_curve.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'rule', 'calls_per_traj', 'first_flip', 'n_flip', 'w_first', 'w_first_lo', 'w_first_hi',
                    'any_flip', 'w_any', 'w_any_lo', 'w_any_hi', 'top_regret', 'n_top', 'w_top', 'w_top_lo', 'w_top_hi',
                    'spearman', 'spearman_n', 'w_spearman_undef0',
                    'first_flip_always_fail', 'n_flip_always_fail', 'w_first_always_fail', 'w_first_always_fail_lo',
                    'w_first_always_fail_hi', 'first_flip_mixed', 'n_flip_mixed', 'w_first_mixed', 'w_first_mixed_lo',
                    'w_first_mixed_hi'])
        for r in rows_csv:
            w.writerow([r['method'], r['rule'], '%.1f' % r['calls'], '%.3f' % r['first_flip'], r['n_flip']]
                       + ['%.4f' % x for x in r['w_first']] + ['%.3f' % r['any_flip']] + ['%.4f' % x for x in r['w_any']]
                       + ['%.3f' % r['top_regret'], r['n_top']] + ['%.4f' % x for x in r['w_top']]
                       + ['%.4f' % r['spearman'] if r['spearman'] is not None else '', r['spearman_n'],
                          '%.4f' % r['w_spearman_undef0'][0]]
                       + [x for kd in ('always_fail', 'mixed') for x in
                          ['%.3f' % r['first_flip_' + kd], r['n_flip_' + kd]] + ['%.4f' % v for v in r['w_first_' + kd]]])
    with open(out_prefix + '.json', 'w') as f:
        json.dump(report, f, indent=1, default=str)
    print()
    print('wrote %s_curve.csv and %s.json' % (out_prefix, out_prefix))


if __name__ == '__main__':
    main(*sys.argv[1:9])
