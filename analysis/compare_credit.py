"""Phase 2 first comparison: which step does each credit method blame, and how often is it right?

Ground truth (GT16): the independent M=16 re-estimate (reeval.py) of the original action, the best-Q
candidate and the best-success candidate at every step of the failed trajectories on solvable goals.
REEVAL_DIR can also be a reeval_all.py run (GT_all: every candidate, on a subsample of the failed runs drawn
separately from runs with and without a flip under reeval16); the counts are then followed by the same rates
weighted to all failed runs by stratum, with bootstrap 95% intervals (independent_gt.weighted_rate).
  flip step      q_success(orig) <= 0.25 and some alternative >= 0.75
  top-regret     step with the largest q(best) - q(orig), counted when >= 0.25
Methods (each blames one step per trajectory; per-step scores are also correlated with GT16 regret):
  zero cost      last step, uniform, first product click
  HCAPO-style    from hcapo_score.py, action-only and whole-response spans; 'succ' (success hindsight,
                 low ratio = blame) and 'own' (real outcome, high ratio = blame); policy confidence
                 (low log-prob of the action without hindsight = blame)
  RUDDER-style   optional (rudder.py): cross-fitted return-decomposition contributions; most negative = blame
  replay         from the first branch run (independent samples): M=4 all candidates, M=1, adaptive
                 (1 sample, confirm hits with 3 more); blame = earliest claimed flip, else max regret
Also reports how much of the first run's regret survives re-estimation (winner's curse).

Usage: python3 compare_credit.py REEVAL_DIR FIRST_RUN_DIR HCAPO_ACTION_JSONL HCAPO_RESPONSE_JSONL SOURCE_EPISODES
    [RUDDER_JSONL]
"""
import collections
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from independent_gt import weighted_rate  # noqa: E402

FLIP_LO, FLIP_HI, REGRET_MIN = 0.25, 0.75, 0.25
RUDDER_SRC = 'gigpo7b_t1.0'  # rudder.py rows of the source rollouts (episodes dir name)


def load(path):
    return [json.loads(l) for l in open(path)]


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 3 or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else None


def q_stats(rows):
    agg = collections.defaultdict(list)
    for r in rows:
        agg[(r['idx'], r['t'], r['cand'])].append(r)
    return agg


def hit(b, steps):
    """1 if the blamed step b is in steps; b may also be {step: probability} (a method that splits ties at random,
    or an average over random subsamples), which gives the expected hit."""
    if isinstance(b, dict):
        return sum(p for t, p in b.items() if t in steps)
    return int(b in steps)


def point_est(cands_rows, orig):
    """cands_rows: {cand: [(reward, won)]} -> (regret, flip)."""
    st = {c: (sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v)) for c, v in cands_rows.items() if v}
    if orig not in st:
        return None
    qo, so = st[orig]
    alts = [v for c, v in st.items() if c != orig]
    return {'regret': max(v[0] for v in st.values()) - qo,
            'flip': so <= FLIP_LO and max([v[1] for v in alts], default=0) >= FLIP_HI}


def main(reeval, first, hc_action, hc_resp, source, rudder=None, extra=None):
    """extra: optional callable(ctx) -> {name: (blame, score, cost, unit)}, rows appended to the table
    (state_value_baseline.py adds the VinePPO-style rows this way). Returns ctx (GT, inputs, methods, table)."""
    src = {(e['idx'], e['k']): e for e in load(source)}
    plan16 = json.load(open(os.path.join(reeval, 'plan.json')))
    agg16 = q_stats(load(os.path.join(reeval, 'branches.jsonl')))
    # reeval_all.py runs are a stratified sample (flip / no flip under reeval16): also report weighted rates
    strata = {(p['idx'], p['k']): p['stratum'] for p in plan16 if p.get('stratum', 'success') != 'success'}
    sizes = json.load(open(os.path.join(reeval, 'sample.json')))['strata_sizes'] if strata else None
    plan1 = {(p['idx'], p['t']): p for p in json.load(open(os.path.join(first, 'plan.json')))}
    agg1 = q_stats(load(os.path.join(first, 'branches.jsonl')))

    gt, first_reg = collections.defaultdict(dict), []
    for p in plan16:
        if p['kind'] == 'success':  # reeval_all.py runs also hold the success controls
            continue
        e = point_est({c: [(r['reward'], r['won']) for r in agg16[(p['idx'], p['t'], c)]] for c in p['cands']}, p['orig'])
        if e is None:
            continue
        gt[(p['idx'], p['k'])][p['t']] = e
        if 'first_run' in p:  # reeval.py only; reeval_all.py re-estimates every candidate
            fr = p['first_run']
            first_reg.append((max(v[0] for v in fr.values()) - fr[p['orig']][0], e['regret']))
    keys = sorted(gt)
    T = {k: len(src[k]['steps']) for k in keys}
    gt_flips = {k: sorted(t for t, e in gt[k].items() if e['flip']) for k in keys}
    gt_first = {k: v[0] for k, v in gt_flips.items() if v}
    gt_top = {}
    for k in keys:
        t = max(gt[k], key=lambda t: (gt[k][t]['regret'], -t))
        if gt[k][t]['regret'] >= REGRET_MIN:
            gt_top[k] = t

    print('Phase 2 comparison on %d failed trajectories of solvable goals' % len(keys))
    gt_name = 'GT16 (independent M=16 re-estimate)'
    if strata:
        sp = os.path.join(reeval, 'summary.json')
        summ = json.load(open(sp)) if os.path.exists(sp) else {}
        gt_name = 'GT_all (reeval_all.py: every candidate, fresh seed %s, M=%s)' % (summ.get('seed', '?'), summ.get('m', '?'))
        n_by = collections.Counter(strata[k] for k in keys)
        print('stratified sample (flip / no flip under reeval16): %s'
              % ', '.join('%s %d of %d' % (s, n_by[s], n) for s, n in sizes.items()))
    print('%s: %d trajectories with a flip step (%d flip steps in all), %d with top regret >= %.2f'
          % (gt_name, len(gt_first), sum(len(v) for v in gt_flips.values()), len(gt_top), REGRET_MIN))
    if first_reg:
        a, b = zip(*first_reg)
        big = [(x, y) for x, y in first_reg if x >= REGRET_MIN]
        print('winner\'s curse: mean regret first run %.3f -> re-estimated %.3f; at steps with first-run regret >= %.2f: '
              '%.3f -> %.3f (n=%d)' % (statistics.mean(a), statistics.mean(b), REGRET_MIN,
                                       statistics.mean(x for x, _ in big), statistics.mean(y for _, y in big), len(big)))

    methods = collections.OrderedDict()  # name -> (blame step per traj, per-step blame score per traj, cost per traj, cost unit)
    methods['last step'] = ({k: T[k] - 1 for k in keys}, {k: {t: t for t in gt[k]} for k in keys}, 0, '-')
    fp = {}
    for k in keys:
        fp[k] = next((t for t, s in enumerate(src[k]['steps']) if re.match(r'^click\[b0[0-9a-z]{8}\]$', s['action'])), 0)
    methods['first product click'] = (fp, None, 0, '-')

    for label, path in (('action', hc_action), ('response', hc_resp)):
        sc = collections.defaultdict(dict)
        for r in load(path):
            sc[(r['idx'], r['k'])][r['t']] = r
        def mk(field, sign):
            blame, score = {}, {}
            for k in keys:
                rows = {t: v for t, v in sc[k].items() if t in gt[k]}
                if not rows:
                    continue
                score[k] = {t: sign * v[field] for t, v in rows.items()}
                blame[k] = max(score[k], key=lambda t: (score[k][t], -t))
            return blame, score
        n_fwd = statistics.mean(len(sc[k]) for k in keys)
        methods['HCAPO %s: success hindsight, low ratio' % label] = mk('ratio_succ', -1) + (n_fwd, 'fwd')
        methods['HCAPO %s: own outcome, high ratio' % label] = mk('ratio_own', 1) + (n_fwd, 'fwd')
        methods['policy confidence (%s): low log-prob' % label] = mk('logp_base', -1) + (n_fwd, 'fwd')

    if rudder:
        sc = collections.defaultdict(dict)
        for r in load(rudder):
            if r['src'] == RUDDER_SRC:
                sc[(r['idx'], r['k'])][r['t']] = r['contrib']
        blame, score = {}, {}
        for k in keys:
            rows = {t: -c for t, c in sc[k].items() if t in gt[k]}
            if rows:
                score[k] = rows
                blame[k] = max(rows, key=lambda t: (rows[t], -t))
        methods['RUDDER-style (LSTM return decomposition)'] = (blame, score, 0, '-')

    def replay(m_max, adaptive=False):
        blame, score, costs = {}, {}, []
        for k in keys:
            est, cost = {}, 0
            for t in gt[k]:
                p = plan1[(k[0], t)]
                if adaptive:
                    first_s = {c: [r for r in agg1[(k[0], t, c)] if r['m'] == 0] for c in p['cands']}
                    use = dict(first_s)
                    o = first_s.get(p['orig'])
                    hits = [c for c in p['cands'] if c != p['orig'] and first_s[c] and first_s[c][0]['won'] and o and not o[0]['won']]
                    for c in hits + ([p['orig']] if hits else []):
                        use[c] = [r for r in agg1[(k[0], t, c)] if r['m'] < 4]
                else:
                    use = {c: [r for r in agg1[(k[0], t, c)] if r['m'] < m_max] for c in p['cands']}
                cost += sum(r['llm_calls'] for v in use.values() for r in v)
                e = point_est({c: [(r['reward'], r['won']) for r in v] for c, v in use.items()}, p['orig'])
                if e:
                    est[t] = e
            costs.append(cost)
            score[k] = {t: e['regret'] for t, e in est.items()}
            flips = [t for t, e in sorted(est.items()) if e['flip']]
            blame[k] = flips[0] if flips else max(score[k], key=lambda t: (score[k][t], -t))
        return blame, score, statistics.mean(costs), 'calls'
    methods['replay M=4, all candidates'] = replay(4)
    methods['replay adaptive (1 + 3 to confirm)'] = replay(4, adaptive=True)
    methods['replay M=1'] = replay(1)
    ctx = {'keys': keys, 'T': T, 'src': src, 'gt': gt, 'gt_flips': gt_flips, 'gt_first': gt_first, 'gt_top': gt_top,
           'strata': strata, 'sizes': sizes, 'plan1': plan1, 'agg1': agg1, 'plan16': plan16, 'agg16': agg16,
           'methods': methods}
    if extra:
        methods.update(extra(ctx))

    print()
    hdr = '%-46s %12s | %-12s %-12s %-12s %-10s'
    print(hdr % ('method (blames one step per trajectory)', 'cost/traj', 'first flip', 'any flip', 'top regret', 'spearman'))
    print(hdr % ('uniform (chance level)', '0', '%.1f/%d' % (sum(1 / T[k] for k in gt_first), len(gt_first)),
                 '%.1f/%d' % (sum(len(gt_flips[k]) / T[k] for k in gt_first), len(gt_first)),
                 '%.1f/%d' % (sum(1 / T[k] for k in gt_top), len(gt_top)), '-'))
    table = []
    for name, (blame, score, cost, unit) in methods.items():
        f1 = sum(hit(blame.get(k), {t}) for k, t in gt_first.items())
        fa = sum(hit(blame.get(k), gt_flips[k]) for k in gt_first)
        tp = sum(hit(blame.get(k), {t}) for k, t in gt_top.items())
        cnt = '%d/%d' if all(isinstance(x, int) for x in (f1, fa, tp)) else '%.1f/%d'
        rho = {}
        if score:
            for k in keys:
                if k in score:
                    ts = sorted(set(score[k]) & set(gt[k]))
                    r = spearman([score[k][t] for t in ts], [gt[k][t]['regret'] for t in ts])
                    if r is not None:
                        rho[k] = r
        print(hdr % (name, ('%.0f %s' % (cost, unit)) if unit != '-' else '0',
                     cnt % (f1, len(gt_first)), cnt % (fa, len(gt_first)), cnt % (tp, len(gt_top)),
                     ('%.2f (n=%d)' % (statistics.mean(list(rho.values())), len(rho))) if rho else '-'))
        table.append((name, blame, rho))

    if strata:  # same rates, weighted to the whole population of failed runs
        wr = lambda num, den: weighted_rate(keys, strata, sizes, num, den)
        pct = lambda r: '%3.0f%% [%2.0f, %3.0f]' % tuple(100 * x for x in r)
        has_flip, has_top = (lambda k: k in gt_first), (lambda k: k in gt_top)
        whdr = '%-46s %12s | %-16s %-16s %-16s %s'
        print()
        print('weighted to all %d failed runs by stratum, with 95%% bootstrap intervals (runs resampled within each '
              'stratum; spearman = weighted mean of the per-trajectory correlations)' % sum(sizes.values()))
        print(whdr % ('method', '', 'first flip', 'any flip', 'top regret', 'spearman'))
        print(whdr % ('uniform (chance level)', '', pct(wr(lambda k: 1 / T[k], has_flip)),
                      pct(wr(lambda k: len(gt_flips[k]) / T[k], has_flip)), pct(wr(lambda k: 1 / T[k], has_top)), '-'))
        for name, blame, rho in table:
            print(whdr % (name, '', pct(wr(lambda k: hit(blame.get(k), {gt_first[k]}), has_flip)),
                          pct(wr(lambda k: hit(blame.get(k), gt_flips[k]), has_flip)),
                          pct(wr(lambda k: hit(blame.get(k), {gt_top[k]}), has_top)),
                          ('%.2f [%.2f, %.2f]' % wr(lambda k: rho[k], lambda k: k in rho)) if rho else '-'))
    print()
    print('cost units: calls = continuation LLM calls (generation, ~200 output tokens each); '
          'fwd = scoring forward passes per variant (no generation).')
    ctx['table'] = table
    return ctx


if __name__ == '__main__':
    main(*sys.argv[1:7])
