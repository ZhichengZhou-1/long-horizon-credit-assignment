"""Does the ground truth hold up when it no longer depends on the first replay pass? (reviewer point 1)

Reads the reeval_all.py run (every candidate at every step of a stratified subsample, fresh seed, M=16;
"GT_all") and compares it with reeval16 (M=16 but only the original / best-Q / best-success candidates
picked by the first pass; "GT_3") and with the first pass itself (M=4, all candidates it tried).
  1. Phase 1 under GT_all: flip steps, earliest position, last step, action type; run-level rates are
     weighted by stratum (runs with / without a flip under GT_3) with bootstrap 95% intervals
  2. what the first pass missed: flips under GT_all that GT_3 does not have, and why (the alternative
     was never tried / tried but looked bad at M=4 / tried but not picked for the re-estimate)
  3. step-level agreement of GT_3 and GT_all, and how much regret the 3-candidate restriction hides
  4. success controls: regret should be ~0
Flip rule as in compare_credit.py: q_success(orig) <= 0.25 and some alternative >= 0.75.

Usage: python3 independent_gt.py REEVAL_ALL_DIR FIRST_RUN_DIR REEVAL16_DIR SOURCE_EPISODES
"""
import collections
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from premise_check import kind_of, third  # noqa: E402

FLIP_LO, FLIP_HI = 0.25, 0.75


def load(path):
    return [json.loads(l) for l in open(path)]


def stats(run):
    """run dir -> {(idx, t): {cand: (q_score, q_success, n)}}."""
    agg = collections.defaultdict(list)
    for r in load(os.path.join(run, 'branches.jsonl')):
        agg[(r['idx'], r['t'], r['cand'])].append(r)
    out = collections.defaultdict(dict)
    for (idx, t, c), rs in agg.items():
        out[(idx, t)][c] = (sum(r['reward'] for r in rs) / len(rs), sum(r['won'] for r in rs) / len(rs), len(rs))
    return out


def judge(st, orig, cands=None):
    """{cand: (q, s, n)} at one step -> (regret, flip alternative or None)."""
    st = {c: v for c, v in st.items() if cands is None or c in cands}
    if orig not in st:
        return None
    alts = {c: v for c, v in st.items() if c != orig}
    best_s = max(alts, key=lambda c: (alts[c][1], alts[c][0]), default=None)
    flip = best_s if best_s and st[orig][1] <= FLIP_LO and alts[best_s][1] >= FLIP_HI else None
    return max(v[0] for v in st.values()) - st[orig][0], flip


def weighted_rate(runs, strata, sizes, num, den=lambda k: 1, n_boot=2000, seed=0):
    """Population rate sum(num) / sum(den) from a sample stratified by `strata` (stratum s holds sizes[s] runs)."""
    by = collections.defaultdict(list)
    for k in runs:
        by[strata[k]].append(k)

    def rate(sample):
        d = sum(sizes[s] * statistics.mean(den(k) for k in ks) for s, ks in sample.items())
        return sum(sizes[s] * statistics.mean(num(k) if den(k) else 0 for k in ks) for s, ks in sample.items()) / d if d else 0
    rng = random.Random(seed)
    boots = sorted(rate({s: [rng.choice(ks) for _ in ks] for s, ks in by.items()}) for _ in range(n_boot))
    return rate(by), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def main(gt_dir, first_dir, reeval16_dir, source):
    src = {(e['idx'], e['k']): e for e in load(source)}
    plan = json.load(open(os.path.join(gt_dir, 'plan.json')))
    meta = json.load(open(os.path.join(gt_dir, 'sample.json')))
    plan3 = {(p['idx'], p['t']): p for p in json.load(open(os.path.join(reeval16_dir, 'plan.json')))}
    plan1 = {(p['idx'], p['t']): p for p in json.load(open(os.path.join(first_dir, 'plan.json')))}
    st_all, st3, st1 = stats(gt_dir), stats(reeval16_dir), stats(first_dir)
    summary = json.load(open(os.path.join(gt_dir, 'summary.json')))

    steps = collections.defaultdict(list)  # (idx, k) -> per-step judgements
    for p in sorted(plan, key=lambda p: (p['idx'], p['k'], p['t'])):
        key, pt = (p['idx'], p['k']), (p['idx'], p['t'])
        a = judge(st_all[pt], p['orig'])
        if a is None:
            continue
        g3 = judge(st3[pt], p['orig']) if pt in plan3 else None
        a3 = judge(st_all[pt], p['orig'], set(plan3[pt]['cands'])) if pt in plan3 else None
        f1 = judge(st1[pt], p['orig'])
        steps[key].append({'t': p['t'], 'type': kind_of(p['orig']), 'stratum': p['stratum'], 'regret': a[0],
                           'flip': a[1], 'flip3': g3 and g3[1], 'regret3': g3 and g3[0],
                           'regret_all_on3': a3 and a3[0], 'new': set(p['new_cands']),
                           'first': st1[pt], 'first_flip': f1 and f1[1], 'picked3': set(plan3[pt]['cands']) if pt in plan3 else set()})
    failed = {k: v for k, v in steps.items() if v[0]['stratum'] != 'success'}
    strata = {k: v[0]['stratum'] for k, v in failed.items()}
    sizes = meta['strata_sizes']
    T = {k: len(src[k]['steps']) for k in failed}
    w = print

    w('Independent ground truth (GT_all): every candidate, fresh seed %s, M=%s, %s'
      % (summary['seed'], summary['m'], summary['model']))
    w('sample (seed %d): %s of strata %s (flip / no flip under GT_3), + %d success controls'
      % (meta['sample_seed'], {s: len(v) for s, v in meta['picked'].items() if s != 'success'}, sizes,
         len(meta['picked']['success'])))
    w('coverage: %d decision points, %d (t, a) pairs (%d never tried by the first pass), %d branches, '
      'state_ok %d/%d, %d LLM calls'
      % (summary['decision_points'], summary['pairs'], summary['new_pairs'], summary['branches'],
         summary['state_ok_branches'], summary['branches'], summary['llm_calls']))

    w('')
    w('1. PHASE 1 UNDER GT_all (%d failed runs; rates weighted to all %d failed runs, 95%% bootstrap CI)'
      % (len(failed), sum(sizes.values())))
    has = lambda k: any(s['flip'] for s in failed[k])
    r, lo, hi = weighted_rate(failed, strata, sizes, has)
    w('- has a flip step: %.0f%% [%.0f, %.0f]   (GT_3 on all runs: %d/%d = %.0f%%); by stratum: %s'
      % (100 * r, 100 * lo, 100 * hi, sizes['flip'], sum(sizes.values()), 100 * sizes['flip'] / sum(sizes.values()),
         {s: '%d/%d' % (sum(has(k) for k in failed if strata[k] == s), sum(strata[k] == s for k in failed)) for s in sizes}))
    first = {k: next(s for s in failed[k] if s['flip']) for k in failed if has(k)}
    w('- earliest flip is the last step: %d/%d' % (sum(s['t'] == T[k] - 1 for k, s in first.items()), len(first)))
    r, lo, hi = weighted_rate(failed, strata, sizes, lambda k: third(first[k]['t'], T[k]) == 'early', den=has)
    w('- earliest flip in the first third: %.0f%% [%.0f, %.0f] of runs with a flip; positions %s'
      % (100 * r, 100 * lo, 100 * hi, dict(collections.Counter(third(s['t'], T[k]) for k, s in first.items()))))
    w('- action type at earliest flip: %s' % dict(collections.Counter(s['type'] for s in first.values()).most_common()))

    w('')
    w('2. WHAT THE FIRST PASS MISSED')
    why = collections.Counter()
    missed_runs = []
    for k, v in failed.items():
        for s in v:
            if not s['flip'] or s['flip3']:
                continue
            a = s['flip']
            why['never tried (left out by the candidate cap / a new query)' if a in s['new']
                else 'tried at M=4, looked like no flip' if s['first_flip'] is None
                else 'flip at M=4, other candidates picked for GT_3' if a not in s['picked3']
                else 'picked for GT_3, but GT_3 judged no flip'] += 1
        if has(k) and not any(s['flip3'] for s in v):
            missed_runs.append(k)
    w('- flip steps under GT_all: %d; also a flip under GT_3: %d; missing from GT_3: %d %s'
      % (sum(bool(s['flip']) for v in failed.values() for s in v),
         sum(bool(s['flip'] and s['flip3']) for v in failed.values() for s in v), sum(why.values()), dict(why)))
    w('- runs with no flip under GT_3 that have one under GT_all: %d/%d  %s'
      % (len(missed_runs), sum(strata[k] == 'noflip' for k in failed), [k[0] for k in missed_runs]))
    same = sum(1 for k, s in first.items() if next((x['t'] for x in failed[k] if x['flip3']), None) == s['t'])
    w('- same earliest flip step under GT_3 and GT_all: %d/%d runs with a GT_all flip' % (same, len(first)))
    lost = [k for k in failed if strata[k] == 'flip' and not has(k)]
    w('- runs with a GT_3 flip that have none under GT_all: %d/%d  %s'
      % (len(lost), sum(strata[k] == 'flip' for k in failed), [k[0] for k in lost]))

    w('')
    w('3. STEP-LEVEL AGREEMENT (steps of the sampled failed runs that GT_3 covers)')
    both = [s for v in failed.values() for s in v if s['regret3'] is not None]
    cm = collections.Counter((bool(s['flip3']), bool(s['flip'])) for s in both)
    w('- flip label GT_3 x GT_all on %d steps: both %d, GT_3 only %d, GT_all only %d, neither %d'
      % (len(both), cm[(True, True)], cm[(True, False)], cm[(False, True)], cm[(False, False)]))
    hidden = [s['regret'] - s['regret_all_on3'] for s in both if s['regret_all_on3'] is not None]
    w('- regret hidden by the 3-candidate restriction (GT_all over all candidates - over GT_3\'s 3): '
      'mean %.3f, > 0.25 at %d/%d steps' % (statistics.mean(hidden), sum(h > 0.25 for h in hidden), len(hidden)))
    diff = [s['regret'] - s['regret3'] for s in both]
    w('- GT_all - GT_3 regret: mean %.3f, |diff| > 0.25 at %d/%d steps' % (statistics.mean(diff), sum(abs(d) > 0.25 for d in diff), len(diff)))

    ctrl = [s for v in steps.values() for s in v if s['stratum'] == 'success']
    if ctrl:
        w('')
        w('4. SUCCESS CONTROLS: %d steps, mean regret %.3f, max %.3f, steps with regret > 0.25: %d (expect ~0)'
          % (len(ctrl), statistics.mean(s['regret'] for s in ctrl), max(s['regret'] for s in ctrl),
             sum(s['regret'] > 0.25 for s in ctrl)))


if __name__ == '__main__':
    main(*sys.argv[1:5])
