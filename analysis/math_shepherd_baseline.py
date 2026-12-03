"""Math-Shepherd-style step labels as a blame rule (offline, stdlib only; no new rollouts).

Math-Shepherd (Wang et al., ACL 2024) labels each step of a solution by completing it N times from just after the
step: hard estimation (HE) = correct if any completion reaches the right answer, soft estimation (SE) = the share
that does. A step labelled wrong marks an error; the first such step is the first error. Here a step is the logged
action a_t, the completions are the policy's rollouts after it (a_t forced at s_t, then the policy; first pass M=4
+ reeval16 M=16, the same pools as the VinePPO-style values, up to 20) and the right answer is WebShop success.
The labels are used directly, i.e. as a perfectly trained process reward model on them (an upper bound for a learned
one). Rules: HE = first step with no successful completion; SE = first step whose success rate is below tau. The
last step of a failed run is always labelled wrong (its completions replay the failure), so a blame always exists.
Per-step score for the Spearman column: minus the label.

Scored like compare_credit.py against GT_all (stratum weighting, bootstrap 95% intervals); N < 20 is averaged over
random subsets of the rollouts; cost = continuation LLM calls. Also: split by always-fail vs mixed tasks, and paired
differences with replay at about the same budget (the replay configuration with the largest cost not above it).

Usage: python3 math_shepherd_baseline.py REEVAL_ALL_DIR FIRST_RUN_DIR REEVAL16_DIR HCAPO_ACTION_JSONL
    HCAPO_RESPONSE_JSONL SOURCE_EPISODES
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_credit as cc  # noqa: E402
import state_value_baseline as svb  # noqa: E402

NS = (1, 2, 4, 8, 16, 20)
RULES = (('HE', 'HE: first step with no successful completion', None),
         ('SE<0.5', 'SE: first step with success rate < 0.5', 0.5),
         ('SE<0.25', 'SE: first step with success rate < 0.25', 0.25))


def ms_draw(pools, gt, N, tau):
    """draw(k, rng) for svb.evaluate(): labels from N completions per step (first N, or a random N with rng)."""
    def draw(k, rng):
        labels, calls = [], 0
        for t in range(len(pools[k])):
            rs = svb.pick(pools[k][t], N, rng)
            labels.append(sum(r['won'] for r in rs) / len(rs) if rs else 0.0)
            calls += sum(r['llm_calls'] for r in rs)
        bad = [t for t, v in enumerate(labels) if (v == 0 if tau is None else v < tau)]
        first = bad[0] if bad else len(labels) - 1
        return {first: 1.0}, {t: -labels[t] for t in gt[k]}, calls
    return draw


def main(reeval_all, first, reeval16, hc_action, hc_resp, source):
    agg16 = svb.agg_rows(os.path.join(reeval16, 'branches.jsonl'))
    st = {}

    def rows(ctx):
        agg1 = svb.by_m(ctx['agg1'])
        pools = {k: [svb.logged_pool(k, t, ctx['src'], [agg1, agg16]) for t in range(ctx['T'][k])] for k in ctx['keys']}
        st.update(agg1=agg1, pools=pools)
        out = collections.OrderedDict()
        for N in (4, 20):
            for short, _, tau in RULES:
                d = ms_draw(pools, ctx['gt'], N, tau)
                blame, score, calls = {}, {}, []
                for k in ctx['keys']:
                    b, s, c = d(k, None)
                    blame[k], score[k] = next(iter(b)), s
                    calls.append(c)
                out['Math-Shepherd-style %s, N=%d' % (short, N)] = (blame, score, svb.mean(calls), 'calls')
        return out

    print('=' * 100)
    print('1. MAIN TABLE: compare_credit.py with Math-Shepherd-style rows (first N completions per step)')
    print('=' * 100)
    ctx = cc.main(reeval_all, first, hc_action, hc_resp, source, extra=rows)
    keys, gt, T = ctx['keys'], ctx['gt'], ctx['T']
    kind = {(p['idx'], p['k']): p['kind'] for p in ctx['plan16']}
    subs = [('all', lambda k: True)] + [(kd, (lambda kd: lambda k: kind[k] == kd)(kd))
                                        for kd in ('fail', 'mixed') if any(kind[k] == kd for k in ctx['gt_first'])]

    print()
    print('=' * 100)
    print('2. BUDGET CURVE (expected over %d random subsets of the N completions; same GT and weighting)' % svb.R)
    print('=' * 100)
    evs = collections.OrderedDict()
    for short, name, tau in RULES:
        for N in NS:
            evs[(short, N)] = svb.evaluate(ctx, ms_draw(st['pools'], gt, N, tau), 1 if N >= 20 else svb.R)
    reps = collections.OrderedDict()
    for label, M, c, adaptive in svb.REPLAY_GRID:
        draw = (lambda M, c, a: lambda k, rng: svb.replay_draw(k, sorted(gt[k]), ctx['plan1'], st['agg1'], rng, M, c, a))(
            M, c, adaptive)
        reps[label] = svb.evaluate(ctx, draw, 1 if (c is None and M == 4) else svb.R)
    hdr = '%-58s %6s | %-22s %-22s %-22s %s'
    print(hdr % ('method', 'calls', 'first flip', 'any flip', 'top regret', 'spearman (undefined = 0)'))
    for (short, N), ev in list(evs.items()) + [((k, None), v) for k, v in reps.items()]:
        s = svb.scores(ctx, ev)
        name = ('Math-Shepherd-style %s, N=%d' % (short, N)) if N else short
        print(hdr % (name, '%.0f' % s['cost'], svb.fmt_count(s['f1'], s['n_flip']) + ' ' + svb.pct(s['w_f1']),
                     svb.fmt_count(s['fa'], s['n_flip']) + ' ' + svb.pct(s['w_fa']),
                     svb.fmt_count(s['tp'], s['n_top']) + ' ' + svb.pct(s['w_tp']),
                     '%.2f' % s['w_rho0'][0] if s['w_rho0'] else '-'))

    print()
    print('=' * 100)
    print('3. ALWAYS-FAIL vs MIXED TASKS (earliest flip, weighted) and PAIRED DIFFERENCES with replay at <= the same cost')
    print('=' * 100)
    print('%-58s %6s | %s' % ('method', 'calls', '   '.join('%-24s' % ('%s' % g) for g, _ in subs)))
    shown = [('Math-Shepherd-style %s, N=%d' % (sh, N), evs[(sh, N)]) for sh, _, _ in RULES for N in (4, 20)]
    shown += [(k, reps[k]) for k in ('replay M=1, all candidates', 'replay adaptive (1 + 3 to confirm)',
                                     'replay M=4, all candidates')]
    for name, ev in shown:
        print('%-58s %6.0f | %s' % (name, ev['cost'], '   '.join(
            '%-24s' % ('%s (n=%d)' % (svb.pct(svb.first_flip_in(ctx, ev, f)[2]), svb.first_flip_in(ctx, ev, f)[1]))
            for _, f in subs)))
    print()
    for sh, _, _ in RULES:
        for N in (4, 20):
            ev = evs[(sh, N)]
            ok = [(k, v) for k, v in reps.items() if v['cost'] <= ev['cost']]
            if not ok:
                continue
            rl, rev = max(ok, key=lambda kv: kv[1]['cost'])
            parts = []
            for g, f in subs:
                d1, _ = svb.paired(ctx, rev, ev, f)
                parts.append('%s %s' % (g, svb.dif(d1)))
            print('[%s (%.0f calls)] - [MS %s, N=%d (%.0f calls)]: earliest flip %s' % (
                rl, rev['cost'], sh, N, ev['cost'], ';  '.join(parts)))


if __name__ == '__main__':
    main(*sys.argv[1:7])
