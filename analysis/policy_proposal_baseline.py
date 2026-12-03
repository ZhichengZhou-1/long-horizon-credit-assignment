"""Agent Q-style baseline: replay restricted to alternatives the policy itself proposes (offline, stdlib only).

Agent Q (Putta et al., 2024) compares sibling actions at the same state, and the siblings are actions the policy
proposes. Here the candidates at a decision point are the logged action plus the distinct valid actions among the
first K policy samples (credit/policy_proposals.py: K samples at click steps; at search steps the first pass's
policy-written queries, which replay uses as well, so the two methods differ only at click steps). Every candidate's
Q comes from the first replay pass, or for proposals the first pass did not try, from policy_proposals.py's
branches made with the same seed and M. Agent Q's self-critique term is left out (that would be an LLM judge).
Blame and scoring are compare_credit.py's (replay rule: earliest claimed flip, else largest regret; GT_all,
stratum weighting, bootstrap 95% intervals). Cost per trajectory = continuation calls used + proposal calls at click
steps.

Diagnostic: at GT_all's earliest flip step, does the candidate set contain an action that flips under GT_all?
(GT_all itself tried every admissible action.)

Usage: python3 policy_proposal_baseline.py REEVAL_ALL_DIR FIRST_RUN_DIR HCAPO_ACTION_JSONL HCAPO_RESPONSE_JSONL
    SOURCE_EPISODES AGENTQ_DIR
"""
import collections
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_credit as cc  # noqa: E402
from independent_gt import weighted_rate  # noqa: E402

KS = (1, 2, 4, 8)


def main(reeval, first, hc_action, hc_resp, source, agentq):
    props = {(r['idx'], r['t']): r for r in cc.load(os.path.join(agentq, 'proposals.jsonl'))}
    extra_rows = cc.q_stats(cc.load(os.path.join(agentq, 'branches.jsonl')))
    keep = {}

    def cand_set(ctx, k, t, K):
        p1 = ctx['plan1'][(k[0], t)]
        pr = props[(k[0], t)]
        if pr['search_step']:  # the first pass's policy-written queries, in sampling order
            alts = [c for c in p1['cands'] if c != p1['orig']][:min(K, 4)]
        else:
            alts = []
            for s in pr['samples'][:K]:
                if s['valid'] and s['action'] != p1['orig'] and s['action'] not in alts:
                    alts.append(s['action'])
        return [p1['orig']] + alts

    def agent_q(ctx, K, m_max=4, adaptive=False):
        blame, score, costs = {}, {}, []
        for k in ctx['keys']:
            est, cost = {}, 0
            for t in ctx['gt'][k]:
                p1 = ctx['plan1'][(k[0], t)]
                cands = cand_set(ctx, k, t, K)
                rows = {c: ctx['agg1'][(k[0], t, c)] if c in p1['cands'] else extra_rows[(k[0], t, c)] for c in cands}
                if adaptive:  # as compare_credit.py's adaptive replay: 1 sample each, 3 more where an alternative won
                    use = {c: [r for r in v if r['m'] == 0] for c, v in rows.items()}
                    o = use.get(p1['orig'])
                    hits = [c for c in cands if c != p1['orig'] and use[c] and use[c][0]['won'] and o and not o[0]['won']]
                    for c in hits + ([p1['orig']] if hits else []):
                        use[c] = [r for r in rows[c] if r['m'] < 4]
                else:
                    use = {c: [r for r in v if r['m'] < m_max] for c, v in rows.items()}
                cost += sum(r['llm_calls'] for v in use.values() for r in v)
                if not props[(k[0], t)]['search_step']:
                    cost += min(K, len(props[(k[0], t)]['samples']))
                e = cc.point_est({c: [(r['reward'], r['won']) for r in v] for c, v in use.items()}, p1['orig'])
                if e:
                    est[t] = e
            costs.append(cost)
            score[k] = {t: e['regret'] for t, e in est.items()}
            flips = [t for t, e in sorted(est.items()) if e['flip']]
            blame[k] = flips[0] if flips else max(score[k], key=lambda t: (score[k][t], -t))
        return blame, score, statistics.mean(costs), 'calls'

    def rows(ctx):
        keep['ctx'] = ctx
        out = collections.OrderedDict()
        out['Agent Q-style K=8, M=4'] = agent_q(ctx, 8)
        out['Agent Q-style K=8, adaptive (1 + 3)'] = agent_q(ctx, 8, adaptive=True)
        out['Agent Q-style K=8, M=1'] = agent_q(ctx, 8, m_max=1)
        for K in (4, 2, 1):
            out['Agent Q-style K=%d, M=4' % K] = agent_q(ctx, K)
        return out

    ctx = cc.main(reeval, first, hc_action, hc_resp, source, extra=rows)
    keys, gt_first, strata, sizes = ctx['keys'], ctx['gt_first'], ctx['strata'], ctx['sizes']
    kind = {(p['idx'], p['k']): p['kind'] for p in ctx['plan16']}
    blame = {name: b for name, b, _ in ctx['table']}

    def fmt(x):
        return '%3.0f%% [%3.0f, %3.0f]' % tuple(100 * v for v in x)

    def wr(num, den):
        return weighted_rate(keys, strata, sizes, num, den) if strata else (
            sum(num(k) for k in keys if den(k)) / max(1, sum(1 for k in keys if den(k))),) * 3

    print()
    print('=' * 100)
    print('COVERAGE at GT_all\'s earliest flip step: does the candidate set contain an action that flips under GT_all?')
    print('=' * 100)
    flipset = {}
    for k, t in gt_first.items():
        p = next(p for p in ctx['plan16'] if (p['idx'], p['k']) == k and p['t'] == t)
        flipset[k] = {c for c in p['cands'] if c != p['orig'] and ctx['agg16'][(k[0], t, c)]
                      and statistics.mean(r['won'] for r in ctx['agg16'][(k[0], t, c)]) >= cc.FLIP_HI}
    groups = [('all', lambda k: k in gt_first)] + [(kd, (lambda kd: lambda k: k in gt_first and kind[k] == kd)(kd))
                                                   for kd in ('fail', 'mixed') if any(kind[k] == kd for k in gt_first)]
    print('%-44s %s' % ('candidate set', '   '.join('%-24s' % ('%s (n=%d)' % (g, sum(1 for k in keys if f(k))))
                                                      for g, f in groups)))
    sets = [('first replay pass (<= 12 candidates)', lambda k, t: ctx['plan1'][(k[0], t)]['cands'])]
    sets += [('Agent Q-style K=%d' % K, (lambda K: lambda k, t: cand_set(ctx, k, t, K))(K)) for K in KS]
    for name, fn in sets:
        cov = {k: int(bool(set(fn(k, t)) & flipset[k])) for k, t in gt_first.items()}
        print('%-44s %s' % (name, '   '.join('%-24s' % fmt(wr(lambda k: cov.get(k, 0), f)) for _, f in groups)))
    click = [r for r in props.values() if not r['search_step'] and r['samples']]
    same = [s['action'] == ctx['plan1'][(r['idx'], r['t'])]['orig'] for r in click for s in r['samples'] if
            (r['idx'], r['t']) in ctx['plan1']]
    print('click steps sampled: %d; samples equal to the logged action: %.0f%%; distinct alternatives per click step '
          '(K=8): %.2f' % (len(click), 100 * statistics.mean(same),
                           statistics.mean(len(cand_set(ctx, (r['idx'], r['k']), r['t'], 8)) - 1 for r in click
                                           if (r['idx'], r['k']) in ctx['gt'] and r['t'] in ctx['gt'][(r['idx'], r['k'])])))

    print()
    print('=' * 100)
    print('EARLIEST FLIP by task kind (weighted, 95% bootstrap) and paired differences')
    print('=' * 100)
    names = ['replay M=4, all candidates', 'replay adaptive (1 + 3 to confirm)', 'replay M=1',
             'Agent Q-style K=8, M=4', 'Agent Q-style K=8, adaptive (1 + 3)', 'Agent Q-style K=8, M=1',
             'Agent Q-style K=4, M=4', 'Agent Q-style K=1, M=4', 'first product click']
    cost = {name: c for name, (_, _, c, _) in ctx['methods'].items()}
    print('%-40s %10s  %s' % ('method', 'cost/traj', '   '.join('%-24s' % g for g, _ in groups)))
    for name in names:
        b = blame[name]
        print('%-40s %10.0f  %s' % (name, cost[name], '   '.join(
            '%-24s' % fmt(wr(lambda k: cc.hit(b.get(k), {gt_first[k]}), f)) for _, f in groups)))
    for a, r in (('Agent Q-style K=8, M=4', 'replay M=4, all candidates'),
                 ('Agent Q-style K=8, adaptive (1 + 3)', 'replay adaptive (1 + 3 to confirm)'),
                 ('Agent Q-style K=8, M=1', 'replay M=1')):
        d = lambda k: cc.hit(blame[a].get(k), {gt_first[k]}) - cc.hit(blame[r].get(k), {gt_first[k]})
        print('%-40s %s' % ('[%s] - [%s]' % (a.replace('Agent Q-style ', 'AQ '), r.replace(', all candidates', '')),
                            '   '.join('%-24s' % ('%+.0f pts [%+.0f, %+.0f]' % tuple(100 * v for v in wr(d, f)))
                                       for _, f in groups)))


if __name__ == '__main__':
    main(*sys.argv[1:7])
