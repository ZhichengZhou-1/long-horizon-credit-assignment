"""GiGPO's own step-level credit as a blame rule (offline, stdlib only; no new rollouts).

GiGPO (Feng et al., 2025; verl-agent `gigpo/core_gigpo.py`) gives step t the advantage A_t = A^E + w * A^S_t. The
episode part A^E is the same for every step of a trajectory, so only A^S ranks steps within one trajectory:
A^S_t = R_t - mean of R over the step group of s_t, i.e. all steps, in the trajectories of the same task, whose anchor
observation (the page text the agent sees at that step) equals s_t's; R_t = gamma^(T-1-t) * r is the discounted
return (r = 10 on success and 0 otherwise, as in verl-agent WebShop; mode 'mean_norm', w = 1). On a failed trajectory
R_t = 0, so A^S_t = -mean(group): a step is blamed only when other trajectories that reached the same page went on
to succeed, and on a task the policy never solves every A^S_t is 0.

Group here: the policy's 4 logged episodes of the task (verl-agent trains WebShop with groups of 8). Anchor: the
observation hash logged with each step (identical page text -> identical hash; the first step shares the task's
start page). Blame = most negative A^S_t, ties split evenly (all zero -> uniform = chance); per-step score -A^S_t.
gamma = 0.95 (GiGPO's WebShop setting) and 1.0. Cost: the LLM calls of the task's other episodes, which GRPO / GiGPO
make anyway. Scored like compare_credit.py against the given ground truth (stratum weighting, bootstrap 95%).

Usage: python3 gigpo_credit_baseline.py REEVAL_DIR FIRST_RUN_DIR HCAPO_ACTION_JSONL HCAPO_RESPONSE_JSONL SOURCE_EPISODES
"""
import collections
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_credit as cc  # noqa: E402
from independent_gt import weighted_rate  # noqa: E402

REWARD = 10.0
GAMMAS = (0.95, 1.0)


def anchors(e):
    """Anchor observation of each step: the task's start page, then the page each step left the agent on."""
    return ['start'] + [s['obs'] for s in e['steps'][:-1]]


def returns(e, gamma):
    T = len(e['steps'])
    r = REWARD if e['won'] else 0.0
    return [r * gamma ** (T - 1 - t) for t in range(T)]


def step_advantages(group, me, gamma):
    pool = collections.defaultdict(list)
    for e in group:
        for a, R in zip(anchors(e), returns(e, gamma)):
            pool[a].append(R)
    return {t: R - statistics.mean(pool[a]) for t, (a, R) in enumerate(zip(anchors(me), returns(me, gamma)))}


def split_max(score):
    m = max(score.values())
    ties = [t for t, s in score.items() if s == m]
    return {t: 1.0 / len(ties) for t in ties}


def main(reeval, first, hc_action, hc_resp, source):
    by_task = collections.defaultdict(list)
    for e in cc.load(source):
        by_task[e['idx']].append(e)
    adv = {}

    def rows(ctx):
        out = collections.OrderedDict()
        for gamma in GAMMAS:
            blame, score, costs = {}, {}, []
            for k in ctx['keys']:
                group = by_task[k[0]]
                me = next(e for e in group if e['k'] == k[1])
                A = step_advantages(group, me, gamma)
                adv[(gamma, k)] = A
                score[k] = {t: -A[t] for t in ctx['gt'][k] if t in A}
                blame[k] = split_max(score[k])
                costs.append(sum(len(e['steps']) for e in group if e['k'] != k[1]))
            out['GiGPO step credit, gamma=%s' % gamma] = (blame, score, statistics.mean(costs), 'calls')
        return out

    ctx = cc.main(reeval, first, hc_action, hc_resp, source, extra=rows)
    keys, gt_first, strata, sizes = ctx['keys'], ctx['gt_first'], ctx['strata'], ctx['sizes']
    kind = {(p['idx'], p['k']): p['kind'] for p in ctx['plan16']}
    blame = {name: b for name, b, _ in ctx['table']}
    cost = {name: c for name, (_, _, c, _) in ctx['methods'].items()}
    groups = [('all', lambda k: True)] + [(kd, (lambda kd: lambda k: kind[k] == kd)(kd))
                                          for kd in ('fail', 'mixed') if any(kind[k] == kd for k in keys)]

    def wr(num, den):
        if strata:
            return weighted_rate(keys, strata, sizes, num, den)
        ks = [k for k in keys if den(k)]
        r = sum(num(k) for k in ks) / len(ks) if ks else 0.0
        return r, r, r

    fmt = lambda x: '%3.0f%% [%3.0f, %3.0f]' % tuple(100 * v for v in x)
    print()
    print('=' * 100)
    print('GiGPO step credit by task kind')
    print('=' * 100)
    print('%-44s %s' % ('', '   '.join('%-24s' % ('%s (runs %d, with flip %d)' % (
        g, sum(1 for k in keys if f(k)), sum(1 for k in gt_first if f(k)))) for g, f in groups)))
    for gamma in GAMMAS:
        flat = lambda k: all(abs(v) < 1e-12 for v in adv[(gamma, k)].values())
        print('%-44s %s' % ('runs with no signal (every A^S = 0), gamma=%s' % gamma, '   '.join(
            '%-24s' % fmt(wr(lambda k: int(flat(k)), f)) for _, f in groups)))
    print()
    print('earliest flip (weighted, 95% bootstrap):')
    names = ['GiGPO step credit, gamma=0.95', 'GiGPO step credit, gamma=1.0', 'replay M=4, all candidates',
             'replay adaptive (1 + 3 to confirm)', 'replay M=1', 'first product click', 'last step']
    for name in names:
        b = blame[name]
        print('%-44s %s   cost/traj %.0f' % (name, '   '.join(
            '%-24s' % fmt(wr(lambda k: cc.hit(b.get(k), {gt_first[k]}), lambda k, f=f: k in gt_first and f(k)))
            for _, f in groups), cost[name]))
    T = ctx['T']
    print('%-44s %s' % ('uniform (chance level)', '   '.join(
        '%-24s' % fmt(wr(lambda k: 1 / T[k], lambda k, f=f: k in gt_first and f(k))) for _, f in groups)))
    for a, r in (('GiGPO step credit, gamma=0.95', 'replay adaptive (1 + 3 to confirm)'),
                 ('GiGPO step credit, gamma=0.95', 'replay M=4, all candidates')):
        d = lambda k: cc.hit(blame[r].get(k), {gt_first[k]}) - cc.hit(blame[a].get(k), {gt_first[k]})
        print('[%s] - [%s]: %s' % (r, a, '   '.join('%s %+.0f pts [%+.0f, %+.0f]' % ((g,) + tuple(
            100 * v for v in wr(d, lambda k, f=f: k in gt_first and f(k)))) for g, f in groups)))


if __name__ == '__main__':
    main(*sys.argv[1:6])
