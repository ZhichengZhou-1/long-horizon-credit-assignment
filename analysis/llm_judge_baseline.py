"""LLM-judge failure attribution as a blame rule (offline scoring of credit/llm_judge.py's answers).

Rows added to compare_credit.py's table (same ground truth, stratum weighting, bootstrap 95% intervals):
  judge, expected over samples   blame = the judges' decisive steps, each sample weighted equally (expected hit)
  judge, majority vote           the most frequent decisive step (ties split evenly)
  judge, highest mean score      the step with the highest mean 0-10 score over samples with valid scores
A run whose answers could not be parsed gets a uniform blame (counted in the diagnostics). Per-step score for the
Spearman column: the mean 0-10 score. Cost: judge tokens per run (prompt + completion, all samples).
Then: earliest-flip rates by task kind and paired differences with replay.

Usage: python3 llm_judge_baseline.py REEVAL_DIR FIRST_RUN_DIR HCAPO_ACTION_JSONL HCAPO_RESPONSE_JSONL SOURCE_EPISODES
    JUDGE_JSONL [LABEL]
"""
import collections
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_credit as cc  # noqa: E402
from independent_gt import weighted_rate  # noqa: E402


def main(reeval, first, hc_action, hc_resp, source, judge, label='LLM judge'):
    rows = {(r['idx'], r['k']): r for r in cc.load(judge)}
    diag = collections.Counter()

    def extra(ctx):
        exp, maj, best, score, toks = {}, {}, {}, {}, []
        for k in ctx['keys']:
            T = ctx['T'][k]
            r = rows.get(k)
            steps = [s['decisive_step'] for s in r['samples'] if s['decisive_step'] is not None] if r else []
            sc = [s['scores'] for s in r['samples'] if s['scores']] if r else []
            uniform = {t: 1.0 / T for t in range(T)}
            diag['runs'] += 1
            diag['runs judged'] += bool(r)
            diag['answers'] += len(r['samples']) if r else 0
            diag['parsed steps'] += len(steps)
            diag['parsed score lists'] += len(sc)
            if steps:
                c = collections.Counter(steps)
                exp[k] = {t: n / len(steps) for t, n in c.items()}
                top = max(c.values())
                ties = [t for t, n in c.items() if n == top]
                maj[k] = {t: 1.0 / len(ties) for t in ties}
            else:
                exp[k] = maj[k] = uniform
                diag['runs without a parsed step'] += 1
            if sc:
                mean = [statistics.mean(x[t] for x in sc) for t in range(T)]
                score[k] = {t: mean[t] for t in ctx['gt'][k]}
                m = max(mean)
                ties = [t for t in range(T) if mean[t] == m]
                best[k] = {t: 1.0 / len(ties) for t in ties}
            else:
                best[k] = exp[k]
            if r:
                toks.append(r['usage']['prompt_tokens'] + r['usage']['completion_tokens'])
        cost = statistics.mean(toks) if toks else 0
        out = collections.OrderedDict()
        out['%s, expected over samples' % label] = (exp, score, cost, 'tok')
        out['%s, majority vote' % label] = (maj, score, cost, 'tok')
        out['%s, highest mean score' % label] = (best, score, cost, 'tok')
        return out

    ctx = cc.main(reeval, first, hc_action, hc_resp, source, extra=extra)
    keys, gt_first, strata, sizes, T = ctx['keys'], ctx['gt_first'], ctx['strata'], ctx['sizes'], ctx['T']
    kind = {(p['idx'], p['k']): p['kind'] for p in ctx['plan16']}
    blame = {name: b for name, b, _ in ctx['table']}
    groups = [('all', lambda k: True)] + [(kd, (lambda kd: lambda k: kind[k] == kd)(kd))
                                          for kd in ('fail', 'mixed') if any(kind[k] == kd for k in keys)]

    def wr(num, den):
        if strata:
            return weighted_rate(keys, strata, sizes, num, den)
        ks = [k for k in keys if den(k)]
        x = sum(num(k) for k in ks) / len(ks) if ks else 0.0
        return x, x, x

    fmt = lambda x: '%3.0f%% [%3.0f, %3.0f]' % tuple(100 * v for v in x)
    print()
    print('judge answers: %s' % dict(diag))
    print()
    print('=' * 100)
    print('EARLIEST FLIP by task kind (weighted, 95% bootstrap)')
    print('=' * 100)
    print('%-46s %s' % ('', '   '.join('%-24s' % ('%s (with flip %d)' % (g, sum(1 for k in gt_first if f(k))))
                                      for g, f in groups)))
    names = ['%s, expected over samples' % label, '%s, majority vote' % label, '%s, highest mean score' % label,
             'replay M=4, all candidates', 'replay adaptive (1 + 3 to confirm)', 'replay M=1',
             'first product click', 'last step']
    for name in names:
        b = blame[name]
        print('%-46s %s' % (name, '   '.join('%-24s' % fmt(wr(lambda k: cc.hit(b.get(k), {gt_first[k]}),
                                                                lambda k, f=f: k in gt_first and f(k))) for _, f in groups)))
    print('%-46s %s' % ('uniform (chance level)', '   '.join(
        '%-24s' % fmt(wr(lambda k: 1 / T[k], lambda k, f=f: k in gt_first and f(k))) for _, f in groups)))
    j = '%s, expected over samples' % label
    for r in ('replay adaptive (1 + 3 to confirm)', 'replay M=4, all candidates'):
        d = lambda k: cc.hit(blame[r].get(k), {gt_first[k]}) - cc.hit(blame[j].get(k), {gt_first[k]})
        print('[%s] - [judge]: %s' % (r, '   '.join('%s %+.0f pts [%+.0f, %+.0f]' % ((g,) + tuple(
            100 * v for v in wr(d, lambda k, f=f: k in gt_first and f(k)))) for g, f in groups)))


if __name__ == '__main__':
    main(*sys.argv[1:8])
