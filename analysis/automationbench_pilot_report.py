"""AutomationBench pilot summary: pass rate, partial credit (share of assertions met), steps and failure kinds per model
and domain, from auto-bench --export-json files.

    python3 analysis/automationbench_pilot_report.py RESULTS.json [RESULTS.json ...]
"""
import collections
import json
import statistics
import sys


def domain(t):
    return t['name'].split('.')[0]


def kinds(t):
    """Why a run ended, roughly: context overflow, other API errors, empty replies, step cap."""
    out = []
    err = json.dumps(t.get('errors') or '')
    if 'maximum context length' in err or 'context length' in err:
        out.append('context')
    elif t.get('errors'):
        out.append('error')
    if t.get('empty_responses'):
        out.append('empty')
    return out


def main(paths):
    for p in paths:
        d = json.load(open(p))
        m, tasks = d['meta'], d['tasks']
        print('== %s  model %s  toolset %s  tasks %d  %.0f min  max steps %s' % (
            p, m['model'], m['toolset'], len(tasks), m['duration_seconds'] / 60, m['max_steps']))
        by = collections.defaultdict(list)
        for t in tasks:
            by[domain(t)].append(t)
        print('  %-11s %5s %7s %9s %13s %11s %s' % ('domain', 'tasks', 'passed', 'credit', 'credit>0 runs',
                                                  'steps med', 'ended by'))
        rows = sorted(by.items(), key=lambda kv: (kv[0] == 'simple', kv[0]))
        scored = [t for t in tasks if domain(t) != 'simple']
        for name, ts in rows + [('SCORED ALL', scored)]:
            if not ts:
                continue
            credit = [t['assertions_passed'] / t['assertions_total'] if t['assertions_total'] else 0.0 for t in ts]
            ended = collections.Counter(k for t in ts for k in kinds(t))
            capped = sum(1 for t in ts if t['name'] in set(d['summary'].get('aborted_tasks', [])))
            if capped:
                ended['step cap'] = capped
            print('  %-11s %5d %3d %3.0f%% %8.0f%% %13d %11s %s' % (
                name, len(ts), sum(t['passed'] for t in ts), 100 * sum(t['passed'] for t in ts) / len(ts),
                100 * statistics.mean(credit), sum(c > 0 for c in credit),
                statistics.median(t['steps'] for t in ts), dict(ended)))
        top = sorted(scored, key=lambda t: -(t['assertions_passed'] / max(1, t['assertions_total'])))[:8]
        print('  best scored runs:', ', '.join('%s %d/%d' % (t['name'], t['assertions_passed'], t['assertions_total'])
                                               for t in top))
        print('  summary fields:', {k: d['summary'][k] for k in ('pass_rate', 'tasks_with_errors',
                                                                 'tasks_with_empty_responses') if k in d['summary']})


if __name__ == '__main__':
    main(sys.argv[1:])
