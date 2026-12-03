"""Merge runs on disjoint goal ranges that share one layout (e.g. goals 0-99 and the two halves of
goals 100-599) into one directory, so the analysis scripts can read them as a single run.

Concatenates plan.json / q_table.json (lists) and *.jsonl / goal ceiling files under each of the
given sub-paths. Every input root must have the same sub-paths.

Usage: python3 merge_runs.py OUT ROOT1 ROOT2 [...] [--subdirs a,b,c] [--ceiling FILE]
  --subdirs  sub-paths to merge (default: the GiGPO-7B layout below)
  --ceiling  goal ceiling file to copy, instead of concatenating ROOT*/goal_ceiling.txt
Branch rows that occur twice (same idx, k, t, cand, m; e.g. two workers resumed the same task) are
reported, not removed.
"""
import argparse
import collections
import json
import os
import shutil
import sys

SUBDIRS = ['gigpo_eval/gigpo7b_t1.0', 'branch_full', 'reeval16', 'hcapo_action', 'hcapo_response']
LISTS = ('plan.json', 'q_table.json')
LINES = ('episodes.jsonl', 'branches.jsonl', 'hcapo_scores.jsonl')
SUMMED = ('decision_points', 'pairs', 'branches', 'state_ok_branches', 'llm_calls', 'tokens', 'wall_s')


def report_duplicates(path):
    keys = collections.Counter()
    for l in open(path):
        r = json.loads(l)
        keys[(r['idx'], r['k'], r['t'], r['cand'], r['m'])] += 1
    dup = {k: n for k, n in keys.items() if n > 1}
    if dup:
        print(f'WARNING {path}: {len(dup)} branch keys occur more than once, e.g. {list(dup)[:3]}')


def main(out, roots, subdirs=SUBDIRS, ceiling=None):
    for sub in subdirs:
        os.makedirs(os.path.join(out, sub), exist_ok=True)
        for name in LISTS + LINES:
            paths = [os.path.join(r, sub, name) for r in roots]
            have = [p for p in paths if os.path.exists(p)]
            if not have:
                continue
            if len(have) != len(paths):
                sys.exit(f'{sub}/{name} missing in: {[p for p in paths if p not in have]}')
            dst = os.path.join(out, sub, name)
            if name in LISTS:
                json.dump([x for p in have for x in json.load(open(p))], open(dst, 'w'), indent=1)
            else:
                with open(dst, 'w') as f:
                    for p in have:
                        f.writelines(open(p))
                if name == 'branches.jsonl':
                    report_duplicates(dst)
            print(f'{dst}: from {len(have)} runs')
        # branching runs: settings from the first run, counts summed (the reports read model / T / M)
        sums = [os.path.join(r, sub, 'summary.json') for r in roots]
        if sub in ('branch_full', 'reeval16') and all(os.path.exists(p) for p in sums):
            parts = [json.load(open(p)) for p in sums]
            merged = {k: v for k, v in parts[0].items() if k != 'source_run'}
            for k, v in merged.items():
                if isinstance(v, list):
                    merged[k] = [x for s in parts for x in s.get(k, [])]
                elif k in SUMMED:
                    merged[k] = sum(s.get(k, 0) for s in parts)
            merged['merged_from'] = len(parts)
            json.dump(merged, open(os.path.join(out, sub, 'summary.json'), 'w'), indent=2)
    if ceiling:
        shutil.copy(ceiling, os.path.join(out, 'goal_ceiling.txt'))
        return
    with open(os.path.join(out, 'goal_ceiling.txt'), 'w') as f:
        for r in roots:
            f.writelines(l for l in open(os.path.join(r, 'goal_ceiling.txt')) if l.startswith('idx'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('roots', nargs='+')
    p.add_argument('--subdirs', help='comma-separated sub-paths (default: GiGPO-7B layout)')
    p.add_argument('--ceiling', help='copy this goal ceiling file instead of concatenating ROOT*/goal_ceiling.txt')
    a = p.parse_args()
    main(a.out, a.roots, a.subdirs.split(',') if a.subdirs else SUBDIRS, a.ceiling)
