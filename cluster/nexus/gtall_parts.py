"""Run the GT_all re-estimate (credit/reeval_all.py) on several GPU workers.

  split OUT N QUEUE   OUT/plan.json + sample.json (reeval_all.py --make-plan) -> OUT/parts/pNN/ with
                      decision points spread over N parts (balanced by (t, a) pairs), plus one task QUEUE/tasks/pNN.sh
                      per part. reeval_all.py with --out OUT/parts/pNN takes the pre-made plan (its resume
                      path), so each part runs only its own runs; the task passes $GTALL_ARGS (the same
                      run / reeval / source / ceiling / M / seed arguments as the planning call).
  merge OUT           parts -> OUT/branches.jsonl, q_table.json, summary.json, as if one reeval_all.py run
                      had produced them; fails if a planned branch is missing.
Standard library only (python3 >= 3.6).
"""
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'credit'))
from qtable import q_table  # noqa: E402

TASK = r'''#!/bin/bash
# GT_all part {name}: every candidate at {n_points} decision points of {n_runs} runs ({n_pairs} (t, a) pairs), fresh seed.
# Needs MODEL VLLM_URL WS_PY REPO BATCH GTALL_ARGS (queue config.sh).
set -eo pipefail
P={part}
[ -s "$P/summary.json" ] && exit 0
echo "===== $(date '+%F %T') [job $SLURM_JOB_ID on $(hostname)] {name}"
"$WS_PY" "$REPO/credit/reeval_all.py" --model "$MODEL" --base-url "$VLLM_URL" $GTALL_ARGS --batch "$BATCH" \
    --out "$P" | sed '/"picked"/d' | tail -20
'''


def split(out, n, queue):
    plan = json.load(open(os.path.join(out, 'plan.json')))
    meta = json.load(open(os.path.join(out, 'sample.json')))
    # Balanced by decision point, not by run: every branch restores its own state, so the points of one run
    # are independent, and the largest run no longer sets the finishing time.
    load, part_of = [0] * n, {}
    for pi in sorted(range(len(plan)), key=lambda pi: (-len(plan[pi]['cands']), pi)):
        i = min(range(n), key=lambda j: (load[j], j))
        part_of[pi] = i
        load[i] += len(plan[pi]['cands'])
    size = collections.Counter((p['idx'], p['k']) for p in plan)
    os.makedirs(os.path.join(queue, 'tasks'), exist_ok=True)
    for i in range(n):
        pts = [p for pi, p in enumerate(plan) if part_of[pi] == i]  # original order
        if not pts:
            continue
        name = 'p%02d' % i
        d = os.path.join(out, 'parts', name)
        os.makedirs(d, exist_ok=True)
        if not os.path.exists(os.path.join(d, 'plan.json')):
            json.dump(pts, open(os.path.join(d, 'plan.json'), 'w'), indent=1)
            json.dump(dict(meta, proposal_calls=0, part_of=out), open(os.path.join(d, 'sample.json'), 'w'), indent=1)
        n_runs = len({(p['idx'], p['k']) for p in pts})
        with open(os.path.join(queue, 'tasks', name + '.sh'), 'w') as f:
            f.write(TASK.format(name=name, part=d, n_points=len(pts), n_runs=n_runs, n_pairs=load[i]))
    print('%d runs, %d decision points, %d pairs -> %d parts, pairs per part %d..%d' % (
        len(size), len(plan), sum(load), sum(1 for l in load if l), min(l for l in load if l), max(load)))


def merge(out):
    plan = json.load(open(os.path.join(out, 'plan.json')))
    meta = json.load(open(os.path.join(out, 'sample.json')))
    parts = sorted(glob.glob(os.path.join(out, 'parts', 'p*')))
    sums = [json.load(open(os.path.join(d, 'summary.json'))) for d in parts]
    m = sums[0]['m']
    assert all(s['m'] == m and s['seed'] == sums[0]['seed'] for s in sums), 'parts ran with different M / seed'
    rows, seen, dup = [], set(), 0
    for d in parts:
        for l in open(os.path.join(d, 'branches.jsonl')):
            r = json.loads(l)
            key = (r['idx'], r['k'], r['t'], r['cand'], r['m'])
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            rows.append(r)
    want = {(p['idx'], p['k'], p['t'], c, j) for p in plan for c in p['cands'] for j in range(m)}
    missing = want - seen
    assert not missing, '%d planned branches missing, e.g. %s' % (len(missing), sorted(missing)[:3])
    with open(os.path.join(out, 'branches.jsonl'), 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)
    json.dump(q_table(plan, rows), open(os.path.join(out, 'q_table.json'), 'w'), indent=1)
    summary = {k: sums[0][k] for k in ('model', 'temperature', 'm', 'seed', 'source_run')}
    summary.update(meta)
    summary.update({'decision_points': len(plan), 'pairs': sum(len(p['cands']) for p in plan),
                    'new_pairs': sum(len(p['new_cands']) for p in plan), 'branches': len(rows),
                    'state_ok_branches': sum(r['state_ok'] for r in rows),
                    'llm_calls': sum(r['llm_calls'] for r in rows) + meta['proposal_calls'],
                    'tokens': sum(r['tokens'] for r in rows), 'merged_parts': len(parts),
                    'duplicate_rows_dropped': dup})
    json.dump(summary, open(os.path.join(out, 'summary.json'), 'w'), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != 'picked'}, indent=2))


if __name__ == '__main__':
    if sys.argv[1] == 'split':
        split(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == 'merge':
        merge(sys.argv[2])
    else:
        sys.exit(__doc__)
