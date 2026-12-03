"""Task queue for the ground truth of a new policy: stages 1, 2 and 5 of experiments/scale_up.sh
(rollouts T=1.0 x4 per goal, replay branching M=4, independent re-estimate M=16 seed 1), cut into
goal-range shards so that many GPU workers (cluster/nexus/worker.sbatch) can share it. Same settings as
the GiGPO-7B runs; HCAPO scores and RUDDER embeddings (stages 3-4) are not part of the ground truth.

Success controls: the GiGPO-7B runs had 8 (2-4 per goal range). Here the first --controls shards take
the first always-successful task of their range.

Usage: python3 make_gt_queue.py RUN MODEL [--goals 0-599] [--shard-size 15] [--controls 8]
  RUN/goal_ceiling.txt must exist (it depends on the goals only; copy the GiGPO-7B one).
Writes RUN/queue/config.sh and RUN/queue/tasks/gAAA_BBB.sh; shard outputs go to RUN/shards/gAAA_BBB/.
"""
import argparse
import os

TASK = r'''#!/bin/bash
# goals {a}-{b}: rollouts -> replay branching (M=4) -> independent re-estimate (M=16, seed 1).
# Each stage is skipped when done and resumes when cut off. Needs MODEL VLLM_URL WS_PY REPO BATCH.
set -eo pipefail
RUN={run}
S=$RUN/shards/{name}
SRC=$S/policy_eval/t1.0
mkdir -p "$SRC" "$S/branch_full" "$S/reeval16"
stage() {{ echo "===== $(date '+%F %T') [job $SLURM_JOB_ID on $(hostname)] {name}: $*"; }}
if [ ! -e "$SRC/verified" ]; then
    stage "1. rollouts"
    "$WS_PY" "$REPO/credit/rollout.py" --model "$MODEL" --base-url "$VLLM_URL" --out "$SRC" \
        --tasks {a}-{b} --n-per-task 4 --batch 64 --temperature 1.0 | tail -25
    "$WS_PY" "$REPO/checks/verify_rollout.py" "$SRC" > "$SRC/verify.txt"
    tail -1 "$SRC/verify.txt"
    grep -q RESTORABLE "$SRC/verify.txt" && touch "$SRC/verified"
    [ -e "$SRC/verified" ]
fi
if [ ! -s "$S/branch_full/summary.json" ]; then
    stage "2. replay branching, M=4"
    "$WS_PY" "$REPO/credit/branch_llm.py" --model "$MODEL" --base-url "$VLLM_URL" --source "$SRC/episodes.jsonl" \
        --ceiling "$RUN/goal_ceiling.txt" --n-fail 999 --n-mixed 999 --n-success {n_success} --m 4 \
        --max-cands 12 --search-samples 4 --temperature 1.0 --batch "$BATCH" --out "$S/branch_full" | sed '/^  idx/d'
fi
if [ ! -s "$S/reeval16/summary.json" ]; then
    stage "3. independent re-estimate, M=16"
    "$WS_PY" "$REPO/credit/reeval.py" --model "$MODEL" --base-url "$VLLM_URL" --run "$S/branch_full" \
        --source "$SRC/episodes.jsonl" --ceiling "$RUN/goal_ceiling.txt" --m 16 --seed 1 --batch "$BATCH" \
        --out "$S/reeval16" | tail -14
fi
stage "shard done"
'''


def main(args):
    a0, a1 = map(int, args.goals.split('-'))
    q = os.path.join(args.run, 'queue')
    os.makedirs(os.path.join(q, 'tasks'), exist_ok=True)
    assert os.path.exists(os.path.join(args.run, 'goal_ceiling.txt')), 'copy goal_ceiling.txt into RUN first'
    with open(os.path.join(q, 'config.sh'), 'w') as f:
        f.write(f'# sourced by worker.sbatch; exported to the task scripts\n'
                f'export MODEL={args.model}\nexport NLOOPS={args.nloops}\nexport BATCH={args.batch}\n')
    names = []
    for i, a in enumerate(range(a0, a1 + 1, args.shard_size)):
        b = min(a + args.shard_size - 1, a1)
        name = f'g{a:03d}_{b:03d}'
        with open(os.path.join(q, 'tasks', name + '.sh'), 'w') as f:
            f.write(TASK.format(a=a, b=b, run=args.run, name=name, n_success=1 if i < args.controls else 0))
        names.append(name)
    print(f'{len(names)} shards in {q}: {names[0]} .. {names[-1]}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('model')
    p.add_argument('--goals', default='0-599')
    p.add_argument('--shard-size', type=int, default=15)
    p.add_argument('--controls', type=int, default=8)
    p.add_argument('--nloops', type=int, default=2, help='task loops per GPU (they share one vLLM server)')
    p.add_argument('--batch', type=int, default=96, help='concurrent branches per task loop')
    main(p.parse_args())
