#!/bin/bash
# Task queue for the HCAPO-style hindsight scores (credit/hcapo_score.py, action and whole-response spans) of a
# ground-truth run made by make_gt_queue.py: one task per goal shard, same settings as experiments/scale_up.sh
# stage 3 (server at 0.60 GPU memory, since prompt_logprobs needs room; 2 requests per loop).
# Then merge: python3 analysis/merge_runs.py RUN/merged_hcapo RUN/shards/g* --subdirs hcapo_action,hcapo_response
#   bash make_hcapo_queue.sh RUN        -> RUN/queue_hcapo; submit workers with submit_workers.sh
set -eu
RUN=${1:?run dir}
Q=$RUN/queue_hcapo
mkdir -p "$Q/tasks"
cat > "$Q/config.sh" << EOF
# sourced by worker.sbatch; exported to the task scripts
$(grep '^export MODEL=' "$RUN/queue/config.sh")
export NLOOPS=2
export GPU_UTIL=0.60
EOF
for s in "$RUN"/shards/g*; do
    name=$(basename "$s")
    cat > "$Q/tasks/$name.sh" << EOF
#!/bin/bash
# HCAPO-style scores for the branched steps of $name (both spans); each span is written at the end, so rerunning is safe
set -eo pipefail
S=$s
for span in action response; do
    [ -s "\$S/hcapo_\$span/hcapo_scores.jsonl" ] && continue
    echo "===== \$(date '+%F %T') [job \$SLURM_JOB_ID on \$(hostname)] $name span=\$span"
    "\$WS_PY" "\$REPO/credit/hcapo_score.py" --model "\$MODEL" --base-url "\$VLLM_URL" \
        --source "\$S/policy_eval/t1.0/episodes.jsonl" --plan "\$S/branch_full/plan.json" --workers 2 \
        --span \$span --out "\$S/hcapo_\$span" | tail -3
done
EOF
done
echo "$(ls "$Q/tasks" | wc -l) tasks in $Q"
