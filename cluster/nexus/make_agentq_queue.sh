#!/bin/bash
# Task queue for the Agent Q-style baseline (credit/policy_proposals.py): policy proposals at the decision points of
# the run's GT_all plans (main sample + any extra batches), plus first-pass-style branches for proposed actions the
# first pass did not try. NSHARDS tasks; afterwards concatenate RUN/agentq/part_*/{proposals,branches}.jsonl.
#   bash make_agentq_queue.sh RUN NSHARDS [K]          -> RUN/queue_agentq; submit with submit_workers.sh
set -eu
RUN=${1:?run dir} N=${2:?shards} K=${3:-8}
M=$RUN/merged Q=$RUN/queue_agentq
PLANS=$(ls "$RUN"/reeval_all/plan.json "$RUN"/reeval_all_*/plan.json 2>/dev/null | tr '\n' ' ')
mkdir -p "$Q/tasks" "$RUN/agentq"
cat > "$Q/config.sh" << EOF
# sourced by worker.sbatch; exported to the task scripts
$(grep '^export MODEL=' "$RUN/queue/config.sh")
export NLOOPS=2
export BATCH=96
EOF
for i in $(seq 0 $((N - 1))); do
    cat > "$Q/tasks/s$(printf %02d "$i").sh" << EOF
#!/bin/bash
# Agent Q-style proposals, shard $i/$N
set -eo pipefail
P=$RUN/agentq/part_$i
[ -s "\$P/summary.json" ] && exit 0
"\$WS_PY" "\$REPO/credit/policy_proposals.py" --model "\$MODEL" --base-url "\$VLLM_URL" \
    --source "$M/policy_eval/t1.0/episodes.jsonl" --first "$M/branch_full" --plans $PLANS \
    --k $K --batch "\$BATCH" --shard $i/$N --out "\$P" | tail -20
EOF
done
echo "$N tasks in $Q; plans: $PLANS"
