#!/bin/bash
# Task queue for one more GT_all batch (credit/reeval_all.py) on a merged ground-truth run: task a_plan makes the plan
# (restores + new policy queries, one GPU) and splits it into NPARTS tasks by decision point (gtall_parts.py); workers
# (submit_workers.sh) then run the parts. Afterwards: python3 cluster/nexus/gtall_parts.py merge RUN/OUTNAME
#   bash make_gtall_queue.sh RUN OUTNAME NPARTS [extra reeval_all.py args, e.g. --sample FILE]
# Same settings as the main GT_all (driver.sh phase B): all candidates, 4 new queries, M=16, seed 2.
set -eu
RUN=${1:?run dir} NAME=${2:?output name} NPARTS=${3:?parts}
shift 3
M=$RUN/merged OUT=$RUN/$NAME Q=$RUN/queue_$NAME
[ ! -e "$OUT/sample.json" ] || { echo "$OUT already has a plan"; exit 1; }
mkdir -p "$Q/tasks" "$OUT"
GTALL_ARGS="--run $M/branch_full --reeval $M/reeval16 --source $M/policy_eval/t1.0/episodes.jsonl \
--ceiling $M/goal_ceiling.txt --new-queries 4 --m 16 --seed 2 $*"
cat > "$Q/config.sh" << EOF
# sourced by worker.sbatch; exported to the task scripts
$(grep '^export MODEL=' "$RUN/queue/config.sh")
export NLOOPS=2
export BATCH=96
export GTALL_ARGS="$GTALL_ARGS"
EOF
cat > "$Q/tasks/a_plan.sh" << EOF
#!/bin/bash
# GT_all plan for $NAME, then one task per part
set -eo pipefail
if [ ! -s "$OUT/sample.json" ]; then
    "\$WS_PY" "\$REPO/credit/reeval_all.py" --model "\$MODEL" --base-url "\$VLLM_URL" \$GTALL_ARGS \
        --batch "\$BATCH" --make-plan --out "$OUT"
fi
/usr/bin/python3 "\$REPO/cluster/nexus/gtall_parts.py" split "$OUT" $NPARTS "$Q"
EOF
echo "queue $Q (plan task; $NPARTS parts after planning), output $OUT"
