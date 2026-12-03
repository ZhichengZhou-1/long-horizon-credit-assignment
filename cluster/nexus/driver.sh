#!/bin/bash
# Runs the whole ground truth for one policy on nexus without supervision:
#   A  queue RUN/queue: goal shards (rollouts, M=4 replay branching, M=16 re-estimate), make_gt_queue.py
#   B  merge the shards -> RUN/merged (+ premise report); queue RUN/queue_gtall: the GT_all plan
#      (reeval_all.py --make-plan, one GPU), split into NPARTS parts that run on many GPUs
#   C  merge the parts -> RUN/reeval_all (+ independent_gt report)
# While a queue has work, it keeps TRON tron workers and SCAV scavenger workers submitted (pending or
# running) and re-submits the ones that timed out or ended; pending workers are cancelled when a queue is
# empty. It stops if a task failed 3 times. A small CPU job (needs sbatch/squeue, no GPU):
#   sbatch -A nexus -p tron --qos=default -c 1 --mem=4G -t 3-00:00:00 -J gt-driver -o RUN/driver.log \
#       --export=ALL,RUN=<run>,CREDIT_ROOT=<root>,REPO=<repo> cluster/nexus/driver.sh
set -u
: "${RUN:?}" "${CREDIT_ROOT:?}" "${REPO:?}"
TRON=${TRON:-4} SCAV=${SCAV:-16} GPU=${GPU:-rtxa4000} NPARTS=${NPARTS:-24} POLL=${POLL:-300}
QPY="/usr/bin/python3 $REPO/cluster/nexus/queue.py"
log() { echo "$(date '+%F %T') $*"; }

top_up() {
    local q=$1 name="gtw-$(basename "$1")" nt ns waiting alive
    # only while some task is still unclaimed (or no worker is left to take over a stale lock): new
    # workers in the tail of a queue would just idle on a GPU
    waiting=$($QPY status "$q" | head -1 | sed 's/.*waiting \([0-9]*\).*/\1/')
    alive=$(squeue -h -u "$USER" -n "$name" | wc -l)
    [ "$waiting" -gt 0 ] || [ "$alive" -eq 0 ] || return 0
    nt=$((TRON - $(squeue -h -u "$USER" -n "$name" -p tron -o %i | wc -l)))
    ns=$((SCAV - $(squeue -h -u "$USER" -n "$name" -p scavenger -o %i | wc -l)))
    [ $nt -gt 0 ] || nt=0
    [ $ns -gt 0 ] || ns=0
    if [ $((nt + ns)) -gt 0 ]; then
        QUEUE=$q bash "$REPO/cluster/nexus/submit_workers.sh" $nt $ns "$GPU" > /dev/null \
            && log "submitted $nt tron + $ns scavenger workers for $(basename "$q")"
    fi
}

run_queue() {
    local q=$1 last=""
    while [ "$($QPY pending "$q")" -gt 0 ]; do
        top_up "$q"
        s=$($QPY status "$q" | head -1)
        [ "$s" != "$last" ] && log "$(basename "$q"): $s"
        last=$s
        sleep "$POLL"
    done
    # nothing is running any more: the remaining workers would only idle (up to IDLE_MAX) on GPUs the next
    # phase needs (the tron cap is 4), so cancel them, running ones included
    scancel -u "$USER" -n "gtw-$(basename "$q")"
    $QPY status "$q"
    [ -z "$($QPY failed "$q")" ]
}

log "driver on $(hostname), run $RUN, workers: $TRON tron + $SCAV scavenger ($GPU)"
log "== A: goal shards"
run_queue "$RUN/queue" || { log "A: tasks failed for good: $($QPY failed "$RUN/queue"); stopping"; exit 1; }

M=$RUN/merged
if [ ! -s "$M/reeval16/summary.json" ]; then
    log "== merging shards -> $M"
    /usr/bin/python3 "$REPO/analysis/merge_runs.py" "$M" "$RUN"/shards/g* \
        --subdirs policy_eval/t1.0,branch_full,reeval16 --ceiling "$RUN/goal_ceiling.txt" || exit 1
fi
/usr/bin/python3 "$REPO/analysis/premise_check.py" "$M/branch_full" "$M/policy_eval/t1.0/episodes.jsonl" \
    > "$M/premise_report.txt" && log "premise report: $M/premise_report.txt"

log "== B: GT_all (all candidates, M=16, seed 2) on 30 flip + 10 no-flip runs + 8 controls"
Q=$RUN/queue_gtall OUT=$RUN/reeval_all
mkdir -p "$Q/tasks" "$OUT"
GTALL_ARGS="--run $M/branch_full --reeval $M/reeval16 --source $M/policy_eval/t1.0/episodes.jsonl \
--ceiling $M/goal_ceiling.txt --n-flip 30 --n-noflip 10 --n-success 8 --sample-seed 0 --new-queries 4 --m 16 --seed 2"
cat > "$Q/config.sh" << EOF
# sourced by worker.sbatch; exported to the task scripts
$(grep '^export MODEL=' "$RUN/queue/config.sh")
export NLOOPS=2
export BATCH=96
export GTALL_ARGS="$GTALL_ARGS"
EOF
cat > "$Q/tasks/a_plan.sh" << EOF
#!/bin/bash
# GT_all plan (restores + 4 new policy queries per search step), then one task per part
set -eo pipefail
if [ ! -s "$OUT/sample.json" ]; then
    "\$WS_PY" "\$REPO/credit/reeval_all.py" --model "\$MODEL" --base-url "\$VLLM_URL" \$GTALL_ARGS \
        --batch "\$BATCH" --make-plan --out "$OUT"
fi
/usr/bin/python3 "\$REPO/cluster/nexus/gtall_parts.py" split "$OUT" $NPARTS "$Q"
EOF
run_queue "$Q" || { log "B: tasks failed for good: $($QPY failed "$Q"); stopping"; exit 1; }

log "== C: merging GT_all parts"
/usr/bin/python3 "$REPO/cluster/nexus/gtall_parts.py" merge "$OUT" > "$OUT/merge.log" || { tail "$OUT/merge.log"; exit 1; }
/usr/bin/python3 "$REPO/analysis/independent_gt.py" "$OUT" "$M/branch_full" "$M/reeval16" \
    "$M/policy_eval/t1.0/episodes.jsonl" > "$OUT/independent_gt.txt" && log "GT_all report: $OUT/independent_gt.txt"
log "== all done"
