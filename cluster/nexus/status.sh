#!/bin/bash
# One-screen status of a ground-truth run on nexus: queues, workers, and per-shard progress.
#   bash status.sh RUN        (e.g. /fs/nexus-scratch/$USER/credit/runs/grpo1.5b_s0_150)
RUN=${1:?run dir}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
for q in "$RUN/queue" "$RUN/queue_gtall"; do
    [ -d "$q/tasks" ] || continue
    echo "== $(basename "$q"): $(/usr/bin/python3 "$REPO/cluster/nexus/queue.py" status "$q" | head -1)"
done
echo "== workers (running / pending by partition)"
squeue -h -u "$USER" -o "%j %P %T" | awk '$1 ~ /^gtw-|^gt-driver/ {n[$1" "$2" "$3]++} END {for (k in n) print "  " k, n[k]}' | sort
echo "== shards: episodes, success, branches done (stage 2 / stage 3)"
for s in "$RUN"/shards/g*; do
    [ -d "$s" ] || continue
    e=$(cat "$s/policy_eval/t1.0/episodes.jsonl" 2>/dev/null | wc -l)
    w=$(grep -c '"won": true' "$s/policy_eval/t1.0/episodes.jsonl" 2>/dev/null)
    b2=$(cat "$s/branch_full/branches.jsonl" 2>/dev/null | wc -l)
    p2=$(/usr/bin/python3 -c "import json,sys; p=json.load(open(sys.argv[1])); print(sum(len(x['cands']) for x in p)*4)" "$s/branch_full/plan.json" 2>/dev/null)
    b3=$(cat "$s/reeval16/branches.jsonl" 2>/dev/null | wc -l)
    printf "  %s  eps %3s won %3s  branch %6s/%-6s reeval %6s%s\n" "$(basename "$s")" "$e" "${w:-0}" "$b2" "${p2:-?}" "$b3" \
        "$([ -s "$s/reeval16/summary.json" ] && echo '  done')"
done
