#!/bin/bash
# Independent ground truth (reviewer point 1): every candidate at every step of 30 failed runs with a
# flip step, 10 without one (strata from reeval16) and the 8 success controls, M=16, seed 2, plus 4 new
# policy queries at each search step. ~15 h on one A100 40 GB; resumable, so it can run in 8 h chunks.
# Run inside a GPU job: srun --jobid=<ID> --overlap bash experiments/reeval_all.sh
set -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
source "$REPO/cluster/local_envs.sh"
source "$REPO/cluster/vllm_server.sh"
MODEL=${MODEL:-langfeng01/GiGPO-Qwen2.5-7B-Instruct-WebShop}
RUN=${RUN:-$CREDIT_RUNS/merged_0_99+100_349+350_599}
OUT=${OUT:-$CREDIT_RUNS/reeval_all}
stage() { echo; echo "===== $(date "+%F %T") $*"; }
trap 'kill $VPID 2>/dev/null' EXIT
mkdir -p "$OUT"

stage "node $(hostname), $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
if start_server "$MODEL" "$OUT/vllm.log" 0.90; then
    "$WS_PY" "$REPO/credit/reeval_all.py" --model "$MODEL" --base-url "$VLLM_URL" --run "$RUN/branch_full" \
        --reeval "$RUN/reeval16" --source "$RUN/gigpo_eval/gigpo7b_t1.0/episodes.jsonl" \
        --ceiling "$RUN/goal_ceiling.txt" --n-flip 30 --n-noflip 10 --n-success 8 --sample-seed 0 \
        --new-queries 4 --m 16 --seed 2 --batch 128 --out "$OUT" || stage "re-estimate FAILED"
    stop_server
fi
stage "done"
