#!/bin/bash
# WebShop success-rate pilot of an untrained Qwen2.5-Instruct of another size (the model-size grid): the same
# rollout script and protocol as the ground-truth runs (credit/rollout.py, goals 0-99, T=1.0 x4, strict parsing),
# from the nexus repo copy that produced them. Run dir: $root/runs/sizes/<SIZE>.
#   SIZE=32b sbatch cluster/nexus/webshop_sizes.sbatch            (AWQ, float16, one RTX A6000)
#SBATCH -J ws-S
#SBATCH -p tron
#SBATCH -A nexus
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH -t 0-08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -o pipefail
: "${SIZE:?SIZE=32b}"
export CREDIT_ROOT=${CREDIT_ROOT:-/fs/nexus-scratch/$USER/credit}
# as cluster/nexus/worker.sbatch
export CREDIT_VERL_AGENT_DIR=${CREDIT_VERL_AGENT_DIR:-$CREDIT_ROOT/verl-agent} CREDIT_RUNS=${CREDIT_RUNS:-$CREDIT_ROOT/runs}
REPO=${REPO:-$CREDIT_ROOT/repo}
case $SIZE in
    32b) MODEL_DIR=$CREDIT_ROOT/models/qwen2.5-32b-instruct-awq; DTYPE=float16; MODEL=Qwen/Qwen2.5-32B-Instruct-AWQ ;;
    1.5b) MODEL_DIR=$CREDIT_ROOT/models/qwen2.5-1.5b-instruct; DTYPE=bfloat16; MODEL=Qwen/Qwen2.5-1.5B-Instruct ;;
    *) echo "unknown SIZE $SIZE"; exit 2 ;;
esac
RUN=$CREDIT_ROOT/runs/sizes/$SIZE
mkdir -p "$RUN"
echo "===== $(date '+%F %T') job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
source "$REPO/cluster/local_envs.sh"
export VLLM_CACHE_ROOT=/tmp/$USER/cache/vllm-$SLURM_JOB_ID TRITON_CACHE_DIR=/tmp/$USER/cache/triton-$SLURM_JOB_ID
VLLM_PORT=$(/usr/bin/python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
VLLM_URL=http://127.0.0.1:$VLLM_PORT/v1
# same server flags as the ground-truth workers (cluster/nexus/worker.sbatch) apart from dtype
"$VLLM_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL_DIR" --served-model-name "$MODEL" \
    --host 127.0.0.1 --port "$VLLM_PORT" --max-model-len 8192 --gpu-memory-utilization 0.90 \
    --seed 0 --generation-config vllm --disable-log-requests --dtype "$DTYPE" > "$RUN/vllm-$SLURM_JOB_ID.log" 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null' EXIT
up=0
for _ in $(seq 1 240); do
    curl -sf "http://127.0.0.1:$VLLM_PORT/health" > /dev/null && { up=1; break; }
    kill -0 $VPID 2>/dev/null || break
    sleep 5
done
[ $up = 1 ] || { echo "vLLM failed to start"; tail -30 "$RUN/vllm-$SLURM_JOB_ID.log"; exit 1; }
echo "$(date '+%F %T') vLLM up"
OUT=$RUN/t1.0
"$WS_PY" "$REPO/credit/rollout.py" --model "$MODEL" --base-url "$VLLM_URL" --out "$OUT" \
    --tasks "${TASKS:-0-99}" --n-per-task 4 --batch 64 --temperature 1.0 | tail -20
"$WS_PY" "$REPO/checks/verify_rollout.py" "$OUT" | tail -3
echo "===== $(date '+%F %T') done"
