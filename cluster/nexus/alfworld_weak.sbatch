#!/bin/bash
# Weaker ALFWorld policies (pilot for "is there a sharp decisive step?"), reusing the alfworld-A assets and envs.
#   POLICY=base   Qwen2.5-7B-Instruct, no RL (verl-agent prompt)
#   POLICY=mixNN  weight interpolation (1 - NN/100) base + NN/100 GiGPO-7B-ALFWorld (stand-in for a mid-training
#                 checkpoint), e.g. mix50, mix30
#   POLICY=gigpo  the official policy itself, vcurve only, on the alfworld-A pilot episodes (comparison)
# Modes: pilot (100 valid_seen games x4, same task sample as alfworld-A), vcurve (state-value curves of failed
# runs; array task i of n handles runs i::n). Run dir: $root/alfworld-W/$POLICY.
#   sbatch --export=ALL,POLICY=mix50 cluster/nexus/alfworld_weak.sbatch pilot
#   sbatch --export=ALL,POLICY=mix50 --array=0-3 cluster/nexus/alfworld_weak.sbatch vcurve
#SBATCH -J alf-W
#SBATCH -p tron
#SBATCH -A nexus
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH -c 6
#SBATCH --mem=60G
#SBATCH -t 0-12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
: "${POLICY:?POLICY=base or mix50}"
root=${CREDIT_ROOT:-/fs/nexus-scratch/$USER/credit}
src=$root/alfworld-A
base=$root/models/qwen2.5-7b-instruct
run=$root/alfworld-W/$POLICY
code=${ALF_CODE:-$HOME/zhicheng-lhca/alfworld-W/code}
free_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)
if (( free_gb < 12 )); then echo "$(hostname -s): only ${free_gb} GB free in /tmp (the stage needs ~8 GB)"; exit 3; fi
stage=$(mktemp -d "/tmp/alfworld-$USER-$SLURM_JOB_ID.XXXXXX")
# fast_downward copies its 35 MB libdownward.so to $TMPDIR for every game a worker loads and keeps the deleted copy
# mapped until the worker exits; /tmp on tron nodes is shared (49 GB) and was filled. The env workers write it to RAM.
shm=$(mktemp -d "/dev/shm/alfworld-$USER-$SLURM_JOB_ID.XXXXXX")
pid=
cleanup() {
    if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; wait "$pid" || true; fi
    rm -rf -- "$stage" "$shm"
}
trap cleanup EXIT
trap 'exit 143' TERM INT  # scancel / preemption: still run the EXIT cleanup (an unpacked stage is ~8 GB)
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CREDIT_VERL_AGENT_DIR="$root/verl-agent" ALFWORLD_DATA="$stage/assets"
export XDG_CACHE_HOME="$stage/cache" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TMPDIR="$stage/tmp"
mkdir -p "$TMPDIR"
mkdir -p "$ALFWORLD_DATA" "$run/results" "$run/logs"
for z in "$src"/assets/*.zip; do unzip -qo "$z" '*valid_seen*' -d "$ALFWORLD_DATA"; done
tar -C "$stage" -xf "$src/cpu-env.tar"
py=$stage/venv/bin/python
tar -C "$stage" -xf "$root/envs/vllm-env.tar"
name=alfworld-$POLICY
source=$run/results
case $POLICY in
    base)  model=$base ;;
    mix[0-9][0-9]) model=$run/model
           if [[ ! -f $model/interpolation.json ]]; then
               "$stage/vllm/bin/python" "$code/credit/interpolate_weights.py" "$base" "$src/model" "$model" \
                   "$(awk -v n="${POLICY#mix}" 'BEGIN { print n / 100 }')"
           fi ;;
    # Value curves of the official policy's failed runs (alfworld-A pilot episodes, read only) for comparison.
    gigpo) model=$src/model; source=$src/results; name=langfeng01/GiGPO-Qwen2.5-7B-Instruct-ALFWorld ;;
    *) echo "unknown POLICY $POLICY"; exit 2 ;;
esac
port=$("$py" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$stage/vllm/bin/python" -m vllm.entrypoints.openai.api_server --model "$model" \
    --served-model-name "$name" --host 127.0.0.1 --port "$port" --max-model-len 4096 \
    --gpu-memory-utilization 0.92 --max-num-seqs 48 --dtype bfloat16 --generation-config vllm \
    --enforce-eager --disable-log-requests > "$run/logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
pid=$!
for _ in $(seq 1 180); do
    if curl -fs "http://127.0.0.1:$port/health" >/dev/null; then break; fi
    kill -0 "$pid" || { tail -40 "$run/logs/vllm-$SLURM_JOB_ID.log"; exit 1; }
    sleep 5
done
curl -fs "http://127.0.0.1:$port/health"
url="http://127.0.0.1:$port/v1"
case ${1:-pilot} in
    pilot)
        # Same seed and game sample as alfworld-A (manifest tasks are drawn from the same seed).
        TMPDIR="$shm" "$py" "$code/credit/alfworld_pilot_lowtmp.py" --model "$name" --revision "$POLICY" \
            --base-url "$url" --out "$run/results" --workers 32
        ;;
    vcurve)
        TMPDIR="$shm" "$py" "$code/credit/alfworld_value_curve.py" --source "$source" --out "$run/results/value_curve" \
            --base-url "$url" --runs "${RUNS:-6}" --draws "${DRAWS:-8}" \
            --shard "${SHARD:-${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}}" --workers 32
        ;;
    formal)
        # Pre-registered ground truth + replay (results/alfworld_mix30/PREREGISTRATION.md); sample.json must exist.
        TMPDIR="$shm" "$py" "$code/credit/alfworld_formal.py" run --source "$source" --out "$run/formal" --base-url "$url" \
            --shard "${SHARD:-${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}}" --workers 32 --threads 3
        ;;
    *) exit 2 ;;
esac
