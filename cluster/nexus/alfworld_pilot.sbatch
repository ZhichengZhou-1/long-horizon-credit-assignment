#!/bin/bash
#SBATCH -J alf-A-pilot
#SBATCH -p tron
#SBATCH -A nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH -c 4
#SBATCH --mem=30G
#SBATCH -t 1-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
root=${CREDIT_ROOT:-/fs/nexus-scratch/$USER/credit}
run=$root/alfworld-A
code=${ALF_CODE:-$HOME/zhicheng-lhca/alfworld-A/code}
stage=$(mktemp -d "/tmp/alfworld-$USER-$SLURM_JOB_ID.XXXXXX")
pid=
cleanup() {
    if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; wait "$pid" || true; fi
    rm -rf -- "$stage"
}
trap cleanup EXIT
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CREDIT_VERL_AGENT_DIR="$root/verl-agent" ALFWORLD_DATA="$stage/assets"
export XDG_CACHE_HOME="$stage/cache" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$ALFWORLD_DATA" "$run/results" "$run/logs"
for z in "$run"/assets/*.zip; do unzip -qo "$z" '*valid_seen*' -d "$ALFWORLD_DATA"; done
tar -C "$stage" -xf "$run/cpu-env.tar"
py=$stage/venv/bin/python
tar -C "$stage" -xf "$root/envs/vllm-env.tar"
port=$("$py" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
export MODEL=langfeng01/GiGPO-Qwen2.5-7B-Instruct-ALFWorld
revision=895c9fe1db239ae6140ffec7801a51e157292f83
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$stage/vllm/bin/python" -m vllm.entrypoints.openai.api_server --model "$run/model" \
    --served-model-name "$MODEL" --host 127.0.0.1 --port "$port" --max-model-len 4096 \
    --gpu-memory-utilization 0.92 --max-num-seqs 32 --dtype bfloat16 --generation-config vllm \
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
        "$py" "$code/credit/alfworld_pilot.py" --model "$MODEL" --revision "$revision" \
            --base-url "$url" --out "$run/results" --workers 16
        ;;
    confirmed)
        "$py" "$code/credit/alfworld_confirmed_replay.py" --source "$run/results" \
            --out "$run/results/position_probe/confirmed8" --sample-index "${SLURM_ARRAY_TASK_ID:?}" \
            --base-url "$url"
        ;;
    positions)
        # Four distinct failed tasks for the pilot diagnostic. The formal sample is chosen later.
        for mode in adaptive reference; do
            "$py" "$code/credit/alfworld_first_flip.py" --source "$run/results" \
                --out "$run/results/position_probe/$mode" --mode "$mode" --limit 4 \
                --base-url "$url"
        done
        ;;
    *) exit 2 ;;
esac
