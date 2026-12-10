#!/bin/bash
# AutomationBench pilot: pass rate and partial credit of local Qwen2.5 agents (7B on GPU 0, 32B-AWQ on GPU 1), each
# served by vLLM (same flags as the tau-bench agent) and driven by Zapier's own `auto-bench` runner with the
# limited_zapier toolset (the task's own tools, no tool search). Tasks: $OUT/tasks.txt (credit/automationbench_sample.py).
#   sbatch cluster/nexus/automationbench_pilot.sbatch            # both models, all sampled tasks
#   SMOKE=1 sbatch cluster/nexus/automationbench_pilot.sbatch    # 7B only, 5 tasks, to check the harness
#SBATCH -J ab-pilot
#SBATCH -p tron
#SBATCH -A nexus
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa6000:2
#SBATCH -c 8
#SBATCH --mem=60G
#SBATCH -t 0-10:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
root=${CREDIT_ROOT:-/fs/nexus-scratch/$USER/credit}
B=$root/automationbench
out=${OUT:-$B/pilot}
# Stages of this user's jobs that are no longer running (same prefix as tau_retail.sbatch, so each cleans the other's).
for d in /tmp/tau-"$USER"-*; do
    [[ -e $d ]] || continue
    id=${d##*/tau-$USER-}; id=${id%%.*}
    squeue -h -j "$id" -t RUNNING,COMPLETING 2>/dev/null | grep -q . || { echo "removing stale $d"; rm -rf -- "$d"; }
done
free_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)
if (( free_gb < 12 )); then echo "$(hostname -s): only ${free_gb} GB free in /tmp"; exit 3; fi
stage=$(mktemp -d "/tmp/tau-$USER-$SLURM_JOB_ID.XXXXXX")
pids=()
cleanup() {
    for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
    wait 2>/dev/null || true
    rm -rf -- "$stage"
}
trap cleanup EXIT
trap 'exit 143' TERM INT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENAI_API_KEY=EMPTY
export XDG_CACHE_HOME="$stage/cache" TMPDIR="$stage/tmp" VLLM_CACHE_ROOT="$stage/vllm-cache"
mkdir -p "$TMPDIR" "$out/logs"
tar -C "$stage" -xf "$root/envs/vllm-env.tar"
py=$stage/vllm/bin/python
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
port() { "$py" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])'; }
serve() {  # gpu, model dir, served name, dtype, port
    CUDA_VISIBLE_DEVICES=$1 VLLM_USE_V1=0 "$py" -m vllm.entrypoints.openai.api_server --model "$root/models/$2" \
        --served-model-name "$3" --host 127.0.0.1 --port "$5" --enable-auto-tool-choice --tool-call-parser hermes \
        --max-model-len 32768 --gpu-memory-utilization 0.90 --dtype "$4" --generation-config vllm --max-num-seqs 64 \
        --disable-cascade-attn --enforce-eager --enable-prefix-caching --disable-log-requests \
        > "$out/logs/vllm-$3-$SLURM_JOB_ID.log" 2>&1 &
    pids+=($!)
}
models=(qwen2.5-7b); p7=$(port); serve 0 qwen2.5-7b-instruct qwen2.5-7b bfloat16 "$p7"; ports=("$p7")
if [[ ${SMOKE:-0} != 1 ]]; then
    p32=$(port); serve 1 qwen2.5-32b-instruct-awq qwen2.5-32b-awq float16 "$p32"; models+=(qwen2.5-32b-awq); ports+=("$p32")
fi
for p in "${ports[@]}"; do
    for _ in $(seq 1 240); do
        curl -fs "http://127.0.0.1:$p/health" > /dev/null && break
        for q in "${pids[@]}"; do kill -0 "$q" || { tail -30 "$out"/logs/vllm-*-"$SLURM_JOB_ID".log; exit 1; }; done
        sleep 5
    done
    curl -fs "http://127.0.0.1:$p/health" > /dev/null || { echo "vLLM on port $p did not start"; exit 1; }
done
echo "$(date '+%F %T') servers up: ${models[*]}"
tasks=$(cat "$out/tasks.txt")
[[ ${SMOKE:-0} == 1 ]] && tasks=$(tr ',' '\n' < "$out/tasks.txt" | grep -E '^(simple|sales)\.' | awk -F. '{c[$1]++} c[$1]<=(($1=="simple")?3:2)' | paste -sd,)
# Qwen2.5 Instruct's own sampling (generation_config.json), as for the tau-bench agent; 2,048 tokens per reply.
body='{"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05, "max_tokens": 2048}'
cd "$B/AutomationBench"
runs=()
for i in "${!models[@]}"; do
    m=${models[$i]}; tag=$m${SMOKE:+-smoke}
    "$B/venv/bin/auto-bench" --model "$m" --base-url "http://127.0.0.1:${ports[$i]}/v1" --api-key EMPTY \
        --domains sales,marketing,operations,support,finance,hr,simple --toolset limited_zapier --tasks "$tasks" --max-steps 50 --max-concurrent "${CONC:-48}" --extra-body "$body" \
        --export-json "$out/$tag-$SLURM_JOB_ID.json" > "$out/logs/run-$tag-$SLURM_JOB_ID.log" 2>&1 &
    runs+=($!)
done
rc=0
for r in "${runs[@]}"; do wait "$r" || rc=1; done
echo "$(date '+%F %T') runs finished (rc=$rc)"
ls -la "$out"/*-"$SLURM_JOB_ID".json || true
exit $rc
