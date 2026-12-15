#!/bin/bash
# tau-bench retail on one node with two GPUs: the agent (Qwen2.5-7B-Instruct by default, hermes tool parser) on the
# first, the simulated user (Qwen2.5-32B-Instruct-AWQ) on the second; then credit/tau_retail.py in the given mode.
# Other agents: AGENT_MODEL=<dir under models/> AGENT_DTYPE=<bfloat16|float16> PILOT=<pilot dir>, e.g.
#   AGENT_MODEL=qwen2.5-32b-instruct-awq AGENT_DTYPE=float16 PILOT=/fs/nexus-scratch/$USER/credit/tau-retail/pilot-32b \
#     sbatch cluster/nexus/tau_retail.sbatch pilot
# VLLM_USE_V1=0 --enforce-eager --disable-cascade-attn: with 48 concurrent requests sharing the long wiki prompt, the
# vLLM 0.8.5 V1 engine (prefix caching) returned garbled text (repeated words, stray <|im_start|>); a self-test of
# concurrent requests runs before any episode and stops the job if outputs are garbled.
#   sbatch cluster/nexus/tau_retail.sbatch pilot            (115 test tasks x 4)
#   sbatch --export=ALL,RUNS=6,DRAWS=8,SHARD=0/2 cluster/nexus/tau_retail.sbatch vcurve
# Host memory and CPUs: the 32B formal-topup jobs peaked at 22-30 GB (MaxRSS; 38 GB without prefix caching) and used
# ~1.5 cores on average; the 32B pilot peaked at 46 GB. On scavenger, where host memory is often what is short rather
# than GPUs, the 32B formal jobs ask for less (2026-12-10):
#   sbatch -p scavenger -A scavenger --qos=scavenger -c 4 --mem=40G ... cluster/nexus/tau_retail.sbatch formal-topup
# On scavenger the A6000s were rarely free (2026-12-11), so the 32B formal jobs moved to RTX A5000s, each model split
# over two of them:  TP=2 ... sbatch -p scavenger ... --gres=gpu:rtxa5000:4 cluster/nexus/tau_retail.sbatch formal-topup
#SBATCH -J tau-R
#SBATCH -p tron
#SBATCH -A nexus
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa6000:2
#SBATCH -c 8
#SBATCH --mem=60G
#SBATCH -t 0-12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
root=${CREDIT_ROOT:-/fs/nexus-scratch/$USER/credit}
run=$root/tau-retail
pilot=${PILOT:-$run/pilot}
agent_model=${AGENT_MODEL:-qwen2.5-7b-instruct}
code=${TAU_CODE:-$HOME/zhicheng-lhca/taubench/code}
tau=${TAU_DIR:-$HOME/zhicheng-lhca/taubench/tau-bench}
# Stages of this user's jobs that are no longer running (a preempted job may not get to remove its 8 GB stage).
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
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$stage/cache" TMPDIR="$stage/tmp" VLLM_CACHE_ROOT="$stage/vllm-cache"
mkdir -p "$TMPDIR" "$run/logs"
tar -C "$stage" -xf "$root/envs/vllm-env.tar"
py=$stage/vllm/bin/python
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
pc=(); [[ ${PREFIX_CACHE:-0} == 1 ]] && pc=(--enable-prefix-caching)  # V0 prefix caching; the self-test guards it
port() { "$py" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])'; }
ap=$(port); up=$(port)
# TP = GPUs per model (tensor parallel): 1 on RTX A6000s (48 GB, the default), 2 on RTX A5000s (24 GB) for the 32B
# models; ask for 2*TP GPUs. The agent gets GPUs 0..TP-1, the user TP..2TP-1. VLLM_PORT keeps the two servers'
# distributed-init ports apart.
tp=${TP:-1}
agpu=$(seq -s, 0 $((tp - 1))); ugpu=$(seq -s, "$tp" $((2 * tp - 1)))
CUDA_VISIBLE_DEVICES=$agpu VLLM_PORT=$((ap + 1000)) VLLM_USE_V1=0 "$py" -m vllm.entrypoints.openai.api_server --model "$root/models/$agent_model" \
    --served-model-name agent --host 127.0.0.1 --port "$ap" --enable-auto-tool-choice --tool-call-parser hermes \
    --max-model-len 32768 --gpu-memory-utilization 0.90 --dtype "${AGENT_DTYPE:-bfloat16}" --generation-config vllm \
    --max-num-seqs 64 --disable-cascade-attn --enforce-eager "${pc[@]}" --disable-log-requests --tensor-parallel-size "$tp" \
    > "$run/logs/vllm-agent-$SLURM_JOB_ID.log" 2>&1 &
pids+=($!)
CUDA_VISIBLE_DEVICES=$ugpu VLLM_PORT=$((up + 1000)) VLLM_USE_V1=0 "$py" -m vllm.entrypoints.openai.api_server --model "$root/models/qwen2.5-32b-instruct-awq" \
    --served-model-name user --host 127.0.0.1 --port "$up" --max-model-len 16384 --gpu-memory-utilization 0.90 \
    --dtype float16 --generation-config vllm --max-num-seqs 64 --disable-cascade-attn --enforce-eager "${pc[@]}" --disable-log-requests \
    --tensor-parallel-size "$tp" > "$run/logs/vllm-user-$SLURM_JOB_ID.log" 2>&1 &
pids+=($!)
for p in $ap $up; do
    for _ in $(seq 1 240); do
        curl -fs "http://127.0.0.1:$p/health" > /dev/null && break
        for q in "${pids[@]}"; do kill -0 "$q" || { tail -30 "$run"/logs/vllm-*-"$SLURM_JOB_ID".log; exit 1; }; done
        sleep 5
    done
    curl -fs "http://127.0.0.1:$p/health" > /dev/null || { echo "vLLM on port $p did not start"; exit 1; }
done
echo "$(date '+%F %T') both servers up"
commit=$(git -C "$tau" log -1 --format=%h)
common=(--tau-dir "$tau" --agent-url "http://127.0.0.1:$ap/v1" --user-url "http://127.0.0.1:$up/v1" --tau-commit "$commit")
"$py" "$code/credit/tau_retail.py" selftest "${common[@]}" --out "$stage/selftest"
case ${1:-pilot} in
    pilot)
        "$py" "$code/credit/tau_retail.py" pilot "${common[@]}" --out "$pilot" --tasks "${TASKS:-0-114}" \
            --trials "${TRIALS:-4}" --workers "${WORKERS:-48}" ${AGENT_MODEL:+--agent-model "$AGENT_MODEL"}
        ;;
    vcurve)
        "$py" "$code/credit/tau_retail.py" vcurve "${common[@]}" --source "$pilot" --out "$pilot/value_curve" \
            --runs "${RUNS:-6}" --draws "${DRAWS:-8}" --shard "${SHARD:-0/1}" --workers "${WORKERS:-48}"
        ;;
    formal)
        # Pre-registered ground truth + replay (results/tau_retail_formal/PREREGISTRATION.md); sample.json must exist.
        "$py" "$code/credit/tau_formal.py" run "${common[@]}" --source "$pilot" --out "$run/${FORMAL_OUT:-formal}" \
            --shard "${SHARD:-0/1}" --workers "${WORKERS:-48}" --threads "${THREADS:-4}" --only "${ONLY:-}"
        ;;
    topup)
        # Extra method value passes so VinePPO-style can get replay's own cost per run (results/matched_cost/PLAN.md).
        "$py" "$code/credit/tau_formal.py" topup "${common[@]}" --source "$pilot" --out "$run/${FORMAL_OUT:-formal}" \
            --shard "${SHARD:-0/1}" --workers "${WORKERS:-48}" --threads "${THREADS:-4}" --only "${ONLY:-}" \
            --max-k "${MAX_K:-10}"
        ;;
    formal-topup)
        # The formal run, then its matched-cost top-up in the same job (results/tau_retail_32b/PREREGISTRATION.md).
        "$py" "$code/credit/tau_formal.py" run "${common[@]}" --source "$pilot" --out "$run/${FORMAL_OUT:-formal}" \
            --shard "${SHARD:-0/1}" --workers "${WORKERS:-48}" --threads "${THREADS:-4}" --only "${ONLY:-}"
        "$py" "$code/credit/tau_formal.py" topup "${common[@]}" --source "$pilot" --out "$run/${FORMAL_OUT:-formal}" \
            --shard "${SHARD:-0/1}" --workers "${WORKERS:-48}" --threads "${THREADS:-4}" --only "${ONLY:-}" \
            --max-k "${MAX_K:-10}"
        ;;
    *) exit 2 ;;
esac
