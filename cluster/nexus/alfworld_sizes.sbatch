#!/bin/bash
# ALFWorld success-rate pilot of an untrained Qwen2.5-Instruct of another size (the model-size grid), with the same
# assets, envs, game sample and pilot script as cluster/nexus/alfworld_weak.sbatch (POLICY=base is the 7B there).
# 100 valid_seen games x 4. Run dir: $root/alfworld-W/<SIZE>.
#   SIZE=1.5b sbatch cluster/nexus/alfworld_sizes.sbatch
#   SIZE=32b  sbatch --gres=gpu:rtxa6000:1 cluster/nexus/alfworld_sizes.sbatch     (AWQ, float16)
# Mode topup (results/matched_cost/PLAN.md): extra method value passes for the finished mix30 formal runs, on a copy of
# alfworld-W/mix30/formal (alfworld-W/mix30/matched), with credit/alfworld_topup.py (alfworld_formal.py read-only):
#   SIZE=mix30 sbatch cluster/nexus/alfworld_sizes.sbatch topup
# Mode pilot-retry (the model-size study, decided 2026-12-08): the same pilot with credit/alfworld_retry.py (resample
# outputs that do not parse to an admissible action, up to 4 more times). Run dir: $root/alfworld-W/retry/<SIZE>.
#   SIZE=7b sbatch cluster/nexus/alfworld_sizes.sbatch pilot-retry
# Formal ground truth + replay with retry (each attempt = one call), same run dir; FORMAL_OUT (default formal) names
# the output dir under it. Sample first (no GPU work; the sample is fixed once written), then run, then top up:
#   SIZE=7b SAMPLE_ARGS='--n-mixed 30 --n-fail 10' sbatch cluster/nexus/alfworld_sizes.sbatch sample
#   SIZE=7b sbatch cluster/nexus/alfworld_sizes.sbatch formal-retry
#   SIZE=7b sbatch cluster/nexus/alfworld_sizes.sbatch topup-retry
# Or both in one job per shard, topping up in place (SHARD=i/n; one shard per GPU):
#   SIZE=32b SHARD=0/4 sbatch --gres=gpu:rtxa6000:1 cluster/nexus/alfworld_sizes.sbatch formal-topup-retry
# Host memory and CPUs: the 32B retry pilot peaked at 40.5 GB (MaxRSS), the mix30 formal and top-up jobs at 37 GB, with
# 1.5-2.7 cores on average. On scavenger, where host memory is often what is short rather than GPUs (2026-12-10):
#   SIZE=32b SHARD=0/4 sbatch -p scavenger -A scavenger --qos=scavenger --gres=gpu:rtxa6000:1 -c 4 --mem=48G \
#     cluster/nexus/alfworld_sizes.sbatch formal-topup-retry
# TP = GPUs for the model (tensor parallel), default 1. The A6000s were rarely free on scavenger (2026-12-11), so the
# 32B formal run uses two RTX A5000s (24 GB) per shard:  TP=2 ... --gres=gpu:rtxa5000:2 ... formal-topup-retry
#SBATCH -J alf-S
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
: "${SIZE:?SIZE=1.5b, 7b, 32b or mix30}"
root=${CREDIT_ROOT:-/fs/nexus-scratch/$USER/credit}
src=$root/alfworld-A
code=${ALF_CODE:-$HOME/zhicheng-lhca/alfworld-W/code}
mycode=${TAU_CODE:-$HOME/zhicheng-lhca/taubench/code}
case $SIZE in
    1.5b) model=$root/models/qwen2.5-1.5b-instruct; dtype=bfloat16 ;;
    7b)   model=$root/models/qwen2.5-7b-instruct; dtype=bfloat16 ;;
    32b)  model=$root/models/qwen2.5-32b-instruct-awq; dtype=float16 ;;
    mix30) model=$root/alfworld-W/mix30/model; dtype=bfloat16 ;;  # the formal run's policy (alfworld_weak.sbatch)
    *) echo "unknown SIZE $SIZE"; exit 2 ;;
esac
run=$root/alfworld-W/$SIZE
case ${1:-pilot} in pilot-retry|sample|formal-retry|formal-topup-retry|topup-retry) run=$root/alfworld-W/retry/$SIZE ;; esac
out=$run/${FORMAL_OUT:-formal}
name=alfworld-$SIZE
# Stages of this user's jobs that are no longer running (a preempted scavenger job may not get to remove its own).
# Kept unless squeue answers that the job is not running (empty answer) or unknown (an old job id).
for d in /tmp/alfworld-"$USER"-* /dev/shm/alfworld-"$USER"-*; do
    [[ -e $d ]] || continue
    id=${d##*/alfworld-$USER-}; id=${id%%.*}
    if q=$(squeue -h -j "$id" -t RUNNING,COMPLETING 2>&1); then [[ -n $q ]] && continue
    else [[ $q == *"Invalid job id"* ]] || continue; fi
    echo "removing stale $d"; rm -rf -- "$d"
done
free_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)
if (( free_gb < 12 )); then echo "$(hostname -s): only ${free_gb} GB free in /tmp (the stage needs ~8 GB)"; exit 3; fi
stage=$(mktemp -d "/tmp/alfworld-$USER-$SLURM_JOB_ID.XXXXXX")
# fast_downward keeps a 35 MB library copy per loaded game in $TMPDIR: the env workers write it to RAM (as alfworld_weak).
shm=$(mktemp -d "/dev/shm/alfworld-$USER-$SLURM_JOB_ID.XXXXXX")
pid=
cleanup() {
    if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; wait "$pid" || true; fi
    rm -rf -- "$stage" "$shm"
}
trap cleanup EXIT
trap 'exit 143' TERM INT
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CREDIT_VERL_AGENT_DIR="$root/verl-agent" ALFWORLD_DATA="$stage/assets"
export XDG_CACHE_HOME="$stage/cache" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TMPDIR="$stage/tmp"
mkdir -p "$TMPDIR" "$ALFWORLD_DATA" "$run/results" "$run/logs"
for z in "$src"/assets/*.zip; do unzip -qo "$z" '*valid_seen*' -d "$ALFWORLD_DATA"; done
tar -C "$stage" -xf "$src/cpu-env.tar"
py=$stage/venv/bin/python
if [[ ${1:-pilot} == sample ]]; then
    "$py" "$mycode/credit/alfworld_retry.py" --alf-code "$code" sample --source "$run/results" --out "$out" ${SAMPLE_ARGS:?}
    exit 0
fi
tar -C "$stage" -xf "$root/envs/vllm-env.tar"
port=$("$py" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$stage/vllm/bin/python" -m vllm.entrypoints.openai.api_server --model "$model" \
    --served-model-name "$name" --host 127.0.0.1 --port "$port" --max-model-len 4096 \
    --gpu-memory-utilization 0.92 --max-num-seqs 48 --dtype "$dtype" --generation-config vllm \
    --enforce-eager --disable-log-requests --tensor-parallel-size "${TP:-1}" > "$run/logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
pid=$!
for _ in $(seq 1 240); do
    if curl -fs "http://127.0.0.1:$port/health" >/dev/null; then break; fi
    kill -0 "$pid" || { tail -40 "$run/logs/vllm-$SLURM_JOB_ID.log"; exit 1; }
    sleep 5
done
curl -fs "http://127.0.0.1:$port/health"
case ${1:-pilot} in
    pilot)
        # Same seed and game sample as alfworld-A / alfworld-W (manifest tasks are drawn from the same seed).
        TMPDIR="$shm" "$py" "$code/credit/alfworld_pilot_lowtmp.py" --model "$name" --revision "$SIZE" \
            --base-url "http://127.0.0.1:$port/v1" --out "$run/results" --workers 32
        ;;
    pilot-retry)
        TMPDIR="$shm" "$py" "$mycode/credit/alfworld_retry.py" --alf-code "$code" pilot --model "$name" \
            --revision "$SIZE+retry4" --base-url "http://127.0.0.1:$port/v1" --out "$run/results" --workers 32
        ;;
    topup)
        [[ -d $run/matched ]] || cp -a "$run/formal" "$run/matched"
        TMPDIR="$shm" "$py" "$mycode/credit/alfworld_topup.py" --alf-code "$code" --source "$run/results" \
            --out "$run/matched" --base-url "http://127.0.0.1:$port/v1" --workers 32 --threads 3
        ;;
    formal-retry)
        TMPDIR="$shm" "$py" "$mycode/credit/alfworld_retry.py" --alf-code "$code" run --source "$run/results" \
            --out "$out" --base-url "http://127.0.0.1:$port/v1" --shard "${SHARD:-0/1}" --workers 32 --threads 3
        ;;
    formal-topup-retry)
        # the formal run, then the extra method value passes in place (as tau_retail.sbatch formal-topup); per shard
        TMPDIR="$shm" "$py" "$mycode/credit/alfworld_retry.py" --alf-code "$code" run --source "$run/results" \
            --out "$out" --base-url "http://127.0.0.1:$port/v1" --shard "${SHARD:-0/1}" --workers 32 --threads 3
        TMPDIR="$shm" "$py" "$mycode/credit/alfworld_retry.py" --alf-code "$code" topup --source "$run/results" \
            --out "$out" --base-url "http://127.0.0.1:$port/v1" --shard "${SHARD:-0/1}" --workers 32 --threads 3 \
            --max-k "${MAX_K:-10}"
        ;;
    topup-retry)
        [[ -d $run/matched ]] || cp -a "$out" "$run/matched"
        TMPDIR="$shm" "$py" "$mycode/credit/alfworld_retry.py" --alf-code "$code" topup --source "$run/results" \
            --out "$run/matched" --base-url "http://127.0.0.1:$port/v1" --workers 32 --threads 3
        ;;
    *) exit 2 ;;
esac
