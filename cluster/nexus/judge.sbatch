#!/bin/bash
# LLM judge (credit/llm_judge.py) on one multi-GPU node: a vLLM server with tensor parallelism over the job's GPUs,
# then the judge jobs listed in $JOBS one after another (one line each: OUT SOURCE_EPISODES PLAN [PLAN ...]).
# llm_judge.py resumes, so a cut-off job can simply be submitted again.
#   sbatch -A nexus -p tron --qos=medium --gres=gpu:rtxa6000:2 -c 8 --mem=60G -t 04:00:00 \
#       --export=ALL,CREDIT_ROOT=...,REPO=...,JUDGE_MODEL=<hf folder>,JOBS=<file> -o <log> cluster/nexus/judge.sbatch
#SBATCH -J gt-judge
#SBATCH --open-mode=append
set -o pipefail
: "${CREDIT_ROOT:?}" "${REPO:?}" "${JUDGE_MODEL:?}" "${JOBS:?}"
export CREDIT_VERL_AGENT_DIR=${CREDIT_VERL_AGENT_DIR:-$CREDIT_ROOT/verl-agent}
# Several jobs may be queued for the same work (different GPU types / partitions; whichever starts first runs it):
# a job exits before loading the model if every output is finished (summary.json written) or another running job
# holds the lock for this JOBS file (a lock left by a job that is no longer running is taken over).
todo=$(while read -r out _; do [ -n "$out" ] && [ ! -s "$out/summary.json" ] && echo "$out"; done < "$JOBS")
[ -n "$todo" ] || { echo "$(date '+%F %T') job $SLURM_JOB_ID: all judge outputs already finished"; exit 0; }
LOCK=$JOBS.lock
if ! mkdir "$LOCK" 2>/dev/null; then
    holder=$(cat "$LOCK/job" 2>/dev/null)
    if [ -n "$holder" ] && squeue -h -j "$holder" -t RUNNING,COMPLETING 2>/dev/null | grep -q .; then
        echo "$(date '+%F %T') job $SLURM_JOB_ID: job $holder is already judging $JOBS"; exit 0
    fi
    rm -rf "$LOCK"; mkdir "$LOCK" || exit 0
fi
echo "$SLURM_JOB_ID" > "$LOCK/job"
NG=${SLURM_GPUS_ON_NODE:-$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | wc -l)}
echo "===== $(date '+%F %T') job $SLURM_JOB_ID on $(hostname): $NG GPUs: \
$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
source "$REPO/cluster/local_envs.sh"
export VLLM_CACHE_ROOT=/tmp/$USER/cache/vllm-$SLURM_JOB_ID TRITON_CACHE_DIR=/tmp/$USER/cache/triton-$SLURM_JOB_ID
PORT=$(/usr/bin/python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
LOG=$(dirname "$JOBS")/vllm-judge-$SLURM_JOB_ID.log
"$VLLM_PY" -m vllm.entrypoints.openai.api_server --model "$JUDGE_MODEL" --served-model-name judge \
    --host 127.0.0.1 --port "$PORT" --tensor-parallel-size "$NG" --max-model-len 32768 \
    --gpu-memory-utilization 0.90 --seed 0 --generation-config vllm --disable-log-requests --dtype "${JUDGE_DTYPE:-bfloat16}" \
    > "$LOG" 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null; rm -rf "$LOCK"' EXIT
up=0
for _ in $(seq 1 360); do  # loading ~65 GB from the network file system can take a while
    curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && { up=1; break; }
    kill -0 $VPID 2>/dev/null || break
    sleep 5
done
[ $up = 1 ] || { echo "vLLM failed to start"; tail -40 "$LOG"; exit 1; }
echo "$(date '+%F %T') judge server up (port $PORT)"
while read -r out src plans; do
    [ -n "$out" ] || continue
    echo "===== $(date '+%F %T') judging -> $out"
    "$WS_PY" "$REPO/credit/llm_judge.py" --model judge --base-url "http://127.0.0.1:$PORT/v1" --source "$src" \
        --plans $plans --out "$out" 2>&1 | grep -vE 'Warning|warn|click\.|Gym|gymnasium|Please upgrade|JAVA_TOOL|it/s'
done < "$JOBS"
echo "===== $(date '+%F %T') all judge jobs done"
