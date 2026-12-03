#!/bin/bash
# GPU worker for a task queue (cluster/nexus/queue.py): unpack the envs to node-local disk, start one
# vLLM server for $MODEL, then run NLOOPS task loops that claim tasks until none is left. Tasks are
# resumable, so a preempted (requeued) or timed-out worker loses only unfinished branches.
# Submit with cluster/nexus/submit_workers.sh (it sets account / partition / QOS / GPU type / time).
#   env: QUEUE (queue dir with config.sh), CREDIT_ROOT, REPO
#SBATCH -J gt-worker
#SBATCH --requeue
#SBATCH --open-mode=append
set -o pipefail
: "${QUEUE:?}" "${CREDIT_ROOT:?}" "${REPO:?}"
export CREDIT_VERL_AGENT_DIR=${CREDIT_VERL_AGENT_DIR:-$CREDIT_ROOT/verl-agent} CREDIT_RUNS=${CREDIT_RUNS:-$CREDIT_ROOT/runs}
source "$QUEUE/config.sh"  # MODEL, NLOOPS, BATCH, ... (also exported to the task scripts)
QPY="/usr/bin/python3 $REPO/cluster/nexus/queue.py"
echo "===== $(date '+%F %T') job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname): \
$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader), cpus $SLURM_CPUS_ON_NODE"
$QPY release "$QUEUE" "$SLURM_JOB_ID"  # locks of an earlier run of this job (requeue)
[ "$($QPY pending "$QUEUE")" -gt 0 ] || { echo "queue empty"; exit 0; }

source "$REPO/cluster/local_envs.sh"
export VLLM_CACHE_ROOT=/tmp/$USER/cache/vllm-$SLURM_JOB_ID TRITON_CACHE_DIR=/tmp/$USER/cache/triton-$SLURM_JOB_ID
LOCAL_MODEL=/tmp/$USER/models/$(basename "$MODEL")
( flock 9; mkdir -p "$LOCAL_MODEL"
  if command -v rsync > /dev/null; then rsync -a "$MODEL/" "$LOCAL_MODEL/"; else cp -a "$MODEL/." "$LOCAL_MODEL/"; fi
) 9> "/tmp/$USER/.model.lock"
VLLM_PORT=$(/usr/bin/python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
source "$REPO/cluster/vllm_server.sh"
# served under the shared $MODEL path, so every task (and its summary) names the same model
SERVE_LOG=$QUEUE/logs/vllm-$SLURM_JOB_ID.log
"$VLLM_PY" -m vllm.entrypoints.openai.api_server --model "$LOCAL_MODEL" --served-model-name "$MODEL" \
    --host 127.0.0.1 --port "$VLLM_PORT" --max-model-len 8192 --gpu-memory-utilization "${GPU_UTIL:-0.90}" \
    --seed 0 --generation-config vllm --disable-log-requests --dtype bfloat16 > "$SERVE_LOG" 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null' EXIT
up=0
for _ in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$VLLM_PORT/health" > /dev/null && { up=1; break; }
    kill -0 $VPID 2>/dev/null || break
    sleep 5
done
[ $up = 1 ] || { echo "vLLM failed to start"; tail -30 "$SERVE_LOG"; exit 1; }
echo "$(date '+%F %T') vLLM up on port $VLLM_PORT"
export VLLM_URL MODEL WS_PY VLLM_PY REPO CREDIT_ROOT QUEUE JAVA_HOME

loop() {
    local owner=$SLURM_JOB_ID.$1 name idle=0
    while true; do
        name=$($QPY claim "$QUEUE" "$owner")
        if [ -z "$name" ]; then  # nothing to claim: wait a while if others still hold tasks (new ones may appear)
            [ "$($QPY pending "$QUEUE")" -gt 0 ] && [ $idle -lt "${IDLE_MAX:-1200}" ] || break
            sleep 60; idle=$((idle + 60)); continue
        fi
        idle=0
        echo "$(date '+%F %T') [$owner] start $name"
        if bash "$QUEUE/tasks/$name.sh" >> "$QUEUE/logs/$name.log" 2>&1; then
            $QPY done "$QUEUE" "$name" "$owner"; echo "$(date '+%F %T') [$owner] done $name"
        elif curl -sf "http://127.0.0.1:$VLLM_PORT/health" > /dev/null; then
            $QPY fail "$QUEUE" "$name" "$owner"; echo "$(date '+%F %T') [$owner] FAILED $name"
        else  # the server died, not the task: leave it for another worker
            $QPY release "$QUEUE" "$owner"; echo "$(date '+%F %T') [$owner] vLLM down, stopping"; break
        fi
    done
}
for w in $(seq 1 "${NLOOPS:-2}"); do loop "$w" & sleep 20; done
wait
echo "===== $(date '+%F %T') job $SLURM_JOB_ID: no task left"
