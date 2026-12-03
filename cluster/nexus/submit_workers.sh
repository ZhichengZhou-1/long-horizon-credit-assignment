#!/bin/bash
# Submit GPU workers for a task queue on UMIACS nexus (all free; no paid or Hopper/Blackwell GPUs).
#   TRON  jobs in partition tron (account nexus, QOS default = 1 GPU, 4 CPUs, 32G, <= 3 days); the
#         partition caps a user at 4 GPUs, and tron jobs may preempt scavenger jobs on tron nodes.
#   SCAV  jobs in partition scavenger (account scavenger): idle GPUs of lab nodes, preemptible
#         (requeued); a user may hold up to 11% of the partition.
# One GPU type for every worker (default rtxa4000, bf16), so the ground truth is not mixed across GPUs.
#   QUEUE=<run>/queue CREDIT_ROOT=... REPO=... bash submit_workers.sh TRON SCAV [GPU_TYPE] [SCAV_TIME]
set -eu
: "${QUEUE:?}" "${CREDIT_ROOT:?}" "${REPO:?}"
TRON=$1 SCAV=$2 GPU=${3:-rtxa4000} STIME=${4:-08:00:00}
mkdir -p "$QUEUE/logs"
COMMON=(-J "${JOB_NAME:-gtw-$(basename "$QUEUE")}" --gres=gpu:$GPU:1 -c 4 --mem=30G -o "$QUEUE/logs/worker-%j.out"
        --export=ALL,QUEUE=$QUEUE,CREDIT_ROOT=$CREDIT_ROOT,REPO=$REPO)
for _ in $(seq 1 "$TRON"); do
    sbatch --parsable -A nexus -p tron --qos=default -t "${TRON_TIME:-1-00:00:00}" "${COMMON[@]}" "$REPO/cluster/nexus/worker.sbatch"
done
for _ in $(seq 1 "$SCAV"); do
    sbatch --parsable -A scavenger -p scavenger --qos=scavenger -t "$STIME" "${COMMON[@]}" "$REPO/cluster/nexus/worker.sbatch"
done
