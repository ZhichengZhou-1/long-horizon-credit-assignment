#!/bin/bash
#SBATCH --account=scavenger
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --gres=gpu:rtxa6000:2
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@180
# Arguments: experiment directory, training arm. Stage train_session.sh and ckpt_guard.py in bin/.
set -eu -o pipefail
ROOT=${1:?experiment directory}
export ARM=${2:?training arm}
case "$ARM" in replay5_notree|replay5_redistribute|replay_allfail_pair) ;; *) exit 2 ;; esac
export FORK="$ROOT/inputs/global_step_40" DATA="$ROOT/inputs/text"
export ENV_TAR="$ROOT/inputs/verl-env.tar" MODEL="$ROOT/inputs/Qwen2.5-1.5B-Instruct"
export VERL_AGENT="$ROOT/verl-agent-r5"
export OUT="$ROOT/${ARM}_s0" STEPS=150 SEED=0 SAVE_FREQ=5 KEEP_CKPT=2
# Release the allocation if it comes up before the training inputs have been staged.
# scontrol release JOBID makes a requeue-held job eligible again.
require_file() {
    if [[ ! -s "$1" ]]; then
        echo "Missing $1 on $(hostname). Returning allocation and holding $SLURM_JOB_ID."
        scontrol requeuehold "$SLURM_JOB_ID"
        exit 1
    fi
}
for f in "$ENV_TAR" "$MODEL/model.safetensors" "$FORK/data.pt" "$DATA/train.parquet" "$DATA/test.parquet"; do
    require_file "$f"
done
for rank in 0 1; do
    for shard in model optim extra_state; do
        require_file "$FORK/actor/${shard}_world_size_2_rank_${rank}.pt"
    done
done
mkdir -p "$OUT"
export ENV_DIR="/tmp/$USER/lhca-$SLURM_JOB_ID/envs" HF_HOME_DIR="$ROOT/inputs/hf"
export LHCA_TMP="/tmp/$USER/lhca-$SLURM_JOB_ID"
python3 "$ROOT/bin/ckpt_guard.py" "$OUT/ckpt"
tracker="$OUT/ckpt/latest_checkpointed_iteration.txt"
start=$(cat "$tracker" 2>/dev/null || echo 40)
on_limit() {
    local step
    step=$(cat "$tracker" 2>/dev/null || echo 40)
    if [[ $step =~ ^[0-9]+$ ]] && (( step > start && step < STEPS )); then
        echo "Time limit approaching at step $step. Requeuing the same arm."
        scontrol requeue "$SLURM_JOB_ID"
    fi
}
trap on_limit USR1
bash "$ROOT/bin/train_session.sh" &
pid=$!
# A trapped signal interrupts wait even when the trainer is still running.
while true; do
    if wait "$pid"; then exit 0; else rc=$?; fi
    if ! kill -0 "$pid" 2>/dev/null; then exit "$rc"; fi
done
