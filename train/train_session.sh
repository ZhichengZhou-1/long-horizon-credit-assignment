#!/bin/bash
# One training run of the comparison on WebShop (verl-agent + replay patch, Qwen2.5-1.5B-Instruct,
# 2 x A100 40GB, one node). Settings are verl-agent's run_webshop.sh except the three memory settings
# needed on 40 GB cards; the arms differ only in the advantage estimator.
#   ARM=warmup  GRPO from the base model, STEPS iterations (the shared start of all arms)
#   ARM=grpo | gigpo | replay | replay2   continue from FORK (a warmup global_step_N dir) to STEPS iterations
# A run is resumable: if OUT already holds a checkpoint it continues from there (resume_mode auto),
# so a run longer than one job is just submitted again with the same OUT.
# Env: ARM STEPS OUT [SEED=0] [FORK] [EXTRA="more hydra overrides"]; paths below are Zaratan's.
# Usage (inside the allocation): ARM=warmup STEPS=40 OUT=... bash train/train_session.sh
set -o pipefail
: "${ARM:?}" "${STEPS:?}" "${OUT:?}"
SEED=${SEED:-0}
S=/scratch/zt1/project/cmsc848n/user/zzhou121
V=$S/credit/verl-agent
DATA=$S/credit/lhca-runs/rl_pilot/home/data/verl-agent/text  # 16 train / 128 val placeholder rows
L=/tmp/$USER/envs
mkdir -p "$OUT"
echo "===== $(date '+%F %T') $ARM seed $SEED to step $STEPS on $(hostname), $(nvidia-smi -L | wc -l) GPUs"
mkdir -p $L
if [ ! -x $L/verl/bin/python ] || [ $S/envs/verl-env.tar -nt $L/verl.stamp ]; then
    rm -rf $L/verl; tar -C $L -xf $S/envs/verl-env.tar && touch $L/verl.stamp
fi
export PATH=$L/verl/bin:$PATH JAVA_HOME=$L/verl
# -Xmx: each of the 256 WebShop workers runs a JVM (Lucene search) whose default heap cap is 1/4 of the
# node's RAM; uncapped they filled the job's 256 GB by step 15 of the first warmup (1g: still +2.7 GB a step)
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1 -XX:+UseSerialGC -Xmx${JAVA_XMX:-512m}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HOME=$S/.cache/huggingface HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export PYTHONUNBUFFERED=1 VLLM_ATTENTION_BACKEND=XFORMERS HF_DATASETS_CACHE=/tmp/$USER/cache/hf_datasets
export XDG_CACHE_HOME=/tmp/$USER/cache VLLM_CACHE_ROOT=/tmp/$USER/cache/vllm TRITON_CACHE_DIR=/tmp/$USER/cache/triton
export RAY_TMPDIR=/tmp/$USER/ray HOME=$OUT/home
mkdir -p "$HOME"
ulimit -u 65536 2>/dev/null

case $ARM in
    warmup|grpo) ALGO=(algorithm.adv_estimator=grpo) ;;
    gigpo) ALGO=(algorithm.adv_estimator=gigpo algorithm.gamma=0.95 algorithm.gigpo.step_advantage_w=1.0
                 algorithm.gigpo.mode=mean_norm) ;;
    replay) ALGO=(algorithm.adv_estimator=grpo algorithm.replay.enable=True) ;;
    replay2) ALGO=(algorithm.adv_estimator=grpo algorithm.replay.enable=True algorithm.replay.credit=product
                   algorithm.replay.min_samples=4 algorithm.replay.drop_zero=True) ;;
    *) echo "unknown ARM $ARM"; exit 1 ;;
esac
if [ -f "$OUT/ckpt/latest_checkpointed_iteration.txt" ]; then
    RESUME=(trainer.resume_mode=auto)
elif [ "$ARM" != warmup ] && [ "${FORK:-}" != none ]; then
    : "${FORK:?ARM $ARM starts from a warmup checkpoint (FORK=none: from the base model, for tests)}"
    RESUME=(trainer.resume_mode=resume_path trainer.resume_from_path=$FORK)
else
    RESUME=(trainer.resume_mode=disable)
fi
[ "$ARM" = warmup ] && VAL0=True || VAL0=False

CG=/sys/fs/cgroup/memory/slurm/uid_$(id -u)/job_${SLURM_JOB_ID:-x}  # what the job's memory limit counts
(while sleep 300; do echo "$(date '+%F %T') $(awk '$1 ~ /^total_(rss|shmem|cache)$/ {printf "%s %.0f G  ", $1, $2 / 2^30}' \
    $CG/memory.stat 2>/dev/null) limit $(awk '{printf "%.0f G", $1 / 2^30}' $CG/memory.limit_in_bytes 2>/dev/null)"; done) \
    >> "$OUT/host_mem.log" &
MEMLOG=$!
cd $V
python3 -m verl.trainer.main_ppo \
    "${ALGO[@]}" \
    data.train_files=$DATA/train.parquet data.val_files=$DATA/test.parquet \
    data.train_batch_size=16 data.val_batch_size=128 \
    data.max_prompt_length=4096 data.max_response_length=512 \
    data.filter_overlong_prompts=True data.truncation=error data.return_raw_chat=True \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-1.5B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    env.env_name=Webshop env.seed=$SEED env.max_steps=15 env.rollout.n=8 \
    env.resources_per_worker.num_cpus=0.1 \
    trainer.critic_warmup=0 'trainer.logger=[console]' \
    trainer.project_name=lhca_webshop trainer.experiment_name=${ARM}_s$SEED \
    trainer.n_gpus_per_node=2 trainer.nnodes=1 \
    trainer.save_freq=10 trainer.max_actor_ckpt_to_keep=1 trainer.default_local_dir=$OUT/ckpt \
    trainer.test_freq=5 trainer.total_epochs=$STEPS trainer.val_before_train=$VAL0 \
    "${RESUME[@]}" $EXTRA
rc=$?
kill $MEMLOG
echo "===== $(date '+%F %T') done (exit $rc)"
