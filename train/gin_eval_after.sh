#!/bin/bash
# Validation control on gin-worker, after replay3f_s0 finishes (val only, no training):
# is replay3f's low val (train/val gap -0.11, every Zaratan run ~0) the VM's validation or replay3f itself?
#   grpo150_T0.4     GRPO s0 step 150 trained on Zaratan (Zaratan val there 0.523, steps 105-150 mean 0.581)
#   replay3f150_T0.4 replay3f final, same settings as the training run's val
#   replay3f150_T1.0 replay3f final at the training temperature (its train success ~0.55)
#   grpo150_T1.0     GRPO at the training temperature
# Summary lines go to $RUNS/eval/summary.txt.
source ~/lhca/train/gin.env
L=$RUNS/replay3f_s0.log
E=$RUNS/eval
mkdir -p $E
echo "$(date '+%F %T') waiting for replay3f_s0 to finish and the GRPO checkpoint copy" >> $E/summary.txt
until grep -q "===== .* done (exit" $L && [ -f $G/ckpt/grpo_s0/COPY_OK ]; do sleep 60; done
until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 30; done
ev() {  # name checkpoint temperature
    ARM=grpo STEPS=150 SEED=0 OUT=$E/$1 FORK=$2 VAL_BEFORE_TRAIN=True VAL_TEMP=$3 EXTRA=trainer.val_only=True \
        bash ~/lhca/train/train_session.sh > $E/$1.log 2>&1
    rc=$?
    echo "$(date '+%F %T') $1 exit $rc $(grep -aoE "val/success_rate'?: ?[0-9.]+" $E/$1.log | tail -1)" \
         "$(grep -aoE "val/webshop_task_score[^:]*'?: ?[0-9.]+" $E/$1.log | tail -1)" >> $E/summary.txt
}
ev grpo150_T0.4 $G/ckpt/grpo_s0/global_step_150 0.4
ev replay3f150_T0.4 $RUNS/replay3f_s0/ckpt/global_step_150 0.4
ev replay3f150_T1.0 $RUNS/replay3f_s0/ckpt/global_step_150 1.0
ev grpo150_T1.0 $G/ckpt/grpo_s0/global_step_150 1.0
echo "$(date '+%F %T') all done" >> $E/summary.txt
