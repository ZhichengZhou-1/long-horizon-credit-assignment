#!/bin/bash
# Put replay5 (subtree credit) on the lab VM gin-worker, next to the untouched replay4 code. Runs on the Mac.
#   ~/lhca/code/verl-agent-r5 = a copy of verl-agent-r4 with train/verl-agent-r5-files/{webshop_replay.py,ppo_trainer.yaml,
#   dp_actor.py} (dp_actor: fixed optimizer-step count for match_updates)
#   ~/lhca/train: train_session.sh (ARM replay5 / replay5g), diag_session.sh (= train_session.sh without checkpoints
#   and validation, for the 2-step check), test_replay_cpu.py (+ replay5 case), run_diag5.sh (from replay4_s0 step 150),
#   run_diag5_early.sh (steps 41-42 from the warmup step-40 checkpoint), run_replay5_s0.sh, run_replay5g_s0.sh
# Starts nothing. Then on the VM (absolute paths, see run_cpu_test.sh):
#   bash ~/lhca/train/run_cpu_test.sh /home/zhicheng/lhca/code/verl-agent-r5 /home/zhicheng/lhca/envs/verl /home/zhicheng/lhca/hf/Qwen2.5-1.5B-Instruct
#   bash ~/lhca/train/run_diag5.sh        # steps 151-152 from replay4_s0 step 150, log ~/lhca/runs/diag_r5.log
set -euo pipefail
VM=zhicheng@40.121.8.47
T=$(cd "$(dirname "$0")" && pwd)
F=$T/verl-agent-r5-files
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=30 $VM)
"${SSH[@]}" 'set -e; cd ~/lhca/code; [ -d verl-agent-r5 ] || cp -a verl-agent-r4 verl-agent-r5'
# copy to .new and rename, so a running job never sees a half-written file
scp -q $F/replay_credit.py $VM:lhca/code/verl-agent-r5/agent_system/replay/replay_credit.py.new
scp -q $F/webshop_replay.py $VM:lhca/code/verl-agent-r5/agent_system/replay/webshop_replay.py.new
scp -q $F/ppo_trainer.yaml $VM:lhca/code/verl-agent-r5/verl/trainer/config/ppo_trainer.yaml.new
scp -q $F/dp_actor.py $VM:lhca/code/verl-agent-r5/verl/workers/actor/dp_actor.py.new
# ray_trainer.py: _save_checkpoint flushes the checkpoint to disk before the tracker names it (spot VM evictions)
scp -q $F/ray_trainer.py $VM:lhca/code/verl-agent-r5/verl/trainer/ppo/ray_trainer.py.new
scp -q $T/train_session.sh $VM:lhca/train/train_session.sh.new
scp -q $T/test_replay_credit.py $VM:lhca/train/test_replay_credit.py.new
scp -q $T/test_replay_cpu.py $VM:lhca/train/test_replay_cpu.py.new
scp -q $T/ckpt_guard.py $VM:lhca/train/ckpt_guard.py.new
"${SSH[@]}" 'set -e; R=~/lhca/code/verl-agent-r5
mv $R/agent_system/replay/replay_credit.py.new $R/agent_system/replay/replay_credit.py
mv $R/agent_system/replay/webshop_replay.py.new $R/agent_system/replay/webshop_replay.py
mv $R/verl/trainer/config/ppo_trainer.yaml.new $R/verl/trainer/config/ppo_trainer.yaml
mv $R/verl/workers/actor/dp_actor.py.new $R/verl/workers/actor/dp_actor.py
mv $R/verl/trainer/ppo/ray_trainer.py.new $R/verl/trainer/ppo/ray_trainer.py
cd ~/lhca/train
mv train_session.sh.new train_session.sh
mv test_replay_credit.py.new test_replay_credit.py
mv test_replay_cpu.py.new test_replay_cpu.py
mv ckpt_guard.py.new ckpt_guard.py
sed -e "s/trainer.save_freq=[^ ]* /trainer.save_freq=-1 /" -e "s/trainer.test_freq=5 /trainer.test_freq=0 /" \
    -e "s/gpu_memory_utilization=0.4 /gpu_memory_utilization=\${DIAG_UTIL:-0.4} /" train_session.sh > diag_session.sh
cat > run_diag5.sh <<'"'EOF'"'
source ~/lhca/train/gin.env
export VERL_AGENT=$G/code/verl-agent-r5
export ARM=replay5 STEPS=152 SEED=0 OUT=$RUNS/diag_r5 FORK=$RUNS/replay4_s0/ckpt/global_step_150
export EXTRA="algorithm.replay.dump=$RUNS/diag_r5/dump.jsonl"
bash ~/lhca/train/diag_session.sh > $RUNS/diag_r5.log 2>&1
EOF
cat > run_diag5_early.sh <<'"'EOF'"'
source ~/lhca/train/gin.env
export VERL_AGENT=$G/code/verl-agent-r5
export ARM=replay5 STEPS=42 SEED=0 OUT=$RUNS/diag_r5_early FORK=$FORK40
export EXTRA="algorithm.replay.dump=$RUNS/diag_r5_early/dump.jsonl"
bash ~/lhca/train/diag_session.sh > $RUNS/diag_r5_early.log 2>&1
EOF
for A in replay5 replay5g replay5_notree replay5_redistribute replay_allfail_pair; do cat > run_${A}_s0.sh <<EOF
source ~/lhca/train/gin.env
export VERL_AGENT=\$G/code/verl-agent-r5
export ARM=$A STEPS=150 SEED=0 OUT=\$RUNS/${A}_s0 FORK=\$FORK40
# spot VM: save every 5 steps and keep the previous checkpoint while the next one is written; before (re)starting,
# make sure the checkpoint the tracker names is intact (else fall back to an older one, or to FORK)
export SAVE_FREQ=5 KEEP_CKPT=2
python3 ~/lhca/train/ckpt_guard.py \$RUNS/${A}_s0/ckpt 2>&1 | tee -a \$RUNS/${A}_s0.log
bash ~/lhca/train/train_session.sh 2>&1 | tee -a \$RUNS/${A}_s0.log
EOF
done
diff train_session.sh diag_session.sh || true
md5sum $R/agent_system/replay/replay_credit.py $R/agent_system/replay/webshop_replay.py $R/verl/trainer/config/ppo_trainer.yaml $R/verl/workers/actor/dp_actor.py $R/verl/trainer/ppo/ray_trainer.py train_session.sh test_replay_credit.py test_replay_cpu.py ckpt_guard.py
ls -la run_diag5.sh run_diag5_early.sh run_replay5_s0.sh run_replay5g_s0.sh'
echo "local md5:"
md5 -q $F/replay_credit.py $F/webshop_replay.py $F/ppo_trainer.yaml $F/dp_actor.py $F/ray_trainer.py $T/train_session.sh $T/test_replay_credit.py $T/test_replay_cpu.py $T/ckpt_guard.py
