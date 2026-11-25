#!/bin/bash
# One arm of the comparison (ARM=grpo|gigpo|replay, seed SEED) from the shared warmup checkpoint to
# STEPS iterations, in one allocation. Host memory creeps up ~2.7 GB a step, so the run is restarted
# from its last checkpoint (saved every 5 steps) whenever it dies, as long as the last try advanced.
: "${ARM:?}"
SEED=${SEED:-0} STEPS=${STEPS:-150}
R=${R:-$CREDIT_RUNS/train}
T=$(cd "$(dirname "$0")" && pwd)
OUT=$R/${ARM}_s$SEED LOG=$R/${ARM}_s$SEED.log
FORK=${FORK:-$R/warmup_s$SEED/ckpt/global_step_40}
last() { cat "$OUT/ckpt/latest_checkpointed_iteration.txt" 2>/dev/null || echo none; }
for try in 1 2 3 4 5 6; do
    [ -d "$OUT/ckpt/global_step_$STEPS" ] && break
    before=$(last)
    echo "===== $(date '+%F %T') $ARM seed $SEED try $try from checkpoint $before on $(hostname)"
    ARM=$ARM SEED=$SEED STEPS=$STEPS OUT=$OUT FORK=$FORK EXTRA="trainer.save_freq=5 $EXTRA" \
        bash "$T/train_session.sh" >> "$LOG" 2>&1
    tail -1 "$OUT/host_mem.log"
    [ "$(last)" = "$before" ] && { echo "no progress since checkpoint $before, stopping"; break; }
done
grep -oE "step:[0-9]+ - |val/success_rate:[0-9.]+" "$LOG" | paste -sd ' ' | sed 's/ step:/\nstep:/g' | grep val | tail -4
echo "===== $(date '+%F %T') job done, checkpoint $(last)"
