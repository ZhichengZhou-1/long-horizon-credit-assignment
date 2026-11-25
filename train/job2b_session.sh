#!/bin/bash
# Job 2, continued in the same allocation: host memory still grows ~2.7 GB a step with -Xmx1g, so the
# warmup is restarted (from its last checkpoint, now saved every 5 steps) whenever it dies, up to
# 4 times; then the replay smoke test from the warmup checkpoint.
R=${R:-$CREDIT_RUNS/train}
T=$(cd "$(dirname "$0")" && pwd)
summary() {  # per-iteration timing, replay counters, success rate, memory
    grep -oE "step:[0-9]+ - |timing_s/(gen|replay|update_actor|step|testing):[0-9.]+|replay/[a-z_]+:[0-9.]+|episode/success_rate:[0-9.]+|val/success_rate:[0-9.]+|perf/max_memory_allocated_gb:[0-9.]+" "$1" \
        | sed 's/ - $//' | paste -sd ' ' - | sed 's/ step:/\nstep:/g'
    grep -E "Error|error:" "$1" | grep -v -i warn | tail -3
}
for try in 1 2 3 4; do
    [ -d "$R/warmup_s0/ckpt/global_step_40" ] && break
    echo "===== $(date '+%F %T') warmup try $try from step $(cat $R/warmup_s0/ckpt/latest_checkpointed_iteration.txt) on $(hostname)"
    ARM=warmup STEPS=40 OUT=$R/warmup_s0 EXTRA="trainer.save_freq=5" bash "$T/train_session.sh" >> "$R/warmup_s0.log" 2>&1
    tail -2 "$R/warmup_s0/host_mem.log"
done
summary "$R/warmup_s0.log" | grep val
ls "$R/warmup_s0/ckpt"
if [ -d "$R/warmup_s0/ckpt/global_step_40" ]; then
    echo "===== $(date '+%F %T') replay smoke test"
    rm -rf "$R/smoke_replay"
    ARM=replay STEPS=43 FORK=$R/warmup_s0/ckpt/global_step_40 OUT=$R/smoke_replay \
        EXTRA="trainer.test_freq=-1 trainer.save_freq=-1" bash "$T/train_session.sh" > "$R/smoke_replay.log" 2>&1
    summary "$R/smoke_replay.log"
    tail -3 "$R/smoke_replay/host_mem.log"
fi
echo "===== $(date '+%F %T') job done"
