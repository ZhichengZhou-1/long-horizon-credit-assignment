#!/bin/bash
# Job 2 (2 x A100, one node): finish the shared GRPO warmup (resumes from its last checkpoint; job 1 was
# killed at step 15 when the WebShop workers' JVM heaps filled the host RAM), then the replay smoke test
# from the warmup checkpoint (3 iterations, no validation, no checkpoint).
R=${R:-$CREDIT_RUNS/train}
T=$(cd "$(dirname "$0")" && pwd)
summary() {  # per-iteration timing, replay counters, success rate, memory
    grep -oE "step:[0-9]+ - |timing_s/(gen|replay|update_actor|step|testing):[0-9.]+|replay/[a-z_]+:[0-9.]+|episode/success_rate:[0-9.]+|val/success_rate:[0-9.]+|perf/max_memory_allocated_gb:[0-9.]+" "$1" \
        | sed 's/ - $//' | paste -sd ' ' - | sed 's/ step:/\nstep:/g'
    grep -E "Error|error:" "$1" | grep -v -i warn | tail -3
}
echo "===== $(date '+%F %T') warmup on $(hostname)"
ARM=warmup STEPS=40 OUT=$R/warmup_s0 bash "$T/train_session.sh" >> "$R/warmup_s0.log" 2>&1
summary "$R/warmup_s0.log" | grep val
tail -3 "$R/warmup_s0/host_mem.log"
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
