#!/bin/bash
# Job 1 (2 x A100, one node): replay smoke test (3 iterations from the base model, no validation, no
# checkpoint), then the shared GRPO warmup (40 iterations, seed 0) that all arms fork from.
# Logs: $R/smoke_replay.log, $R/warmup_s0.log; this script's own output is a short summary.
R=${R:-$CREDIT_RUNS/train}
T=$(cd "$(dirname "$0")" && pwd)
summary() {  # per-iteration timing, replay counters, success rate, memory
    grep -oE "step:[0-9]+ - |timing_s/(gen|replay|update_actor|step|testing):[0-9.]+|replay/[a-z_]+:[0-9.]+|episode/success_rate:[0-9.]+|val/success_rate:[0-9.]+|perf/max_memory_allocated_gb:[0-9.]+" "$1" \
        | sed 's/ - $//' | paste -sd ' ' - | sed 's/ step:/\nstep:/g'
    grep -E "Error|error:" "$1" | grep -v -i warn | tail -3
}
echo "===== $(date '+%F %T') smoke test on $(hostname)"
ARM=replay STEPS=3 FORK=none OUT=$R/smoke_replay EXTRA="trainer.test_freq=-1 trainer.save_freq=-1" \
    bash "$T/train_session.sh" > "$R/smoke_replay.log" 2>&1
summary "$R/smoke_replay.log"
echo "===== $(date '+%F %T') warmup"
ARM=warmup STEPS=40 OUT=$R/warmup_s0 bash "$T/train_session.sh" > "$R/warmup_s0.log" 2>&1
summary "$R/warmup_s0.log" | tail -4
ls "$R/warmup_s0/ckpt"
echo "===== $(date '+%F %T') job done"
