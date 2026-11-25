#!/bin/bash
# Job 3 (2 x A100): dump what replay sees, to diagnose why the replay arm trailed GRPO. Three short
# replay runs (3 iterations, 16 failed trajectories each, no validation, no checkpoint) from the warmup
# checkpoint and from the final replay and GRPO checkpoints; each writes one JSON line per replayed state.
R=${R:-$CREDIT_RUNS/train}
T=$(cd "$(dirname "$0")" && pwd)
for spec in w40:warmup_s0/ckpt/global_step_40:43 r150:replay_s0/ckpt/global_step_150:153 g150:grpo_s0/ckpt/global_step_150:153; do
    IFS=: read name ck steps <<< "$spec"
    echo "===== $(date '+%F %T') dump $name from $ck"
    rm -rf "$R/dump_$name" "$R/dump_$name.jsonl"
    ARM=replay STEPS=$steps FORK=$R/$ck OUT=$R/dump_$name \
        EXTRA="trainer.test_freq=-1 trainer.save_freq=-1 algorithm.replay.n_traj=16 algorithm.replay.dump=$R/dump_$name.jsonl" \
        bash "$T/train_session.sh" > "$R/dump_$name.log" 2>&1
    echo "$(wc -l < "$R/dump_$name.jsonl") states; $(grep -E 'Error|error:' "$R/dump_$name.log" | grep -v -i warn | tail -1)"
done
echo "===== $(date '+%F %T') job done"
