#!/bin/bash
# CPU reports for a ground-truth run of another policy (cluster/nexus/make_gt_queue.py + driver.sh layout, merged):
# the same Phase 1 / Phase 2 reports as for GiGPO-7B (results/goals_0_599), without the RUDDER-style baseline.
#   D/merged/{policy_eval/t1.0,branch_full,reeval16,hcapo_action,hcapo_response}, D/merged/goal_ceiling.txt, D/reeval_all
#   bash experiments/second_policy_analysis.sh D OUT        (e.g. ~/lhca-bench-data/grpo1.5b_s0_150 results/grpo1.5b_s0_150)
set -eo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
D=${1:?data dir} OUT=${2:?output dir}
M=$D/merged SRC=$D/merged/policy_eval/t1.0/episodes.jsonl GA=$D/reeval_all
HA=$M/hcapo_action/hcapo_scores.jsonl HR=$M/hcapo_response/hcapo_scores.jsonl
mkdir -p "$OUT/reeval_all"
py() { python3 "$REPO/analysis/$1" "${@:2}"; }

py premise_check.py "$M/branch_full" "$SRC" > "$OUT/premise_report.txt"
py cheap_replay_sim.py "$M/branch_full" "$SRC" "$M/goal_ceiling.txt" > "$OUT/cheap_replay_sim.txt"
py compare_credit.py "$M/reeval16" "$M/branch_full" "$HA" "$HR" "$SRC" > "$OUT/compare_credit_gt3.txt"
py independent_gt.py "$GA" "$M/branch_full" "$M/reeval16" "$SRC" > "$OUT/reeval_all/independent_gt.txt"
py compare_credit.py "$GA" "$M/branch_full" "$HA" "$HR" "$SRC" > "$OUT/reeval_all/compare_credit_gtall.txt"
py hcapo_faithful.py "$GA" "$M/branch_full" "$HA" "$HR" "$SRC" > "$OUT/reeval_all/hcapo_faithful_variants.txt"
# '' = no RUDDER-style rows
py state_value_baseline.py "$GA" "$M/branch_full" "$M/reeval16" "$HA" "$HR" "$SRC" '' \
    "$OUT/reeval_all/state_value_baseline" > "$OUT/reeval_all/state_value_baseline.txt"
for s in "$D"/merged/*/summary.json "$GA/summary.json"; do
    rel=${s#"$D"/}; mkdir -p "$OUT/summaries/$(dirname "$rel")"; cp "$s" "$OUT/summaries/$rel"
done
ls -la "$OUT" "$OUT/reeval_all"
