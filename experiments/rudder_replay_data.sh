#!/bin/bash
# RUDDER-style baseline trained on the logged episodes PLUS every replay continuation (~90k
# trajectories instead of ~2.6k), to test whether its weak Phase 2 result is only a data problem.
# Needs one GPU (step embeddings) and the outputs of scale_up.sh / scale_analysis.sh.
# Usage (inside an allocation, after `source env.sh`): bash experiments/rudder_replay_data.sh [RANGE ...]
#   EXTRA_EPISODES="a.jsonl b.jsonl" adds more logged episodes to the training set (e.g. other temperatures)
set -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
source "$REPO/cluster/local_envs.sh"  # WS_PY (WebShop), VLLM_PY (torch)
RANGES=${*:-0_99 100_349 350_599}
MERGED=$CREDIT_RUNS/merged_${RANGES// /+}
D=$CREDIT_RUNS/rudder_replay_data
mkdir -p "$D"
stage() { echo; echo "===== $(date "+%F %T") $*"; }

stage "1. replay episodes and continuations to step texts"
EP=($EXTRA_EPISODES) BR=()
for r in $RANGES; do
    src=$CREDIT_RUNS/scale_$r/gigpo_eval/gigpo7b_t1.0/episodes.jsonl
    EP+=("$src")
    for b in branch_full reeval16; do BR+=("$CREDIT_RUNS/scale_$r/$b/branches.jsonl:$src"); done
done
"$WS_PY" "$REPO/credit/dump_branch_steps.py" --out "$D/all" --workers "${WORKERS:-14}" \
    --episodes "${EP[@]}" --branches "${BR[@]}" > "$D/dump.log" 2>&1 || exit 1
tail -1 "$D/dump.log"

stage "2. step embeddings"
"$VLLM_PY" "$REPO/credit/step_features.py" --steps "$D/all.texts.jsonl" --out "$D/feats" 2>&1 | tail -3

stage "3. RUDDER-style on episodes + continuations (scores the T=1.0 episodes only)"
"$VLLM_PY" "$REPO/analysis/rudder.py" --seqs "$D/all.seqs.jsonl:$D/feats.npy" --score-src gigpo7b_t1.0 \
    --out "$D/rudder.jsonl" | tail -2

stage "4. Phase 2 comparison with this baseline"
python3 "$REPO/analysis/compare_credit.py" "$MERGED/reeval16" "$MERGED/branch_full" \
    "$MERGED/hcapo_action/hcapo_scores.jsonl" "$MERGED/hcapo_response/hcapo_scores.jsonl" \
    "$MERGED/gigpo_eval/gigpo7b_t1.0/episodes.jsonl" "$D/rudder.jsonl" > "$D/compare_credit.txt"
cat "$D/compare_credit.txt"
stage "done"
