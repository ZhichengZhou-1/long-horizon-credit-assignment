# Results

`goals_0_599/` is the current version (all numbers in the main README); `goals_0_99/` is the first
version on goals 0-99 only, kept for reference. Paths inside the reports refer to `$CREDIT_RUNS`.

| file | produced by | content |
|---|---|---|
| `premise_report.txt` | `analysis/premise_check.py` | Phase 1: flip steps, their positions and action types, per failed run |
| `compare_credit.txt` | `analysis/compare_credit.py` | Phase 2: blame accuracy of each method vs the M=16 re-estimate |
| `cheap_replay_sim.txt` | `analysis/cheap_replay_sim.py` | cost vs recall of cheaper replay strategies (subsampled from the M=4 data) |
| `goals_0_599/rudder_fit.txt` | `analysis/rudder.py` | how well the RUDDER-style LSTM predicts the final score (held out) |
| `goals_0_599/rudder_replay_data/` | `experiments/rudder_replay_data.sh` | the same baseline trained on runs + all replay continuations: fit, Phase 2 comparison, embedding summary |
| `goals_0_599/reeval_all/` | `analysis/independent_gt.py`, `analysis/compare_credit.py` | reviewer point 1: ground truth from `credit/reeval_all.py` (every candidate, seed 2, M=16; 40 failed runs + 8 controls). `independent_gt.txt` = Phase 1 under GT_all; `compare_credit_gtall*.txt` = Phase 2 against it, with the RUDDER baseline trained on runs only / on runs + replay data: counts over the stratified sample, then the same rates weighted to all 123 failed runs with bootstrap 95% intervals |
| `goals_0_99/goal_ceiling_0_99.txt` | `credit/goal_ceiling.py 0..99` | best achievable score per goal; 7 goals are below 1.0 |
| `*/summaries/*.json` | `credit/rollout.py`, `branch_llm.py`, `reeval.py`, `step_features.py`, checks | per-run summaries (success rate, cost, wall time) |

In `goals_0_99/` the full branching run was originally stored as `branch_llm_full/` (now
`branch_full/` in `experiments/branch.sh`).
