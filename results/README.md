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
| `goals_0_599/reeval_all/state_value_baseline*` | `analysis/state_value_baseline.py`, `analysis/plot_state_value_budget.py` | reviewer point 2: VinePPO-style Monte Carlo state-value baseline (value drop V(s_t) - V(s_{t+1}) from the logged action's first-pass + reeval16 rollouts, K <= 20; oracle on GT_all's own rollouts) vs replay at matched LLM-call budgets (expected over 200 random subsets), split into always-fail vs mixed tasks; `.txt` report, `_curve.csv`, `.json`, `_budget.png/.pdf` figure |
| `goals_0_599/reeval_all/hcapo_faithful_variants.txt`, `goals_0_599/hcapo_faithful_variants_gt3.txt` | `analysis/hcapo_faithful.py` | reviewer point 2: HCAPO-style rows with the clipped ratio of eq. 7, the temporal smoothing of App. A, eq. 5 as published (Q^H = 0 on failures = chance) and eq. 5 with the [0, 1] score as R; against GT_all and against the three-candidate re-estimate (reeval16) |
| `grpo1.5b_s0_150/` | `experiments/second_policy_analysis.sh` | second policy: our GRPO-1.5B (seed 0, step 150) on goals 0-599, same pipeline and settings as GiGPO-7B, run on nexus RTX A4000s: premise report, cheap-replay simulation, Phase 2 against GT_3 (`compare_credit_gt3.txt`) and GT_all (`reeval_all/`: independent_gt, compare_credit, HCAPO variants, state-value baseline; no RUDDER-style baseline) |
| `grpo1.5b_s0_150/alwaysfail_extra/` | `analysis/alwaysfail_sample.py`, `credit/reeval_all.py --sample`, `analysis/state_value_baseline.py` | pre-registered extra GT_all batch on 32 always-fail runs of the second policy: `PREREGISTRATION.md` (written before the run), `sample.json` (the fixed sample), `RESULTS.md`, the reports, and a descriptive view pooled with the main sample's 12 always-fail runs |
| `*/agentq_baseline.txt` (`goals_0_599/reeval_all/`, `grpo1.5b_s0_150/reeval_all/`, `grpo1.5b_s0_150/alwaysfail_extra/`) | `analysis/policy_proposal_baseline.py` | Agent Q-style baseline: replay restricted to the logged action plus the policy's own proposals (K = 1..8 samples per click step; the same policy-written queries as replay at search steps); scored like replay against GT_all; coverage of a GT_all flip action at the earliest flip step; split by always-fail vs mixed tasks |
| `*/math_shepherd_baseline.txt` (same three folders) | `analysis/math_shepherd_baseline.py` | Math-Shepherd-style step labels from the existing rollouts after each logged action (hard: any of N completions succeeds; soft: success rate vs a threshold), blame = first step labelled wrong; N = 1..20, against GT_all, split by task kind, paired with replay at about the same cost |
| `*/gigpo_credit_baseline.txt` (same three folders) | `analysis/gigpo_credit_baseline.py` | GiGPO's own step-level credit (verl-agent `mean_norm`): discounted return minus the mean over steps of the task's 4 policy episodes that saw the same page; blame = most negative; share of runs with no signal (all zero) and earliest-flip rates by task kind |
| `goals_0_99/goal_ceiling_0_99.txt` | `credit/goal_ceiling.py 0..99` | best achievable score per goal; 7 goals are below 1.0 |
| `*/summaries/*.json` | `credit/rollout.py`, `branch_llm.py`, `reeval.py`, `step_features.py`, checks | per-run summaries (success rate, cost, wall time) |

In `goals_0_99/` the full branching run was originally stored as `branch_llm_full/` (now
`branch_full/` in `experiments/branch.sh`).
