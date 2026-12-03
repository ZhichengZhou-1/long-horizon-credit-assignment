# Extra GT_all batch on always-fail tasks (GRPO-1.5B s0@150) — fixed before running

Written 2026-12-03, before any branch of this batch was run.

**Question.** When GRPO-1.5B fails the same task in 4 of 4 episodes, does trying alternative actions (replay)
locate the decisive step better than looking for a drop in Monte Carlo state values (VinePPO-style), at a matched
rollout budget?

**Why this batch.** In the main stratified GT_all sample (40 failed runs), only 7 always-fail runs have a GT_all flip
step. The matched-budget difference there (replay adaptive 662 calls vs VinePPO-style K=16 678 calls, earliest flip,
always-fail) is +22 pts with a 95% interval of [-7, +57]: it allows both "no difference" and "a large replay advantage".

**Sample (fixed).** `sample.json` in this folder, drawn by `analysis/alwaysfail_sample.py` with seed 20261203
(sha256 of the file: 1fbb1d453a5530baec8516523e3f6b950e55820cc56e68a33c217b5a2b35fd22).
- Population: the 86 failed runs of always-fail tasks (solvable goals) that are not in the main GT_all sample.
- Strata under GT_3 (reeval16): 67 with a flip step, 19 without; 25 and 7 drawn at random.
- Rates are weighted to these 86 runs by stratum. Runs are not added, dropped or replaced after this point.

**Ground truth.** Same as the main GT_all: every candidate at every step (all admissible clicks plus 4 new policy
queries at search steps), M = 16, seed 2, temperature 1.0, same checkpoint, environment and code. Flip step:
q_success(logged action) <= 0.25 and some alternative >= 0.75.

**Methods scored.** Unchanged, from data that already exist (first pass M=4, reeval16):
- replay configurations (M=4, M=2, adaptive 1 + 3, M=1, alternative subsets);
- VinePPO-style K = 1..20 (largest drop, ties at random; ties-earliest as a sensitivity row);
- the HCAPO variants and the zero-cost rules (last step, first step, first product click).

**Primary outcome.** Earliest-flip hit rate, paired difference replay − VinePPO-style at the matched-budget row of
VinePPO-style K=16 in `analysis/state_value_baseline.py` section 3 (tie rule random: the replay configuration with the
largest mean cost not above VinePPO K=16's). Report the weighted point estimate and the paired bootstrap 95% interval.
The replay adaptive vs VinePPO K=16 pair from the main sample is reported next to it if the matched row picks a
different replay configuration.

**Secondary.** Any-flip and top-regret hit rates at every matched budget; step ranking (Spearman with GT_all regret)
over all steps of all 32 runs, including runs with no GT_all flip step; the GT_all flip rate of the two strata; a
descriptive pooled view together with the 12 always-fail runs of the main sample.

**Reporting.** All 32 runs are run in one go and reported in this form whether the difference grows, shrinks or
reverses. The main 40-run stratified table stays the main Phase 2 result; this batch is reported as a supplementary
experiment on always-fail tasks, separately.
