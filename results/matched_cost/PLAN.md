# Matched-cost comparison: replay vs VinePPO-style state values — analysis plan

Written 2026-12-08, before any number in this folder was computed. It applies to every cell, to the cells that
already have a ground truth and to the new ones. The cells are set in "Model grid" below (decided later the same
day; it replaced the first grid, which took the trained policy of a size wherever the untrained one was too weak).

## Model grid (decided with the user, 2026-12-08)

This replaces "plan A" (which mixed trained and untrained policies within one environment).
- **Size study: the same three models in every cell.** These are Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct and
  Qwen2.5-32B-Instruct-AWQ, all untrained. The study runs in ALFWorld and tau-bench retail.
- **Unusable cells.** If an untrained model cannot do the task in a cell, the cell is reported as "not usable"; it is
  not filled with a trained model.
- **ALFWorld format retry.** In ALFWorld all three models use `credit/alfworld_retry.py`: an output that does not
  parse to an admissible action is resampled, up to 4 more times, with seeds derived from the step's seed. Without
  it, untrained 7B wrote invalid actions on 61% of steps and 1.5B on 17%. The ground truth and every method use the
  same policy with retry. Each attempt counts as one LLM call in the cost.
- **WebShop is not in the size study.** Untrained models cannot do WebShop: 1.5B succeeded 5.5% and 7B 0%, and 7B
  was still 0% with lenient parsing (2026-10-18). WebShop stays the main experiment, with the trained policies
  GRPO-1.5B and GiGPO-7B. If the untrained 32B pilot shows mixed tasks, that cell is added as an extra point.
- **ALFWorld mix30 is kept.** It is a 0.7 base + 0.3 GiGPO-7B weight interpolation, standing in for a
  mid-training checkpoint. It is reported as a training-stage point, outside the size study.
- **Claim.** The size study supports "replay vs VinePPO-style at matched cost holds (or not) for each of the three
  models". It does not support a trend in model size: each cell has 25–40 runs, and the gap so far follows the share
  of always-fail tasks rather than size. Results are reported per cell, by task kind (always-fail / mixed), and
  pooled across cells.

### Pilot results for the grid (2026-12-09, before any ground truth on the new cells)

Each pilot: 4 episodes per task. "Mixed" = 1–3 wins of 4, "always-fail" = 0 of 4.

| cell | success | always-fail | mixed | always-win | note |
|---|---|---|---|---|---|
| ALFWorld 1.5B, retry (8818879) | 12.5% | 69 | 28 | 3 | 1.21 calls/step; 8 of 18,851 steps invalid after 5 tries |
| ALFWorld 7B, retry (8818881) | 33.5% | 51 | 29 | 20 | 1.65 calls/step; 289 of 15,676 (1.8%) invalid after 5 tries |
| ALFWorld 32B, retry (8829113) | 61.5% | 24 | 28 | 48 | 1.21 calls/step; 106 of 11,667 (0.9%) invalid after 5 tries |
| tau-bench 1.5B (8818884) | 4.8% | 107 | 5 | 3 | 83 of 460 episodes hit the 30-step limit |
| tau-bench 7B (existing pilot) | 20.2% | 65 | 47 | 3 | ground truth exists (formal + confirmation) |
| tau-bench 32B (8816994) | 40.2% | 35 | 66 | 14 | |
| WebShop 32B (8818558) | 2.0% | 94 | 6 | 0 | invalid actions 58%; buys in 4.5% of episodes |

Proposed usability (to confirm with the user):
- **Usable:** ALFWorld 1.5B and 7B; tau-bench 7B (done) and 32B.
- **Not usable:** tau-bench 1.5B (5 mixed tasks; the tau-bench 7B formal sample had 0 flips in its 10 always-fail
  runs, so always-fail tasks alone are unlikely to give flips); WebShop 32B (6 mixed tasks, 58% invalid actions).
- ALFWorld 32B: usable by the same bar as 1.5B/7B (28 mixed tasks, 0.9% invalid steps); whether to run its ground
  truth is the user's call (2026-12-09).

Trained checkpoints were considered on 2026-12-09 and **not added** (user's decision). Found on Hugging Face:
third-party ALFWorld 1.5B (chanyoungkim: GiGPO/GRPO/PPO step 140, STRATA steps 10–140) and Salesforce xLAM-2-1b /
32b (Qwen2.5 shapes, SFT, CC-BY-NC) for tau-bench; none for ALFWorld 32B or a Qwen tau-bench 7B; the official
GiGPO-7B ALFWorld is too strong to test replay (97% in our 12-05 pilot).

## Why

The earlier comparisons matched cost only roughly, and in different ways:
- tau-bench: replay 749–996 calls per run against VinePPO-style K=4 at 754–1,057, on average.
- ALFWorld: 5,318 against 4,260.
- WebShop: replay limited to VinePPO's budget, averaged over runs.

Per run, replay's cost varies: on tau-bench it was 0.52–1.69 times the K=4 cost. So a fixed K gives VinePPO more
budget on some runs and less on others.

## Cost

A method's cost on a run is every LLM call it makes there:
- the policy (agent) calls of its draws;
- in tau-bench, also the simulated user's calls;
- the policy calls that propose candidate actions, where candidates are proposed by the policy. In tau-bench this
  is 8 per scanned step. In ALFWorld, candidates are the environment's admissible actions, so there are no proposal
  calls.

In WebShop, cost is counted as in `analysis/compare_credit.py`: continuation calls only, with proposals left out for
both methods (under 1% of a budget). The ground truth's own draws are never charged to, or used by, a method.

## Methods

**Replay** runs exactly as pre-registered for the cell. Its cost on run r is B_r. tau-bench's looser accept is
charged the full replay cost B_r, an upper bound.

**VinePPO-style at matched cost** gets the same budget B_r on run r. It uses only the method value draws (phase
`mv`, separate from the ground truth's draws):
- **Allocation.** Draws are taken in passes. Pass p (p = 0, 1, ...) visits states s_0 … s_{T-1} in a fixed random
  order (seed: run key and p) and adds draw (t, p). Allocation stops before the first draw that would take the total
  above B_r. Every state therefore has the same number of draws, give or take one. Replay itself uses the first two
  passes, so B_r always covers at least two full passes.
- **Values.** V(s_t) is the mean of the draws of state t, and V(s_T) = 0 (the run failed).
- **Blame.** The largest drop V(s_{t-1}) − V(s_t), ties to the earliest step. The 5-state smoothed drop is
  reported alongside.
- **Extra draws.** Where B_r is larger than the cost of the existing passes, extra passes are drawn with the same
  code, seeds scheme and GPU type as the cell's own run, up to 10 passes. (The cap was first 8; it was raised to
  10 before anything was computed, because on ALFWorld replay cost up to 2.3 times the 4-pass cost.) Runs whose
  budget would need more than 10 passes are counted and reported; there, VinePPO gets 10 passes, i.e. less than
  B_r.

## Outcomes

**Primary (per cell).** On runs with a ground-truth flip: exact hit of the earliest flip, replay minus matched-cost
VinePPO (largest drop), paired. The 95% interval comes from a bootstrap with 2,000 resamples and seed 0; it is a
cluster bootstrap over tasks where a task has several runs. The bar and the replay variant are the cell's own
pre-registered ones.

**Secondary.**
- The same against the smoothed drop.
- Hits within 1 and 2 steps.
- Accuracy against cost for VinePPO at fixed K = 1 … 10.
- How often VinePPO's budget had to be capped.

## WebShop cells (added 2026-12-08, after looking at per-run costs only, before any accuracy number)

WebShop's data were made with a different pipeline (first-pass branches, reeval16, GT_all), so three points differ:
- **Replay** is adaptive replay (1 draw per candidate, 3 more to confirm), the variant of the final report and the
  primary of the pre-registered always-fail batch. Its cost depends on which first-pass rollout it draws, so it is
  averaged over 200 random draws (seed 0, as in `analysis/state_value_baseline.py`); on each draw VinePPO gets that
  draw's cost.
- **VinePPO pools** are the existing ones: up to 20 rollouts of the logged action per state (first pass 4 +
  reeval16 16, in that order) and the rollouts of the policy's own t=0 queries for V(s_0). Pass p uses rollout p of
  each pool; a state whose pool is used up is skipped. No extra draws are made. Where the budget exceeds what the
  pools hold, VinePPO gets all of it (capped), and the number of such runs is reported. Per-run costs seen before
  this was written: adaptive replay cost 0.4–2.1 times the 20-pass cost; 10 of 40 (GRPO-1.5B) and 11 of 40
  (GiGPO-7B) main-sample runs are above 1.
- **Scoring** is the cell's own (`analysis/compare_credit.py`): GT_all earliest flip, ties at random (expected hit)
  for both methods, rates weighted to all failed runs by stratum, weighted paired bootstrap. Ties to the earliest step
  are reported alongside. Samples: GRPO-1.5B main (40 runs), GRPO-1.5B always-fail batch (32), GiGPO-7B main (40);
  the main sample is the cell's primary, the always-fail batch its own row.

The existing cells keep their pre-registered results. This plan adds a matched-cost row to each of them and does not
replace them.
