# tau-bench retail ground truth — results

Run 2026-12-06/07 on nexus RTX A6000s as fixed in `PREREGISTRATION.md` (sample hash unchanged), with one deviation
recorded there: a continuation that outgrows the agent's 32,768-token context ends with reward 0 (2 draws, both in run
002-3). All 34 runs finished. Full numbers: `report.txt` (`analysis/tau_formal_report.py`); per-run labels: `labels/`;
all draws (18 MB): `~/lhca-bench-data/tau_retail_formal/runs/*/draws.jsonl`. About 5,700 agent + user calls per run
(ground truth 4,545, methods 1,156), roughly 28 A6000 GPU-hours.

**Ground truth.** 8 of the 24 mixed-task runs have an earliest flip (steps 6, 6, 6, 7, 12, 14, 18, 25); none of the 10
always-fail runs does. Every run has a lost-and-stays-lost step; what fails is the rescue bar. In 11 of the 16 mixed
runs without a flip, the best alternative wins 7-11 of 16 (0.44-0.69): clearly better than the logged path, but short
of 12 of 16. Many runs start lost: V(s_0) <= 0.19 in 12 of 24 mixed and 9 of 10 always-fail runs, i.e. the simulated
user's opening message for that run already makes success unlikely before the agent acts.

**Primary outcome (mixed tasks, earliest flip, exact, 8 runs).**

| method | agent + user calls / run | exact | within 1 | within 2 |
|---|---|---|---|---|
| replay (two stages) | 749 | 25% [0, 62] | 38% [0, 75] | 50% [12, 88] |
| VinePPO-style K=4 (largest drop) | 754 | 12% [0, 38] | 12% [0, 38] | 38% [12, 75] |
| VinePPO-style K=4, 5-state smoothed | 754 | 25% [0, 62] | 38% [0, 75] | 50% [12, 88] |
| VinePPO-style K=2 | 368 | 0% | 0% | 12% [0, 38] |
| always step 1, 2 or 3 | 0 | 0% | 0% | 0% |
| best fixed position (step 6, picked on the answers) | 0 | 38% [12, 75] | 50% [12, 88] | 50% [12, 88] |
| 16-draw ground-truth value curve, largest drop (diagnostic) | 3,018 | 50% [12, 88] | 62% [25, 88] | 75% [38, 100] |

Paired, replay minus VinePPO-style K=4: +12 points [0, +38] exact (pre-registered primary), +25 [0, +62] within 1,
+12 [-25, +50] within 2. Minus the smoothed variant: 0 at every tolerance. Minus K=2: +25 [0, +62] exact.

**Secondary.**
- Replay confirmed a flip on 2 of the 16 mixed runs without a ground-truth flip (001-0, 018-1), none of the 10
  always-fail runs, and 5 of the 8 runs with one: 2 exact (048-3, 069-3), 088-0 one step late, 050-3 three late,
  084-3 three early. Its misses come from its own 2-draw value curve choosing which steps to scan.
- Rescuing candidates at ground-truth flips: policy samples only in 3 runs, lookups only in 2, both in 3. The
  read-only lookups (ids already in the conversation but not looked up) were needed in 2 of 8 flips.
- Fixed early positions, strong on WebShop, score 0 here; flips sit at steps 6-25.

**Reading.** tau-bench does not separate replay from value-curve baselines. Replay beats VinePPO-style K=4 by one run
(2 vs 1 of 8 exact) and ties the smoothed variant; a fixed position picked on the answers does as well. The limit is
the ground truth itself: with this 7B agent and simulated user, a rescued state rarely reaches 75% success, so only 8
of 34 failed runs have a decisive step under the pre-registered definition, too few to compare methods (all intervals
include 0). The stricter question this setup can answer is whether a better action exists, and in most mixed runs it
does (best alternative 0.44-0.69 vs a logged value near 0), but by less than the bar fixed in advance.

## Exploratory: a lower rescue bar (not pre-registered, 2026-12-07)

Written after seeing the results above; `exploratory_relaxed_bar.txt` (`analysis/tau_relaxed_bar.py`), from the saved
draws, no new rollouts. The ground truth is recomputed with the bar at 10, 8 and 6 of 16 wins instead of 12, over the
same scanned steps (rescues by candidates that failed the 2-of-4 screen are missed, so low bars undercount). The
methods are unchanged, plus one variant from replay's own saved draws, "looser accept": a candidate counts once it wins
3 of its draws before its 2nd loss (pre-registered: 6, then a check of the logged action).

Mixed tasks, exact hit of the earliest flip:

| bar (wins of 16) | runs with a flip | replay | replay, looser accept | VinePPO-style K=4 | K=4 smoothed | always step 1 |
|---|---|---|---|---|---|---|
| 12 (pre-registered) | 8 / 24 | 25% | 38% | 12% | 25% | 0% |
| 10 | 10 / 24 | 30% | 40% | 10% | 20% | 0% |
| 8 | 18 / 24 | 33% | 44% | 17% | 22% | 17% |
| 6 | 19 / 24 | 32% | 47% | 16% | 26% | 16% |

At bar 8: replay minus K=4 +17 [-6, +44] exact, +28 [+11, +50] within 1; looser accept minus K=4 +28 [+11, +50],
minus the smoothed variant +22 [+6, +44] exact but +6 [-17, +28] within 1. Always-fail runs stay without a flip down
to bar 8 (one at bar 6).

**Reading.** With a bar of one in two (a better action exists and it succeeds about half the time), most mixed runs
have a decisive step (18 of 24) and replay is ahead of the unsmoothed value-curve baseline; a replay that accepts at
that level is also ahead of the smoothed one on exact hits, not within 1 step. This is one bar and one replay variant
chosen after seeing the data, so it is a hypothesis for a new pre-registered run (19 mixed tasks of the pool are
unused), not a result.

**Follow-up (2026-12-08).** The bar-8 comparison was then pre-registered and run on the 19 unused mixed tasks
(`../tau_retail_confirm/`). Looser replay vs VinePPO-style K=4 was confirmed (48% vs 15% exact, +33 [+12, +56]); the
comparison with the smoothed K=4 was not (+18 [-3, +42]).
