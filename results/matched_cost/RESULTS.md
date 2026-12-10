# Matched-cost comparison: results so far

Plan: `PLAN.md` (written before any number here). Per run, VinePPO-style gets exactly the LLM calls replay used on
that run.

## WebShop (done 2026-12-08; offline, existing rollouts)

`analysis/matched_cost_webshop.py`, output `webshop.txt`. Adaptive replay vs VinePPO-style at matched cost. The
primary tie rule is ties at random (expected hit). Earliest flip, rates weighted to all failed runs.

| cell | runs with a flip | replay | VinePPO, matched | replay − VinePPO | always-fail | mixed |
|---|---|---|---|---|---|---|
| WebShop 1.5B (GRPO-1.5B), main sample | 33 | 70% | 71% | −1 [−14, +12] | +23 [−7, +57] (7 runs) | −7 [−22, +6] |
| WebShop 1.5B, always-fail batch | 25 | 90% | 43% | **+47 [+30, +64]** | (all) | – |
| WebShop 7B (GiGPO-7B), main sample | 32 | 83% | 53% | **+30 [+10, +49]** | +68 [+47, +84] (14 runs) | −1 [−23, +22] |

With ties to the earliest step: −5 [−21, +12], +55 [+32, +77], and +36 [+14, +58].

**Capping.** VinePPO's existing pools hold at most 20 rollouts per state. In the two main samples, 25–29% of random
draws hit that cap before reaching replay's budget. On average VinePPO spent 92–96% of replay's calls there, and
99% in the always-fail batch.

These numbers agree with the earlier average-budget comparisons:
- replay ≈ VinePPO on GRPO-1.5B mixed tasks, where the policy's mistake is usually its first search query;
- replay far ahead on always-fail tasks and on GiGPO-7B.

## tau-bench 7B, ALFWorld 7B (mix30) (done 2026-12-09)

`analysis/matched_cost_report.py`, outputs `tau_formal.txt`, `tau_confirm.txt`, `alfworld_mix30.txt`. Extra method
value passes were drawn on nexus (tau formal 8818882, tau confirm 8818883, ALFWorld mix30 8817087, up to 10 passes
per state). Data copied to `~/lhca-bench-data/matched_copy/`. Replay vs VinePPO-style at matched cost; blame =
largest drop, ties to the earliest step; exact hits. Cluster bootstrap over tasks.

| cell | runs with a flip | replay | VinePPO, matched | replay − VinePPO | within 1 | within 2 |
|---|---|---|---|---|---|---|
| tau-bench 7B, formal sample (replay) | 8 | 25% | 12% | +12 [+0, +38] | +25 [+0, +62] | +12 [−25, +50] |
| tau-bench 7B, confirmation sample (replay, looser accept) | 33 | 48% | 27% | **+21 [+3, +38]** | +9 [−10, +29] | −6 [−22, +14] |
| ALFWorld 7B (mix30) | 21 | 24% | 14% | +10 [−14, +33] | +10 [−19, +38] | +19 [−5, +43] |

Against the smoothed (5-state) VinePPO: +0 (formal), +18 [+0, +38] (confirmation), +10 [−10, +29] (ALFWorld).

**Capping: none.** With the extra passes, VinePPO used 98.8–99.7% of replay's calls on every run (0 runs capped).
Draws per state at matched cost: mean 4.1 on tau-bench (2.1–6.6), 4.8 on ALFWorld (2.3–9.1).

**Task kind.** Every run with a flip here is on a mixed task, so there is no always-fail split:
- the tau-bench formal sample has 10 always-fail runs, none with a ground-truth flip;
- the confirmation sample was drawn from mixed tasks;
- the ALFWorld sample was drawn from mixed games.

Reading:
- The confirmation sample's exact-hit gain holds at matched cost (+21, interval above 0). Against the fixed
  4-pass VinePPO it was 48% vs 15%; giving VinePPO replay's actual budget raises it to 27%, which narrows but does
  not close the gap.
- The gain is in exact localization only: within 1–2 steps VinePPO catches up (within 2 it is slightly ahead).
- The formal tau-bench sample (8 flips) and ALFWorld mix30 (21 flips) point the same way but are not significant.
