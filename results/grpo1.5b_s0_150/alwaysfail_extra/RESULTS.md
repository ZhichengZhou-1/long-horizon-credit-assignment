# Extra GT_all batch on always-fail tasks (GRPO-1.5B s0@150) — results

Reported as fixed in `PREREGISTRATION.md`. Run 2026-12-03 16:45–17:18 on UMIACS nexus (rtxa4000, bf16).

**Run.** The 32 pre-drawn runs (`sample.json`, sha256 1fbb1d45…):
- 230 decision points and 3,568 (t, a) pairs, 1,178 of them never tried by the first pass;
- 57,088 branches with M = 16 and seed 2, every restore exact;
- 0 failed tasks and 0 duplicate rows.

**GT_all confirms the GT_3 strata.**
- A GT_all flip step exists in 25 / 25 runs of the flip stratum and in 0 / 7 of the no-flip stratum.
- Earliest flip by action: product choice 17, search query 6, option 2.
- It is in the first third of the run in 92% of cases and never at the last step.

**Primary outcome (pre-registered).** The matched-budget row at VinePPO-style K=16 picks replay adaptive (1 + 3 to
confirm): 442 vs 551 calls per run. Earliest-flip hit rate, weighted to the 86 runs:

| | earliest flip |
|---|---|
| replay adaptive | 90% [79, 98] |
| VinePPO-style K=16 | 39% [25, 55] |
| difference (paired bootstrap) | **+51 pts [+36, +66]** |

**Secondary.**

| outcome | result |
|---|---|
| any flip at K=16 | +55 pts [+40, +69] |
| matched budgets K = 4 / 8 / 12 / 16 / 20, earliest flip | +14 [+4, +23] / +33 / +47 / +51 / +51 pts |
| K=16 with VinePPO ties broken to the earliest step | +58 pts [+36, +79] |

Step ranking over all steps of all 32 runs (Spearman with GT_all regret; undefined correlation counted as 0):

| method | Spearman |
|---|---|
| replay M=4 | 0.64 |
| replay adaptive | 0.61 |
| replay M=1 | 0.55 |
| VinePPO-style K=20 | 0.11 (defined in only 10 / 32 runs) |
| oracle state value | 0.12 |

State values are flat on these tasks:
- no drop >= 0.25 in 25 / 32 runs;
- mean V(s_t) 0.023;
- V at the GT_all earliest flip step 0.113.

Other methods, earliest flip:

| method | earliest flip |
|---|---|
| HCAPO-style, best variant (action span, own outcome) | 36% [20, 56] |
| HCAPO eq. 5 as published | chance (16%) |
| first product click | 68% [48, 88] |
| last step | 0% |

**Pooled, descriptive.** The 12 always-fail runs of the main sample (weight 1) plus this batch, weighted to all 98
always-fail runs: replay adaptive 90% vs VinePPO-style K=16 41%, +49 pts [+35, +63].

**Reading.** On tasks GRPO-1.5B fails 4 of 4 times, trying alternative actions finds the decisive step far more often
than a drop in its own state values at the same budget. This is the same pattern as GiGPO-7B (+67 pts there).
- The near-tie in the main 40-run table comes from mixed tasks, where the decisive mistake is often a first search
  query that the policy itself usually avoids on a resample.
- It does not come from always-fail tasks.

Files in this folder:
- `state_value_baseline.txt` (all tables), `independent_gt.txt`, `hcapo_faithful_variants.txt`;
- `pooled_state_value_baseline.txt`;
- `summary_gtall_af.json`.
