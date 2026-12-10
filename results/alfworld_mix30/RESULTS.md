# ALFWorld ground truth on mix30 — results

Run 2026-12-06 on nexus RTX A5000s exactly as fixed in `PREREGISTRATION.md` (sample hash unchanged); all 30 runs
finished. Full numbers: `report.txt` (`analysis/alfworld_formal_report.py`); per-run labels: `labels/`; all draws
(3.8 MB): `~/lhca-bench-data/alfworld_mix30/runs/*/draws.jsonl`. About 34,000 policy calls per run in total
(ground truth 28,700, methods 5,300), roughly 60 A5000 GPU-hours.

**Ground truth.** 21 of 30 failed runs have an earliest flip. The other 9 do become lost and stay lost, but no
alternative reaches 0.75 within the first 5 candidate steps; 5 of them start lost (V(s_0) <= 0.19). Flip positions are
spread: steps 1-3 (5 runs), 11-21 (6), 29-40 (10). Just before the flip the run is usually already half lost:
V(s_{j-1}) is 0.25-0.44 in 15 of 21 runs and >= 0.75 in one.

**Primary outcome (earliest flip, exact, 21 runs).**

| method | policy calls / run | exact | within 1 | within 2 |
|---|---|---|---|---|
| replay (two stages) | 5,318 | 24% [5, 43] | 33% [14, 52] | 43% [24, 62] |
| VinePPO-style K=4 (largest drop) | 4,260 | 0% [0, 0] | 5% [0, 14] | 5% [0, 14] |
| VinePPO-style K=4, 5-state smoothed | 4,260 | 10% [0, 24] | 29% [10, 48] | 29% [10, 48] |
| VinePPO-style K=2 | 2,143 | 10% [0, 24] | 19% [5, 38] | 24% [10, 43] |
| always step 1 (= best fixed position) | 0 | 14% [0, 33] | 19% [5, 38] | 24% [10, 43] |
| 16-draw ground-truth value curve, largest drop (diagnostic) | 17,129 | 24% [10, 43] | 24% | 29% |

Paired, replay minus VinePPO-style K=4: +24 points [+5, +43] (pre-registered primary); minus the smoothed variant:
+14 [0, +29] exact, +5 [-19, +29] within 1.

**Secondary.**
- Replay reported a confirmed flip on 1 of the 9 runs without a ground-truth flip and on 18 of the 21 with one.
- By position (not pre-registered): ground-truth flips at steps 1-25, replay 4/11 exact and 6/11 within 2; steps
  26-50, 1/10 and 3/10 (VinePPO-style variants 0/10).
- Replay's error is symmetric: 8 runs earlier, 5 exact, 8 later; median distance 3 steps.

**Reading.** The ordering of WebShop holds (replay > VinePPO-style > fixed position), but accuracy is far lower than on
WebShop (73-92% exact). Even the ground truth's own 16-draw value curve points at its flip step only 24% of the time:
with this policy a failed ALFWorld run usually slides from about 40% success to lost over several steps, so the
earliest flip is one of several nearly equivalent points rather than one clear mistake. Late flips (steps 29-40) may
partly reflect the 50-step limit. ALFWorld therefore supports replay relative to the baselines, and shows its limit:
when failures are gradual, a single decisive step is only loosely defined.
