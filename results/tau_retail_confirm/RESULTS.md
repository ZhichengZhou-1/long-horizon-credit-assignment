# tau-bench retail confirmation (rescue bar 8 of 16) — results

Run 2026-12-07/08 on nexus tron RTX A6000s as fixed in `PREREGISTRATION.md` (sample hash 008edb32…, unchanged). Two
deviations are recorded there; both were written before any label had been looked at:
1. A draw whose simulated user outgrows its 16,384-token window counts as a loss, as an agent-side overflow already
   did. The final data hold no overflow draw. The draw that stopped 025-1 was drawn again with the new code and
   finished inside the window.
2. When the replay check reaches the end of the logged run (j = T), it counts 6 losses without drawing, because
   V(s_T) = 0 for a failed run. This applied in 2 runs (065-0, 085-1).

All 46 runs finished. Full numbers are in `report.txt` (`analysis/tau_confirm_report.py`) and per-run labels in
`labels/`. All draws (3 MB) are in `~/lhca-bench-data/tau_retail_confirm/runs/*/draws.jsonl`. The ground truth cost
5,444 agent + user calls per run; the methods cost about 1,000. In all, about 43 A6000 GPU-hours (4 jobs × 2 GPUs,
21.5 job-hours).

**Verdict.**
- **Primary outcome: confirmed.** On runs with a ground-truth flip, replay with the looser accept hits the exact
  earliest flip in 48% of runs, against 15% for VinePPO-style K=4 at about the same number of calls. The paired
  difference is +33 points [+12, +56] (cluster bootstrap over tasks), and the lower bound is above 0.
- **Key secondary: not confirmed.** Against the 5-state smoothed K=4, the difference is +18 [-3, +42].
- So, by the pre-registered rule, the claim is that replay beats the VinePPO-style largest drop. It is not that
  replay beats the value-curve baselines in general.

**Ground truth.** 33 of 46 runs (72%) have an earliest flip, in 18 of 19 tasks; the pre-registration expected about
3 in 4. Flip steps spread from 2 to 30. 6 flips are at step 2, and 2 are at the run's last action (065-0, 085-1).

**Runs with a flip (33), exact hit of the earliest flip.**

| method | agent + user calls / run | exact | within 1 | within 2 |
|---|---|---|---|---|
| replay, looser accept (primary) | 996 | 48% [29, 68] | 55% [35, 74] | 64% [47, 79] |
| replay (pre-registered in the first run) | 996 | 42% [26, 61] | 45% [29, 63] | 64% [46, 79] |
| VinePPO-style K=4 (largest drop) | 1,057 | 15% [3, 30] | 39% [21, 58] | 64% [47, 79] |
| VinePPO-style K=4, 5-state smoothed | 1,057 | 30% [12, 52] | 48% [28, 69] | 73% [53, 91] |
| VinePPO-style K=2 | 525 | 9% [0, 23] | 30% [13, 48] | 52% [33, 69] |
| VinePPO-style K=1 | 262 | 12% [0, 27] | 30% [13, 49] | 39% [20, 59] |
| always step 1 / 2 / 3 | 0 | 0% / 18% / 12% | 18% / 30% / 33% | 30% / 33% / 36% |
| best fixed position (step 2, picked on the answers) | 0 | 18% [3, 36] | 30% [10, 53] | 33% [13, 55] |
| 16-draw ground-truth value curve, largest drop (diagnostic) | 4,217 | 42% [26, 60] | 64% [48, 78] | 67% [50, 81] |

Paired differences, all with a cluster bootstrap over tasks:

| comparison | exact | within 1 | within 2 |
|---|---|---|---|
| looser − K=4 (primary) | +33 [+12, +56] | +15 [0, +33] | 0 [-17, +20] |
| looser − smoothed K=4 (key secondary) | +18 [-3, +42] | +6 [-16, +29] | -9 [-31, +15] |
| replay − K=4 | +27 [+8, +47] | +6 [-11, +24] | 0 [-14, +16] |
| replay − smoothed K=4 | +12 [-7, +34] | -3 [-18, +14] | -9 [-29, +10] |
| looser − replay | +6 [-10, +23] | +9 [-6, +24] | 0 [-12, +12] |

**Secondary.**
- **Where the edge is.** Replay's advantage is in finding the exact step. Allowing a miss of 1–2 steps closes the gap:
  within 2 steps, the smoothed K=4 does best (73%).
- **No-flip runs.** On the 13 runs without a ground-truth flip, the looser accept still names a step on 6. Replay
  confirms a flip on 2.
- **Where the rescuing actions came from** (at the 33 flips): lookups only in 16, policy samples only in 8, both in
  9. The read-only lookups matter more here than in the first run.
- **Fixed positions and the expensive curve.** No fixed position comes close: the best, step 2 picked on the answers,
  scores 18%. The looser replay matches the 16-draw ground-truth curve (42% exact) at about a quarter of its calls.
- **Sensitivity (not pre-registered).** Leaving out the 2 runs where the deviation-2 rule applied, the primary is
  +32 [+9, +55] (31 runs) and the key secondary is +19 [-3, +45].

**Reading.**
- **The result replicates on fresh tasks.** At a rescue bar of 8 of 16 (an alternative that wins at least half the
  time), the exploratory result of the first run holds on 19 tasks that run never touched. Replay names the exact
  step about three times as often as the VinePPO-style largest drop at the same budget: 48% vs 15% here, and 44% vs
  17% expected.
- **It does not separate from the smoothed curve.** The point estimate favors replay by 18 points, but with 19
  tasks the interval includes 0.
- **The bar matters.** The pre-registered first run used the stricter bar of 12 of 16. At that bar only 8 runs had a
  flip, and no method separated from the others.
