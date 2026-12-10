# tau-bench retail with the 32B agent — fixed before running

Written 2026-12-09, before any draw of this run was made.

**Why.** This tests whether replay still localizes better than VinePPO-style at the same cost when the agent is a large
model: untrained Qwen2.5-32B-Instruct-AWQ, the 32B cell of the model grid in `results/matched_cost/PLAN.md`. The 7B
confirmation run (`tau-retail/confirm`, ground-truth bar 8 of 16) found replay with looser accept ahead of
VinePPO-style at matched cost: 48% vs 27% exact, +21 [+3, +38]. This run keeps that design and changes only the
agent and the sample. The paper does not claim a trend across model sizes (decided with the user 2026-12-09).

**Hypothesis.** On mixed-task failed runs of the 32B agent, with the ground-truth bar at 8 of 16, replay with looser
accept finds the earliest flip exactly more often than VinePPO-style at matched cost (largest one-step drop).

**Policy.** The 32B pilot (`tau-retail/pilot-32b`, job 8816994): 115 retail test tasks × 4, 40.2% success; tasks
35 always-fail, 66 mixed, 14 always-win; replay check 460/460. Agent Qwen2.5-32B-Instruct-AWQ (float16, hermes tool
parser, 32k window) and simulated user Qwen2.5-32B-Instruct-AWQ, each on its own RTX A6000; the sampling of the pilot
manifest. Everything else as in the 7B runs (tau-bench 59a200c, vLLM 0.8.5 V0 after the 48-request self-test).

**Sample (fixed).** `sample.json` here, written by `credit/tau_formal.py sample --n-mixed 40 --n-fail 0 --bar 8`
(sha256 c882f24034a449d17094ed151f5810006cec4285913193c9141cd7615bbd4bc1):
40 of the 66 mixed tasks drawn with seed 20261207, one failed pilot run per task (same rule as the first 7B run). No
always-fail tasks: neither 7B run found a flip on one, down to bar 8. Runs are not added, dropped or replaced. No
value curve of this pilot has been looked at.

**Ground truth (as in the 7B confirmation).** 16 value draws per state; candidate steps: V(s_j) <= 0.25 and the mean
of V(s_j) .. V(s_{j+4}) <= 0.25; scan the first 6 in order; candidates = distinct actions among 8 agent samples plus
read-only lookups, at most 20; every candidate gets 4 draws, those with >= 2 wins 12 more; a flip needs one candidate
with >= 8 of 16. Earliest flip = first scanned step with a flip. Context-window overflow (agent or user) scores the
draw as a loss; at j = T the logged-action check counts 6 losses without drawing (both rules from the confirmation's
deviations).

**Methods.**
- **Replay, looser accept (primary method):** its own 2-draw value curve (method value passes 0–1), the same candidate
  rule, its first 6 candidate steps; one draw per candidate, a winning candidate continues until 6 wins or 2 losses.
  Blame = first scanned step where some candidate won >= 3 of its draws before its 2nd loss; else its first candidate
  step; else none. Cost = its value draws, candidate draws, check draws and 8 proposal calls per scanned step (agent +
  user calls).
- **VinePPO-style at matched cost (primary comparison):** per run, the method value draws in random passes over the
  states until replay's cost on that run is spent (`results/matched_cost/PLAN.md`: pass order seeded by run key and
  pass, stop before the first draw that would exceed the budget, up to 10 passes, V(s_T) = 0); blame = largest
  one-step drop, ties to the earliest step.
- Secondary: the same at matched cost with the 5-state smoothed drop; VinePPO-style at a fixed K = 1..4 draws per
  state; replay as pre-registered in the first 7B run (6 wins, then the logged-action check).

**Primary outcome.** Runs with a ground-truth flip: exact hit of the earliest flip, replay (looser accept) minus
VinePPO-style at matched cost, paired, 95% interval from a cluster bootstrap over tasks (2000 resamples, seed 0).
Confirmed if the lower bound is above 0.

**Key secondary.** The same against the smoothed drop at matched cost. The write-up says replay beats VinePPO-style at
matched cost only if the primary lower bound is above 0, and says separately whether it beats the smoothed one.

**Other secondary.** Hits within 1 and 2 steps; all methods' rates; flip rate and positions; cost per run; draws per
state VinePPO got and how many runs ran out of passes before the budget.

**Reporting.** All 40 runs are run and reported in this form whatever the result, alongside the 7B runs. Report
script `analysis/matched_cost_report.py tau DIR --looser` (used on the 7B runs, 2026-12-09). Code:
`credit/tau_formal.py`, `credit/tau_retail.py`, `cluster/nexus/tau_retail.sbatch` mode `formal-topup` (the formal run,
then the extra method value passes up to 10), `FORMAL_OUT=formal-32b`, two shards.

**Deviation (2026-12-09, before any result was looked at).** The first submission (8829410/8829411) left out
`PREFIX_CACHE=1`, so both vLLM servers ran without prefix caching, unlike the 7B runs and the 32B pilot, and about 3x
slower. It was cancelled after 111 saved draws (all method value draws, phase mv; 0 context overflows) and resubmitted
with prefix caching on (8831180/8831186, after two tries on tron03 stopped at the /tmp check). The 111 draws are kept:
same models, sampling settings and per-draw seeds; prefix caching only reuses the cache of identical prompt prefixes.
