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

**Job layout (2026-12-10, no change to the method).** Shard 1 ran at about two thirds of shard 0's speed (longer
runs) and would have passed the 2-day limit, so it was cancelled after 19.5 h (2 of its 20 runs labelled) and its runs
were split over two jobs with `--only`: 8850585 (16 runs, started at once) and 8850586 (063-0, 112-0, 042-3, 055-1,
starting when shard 0 ends). Saved draws are kept; the runs resume from them.


**Move to the scavenger partition (2026-12-10 19:36, no change to the method).** The four tron GPUs these jobs held are
the per-user limit of an account shared with others, so all tau and ALFWorld 32B jobs were cancelled (8831180 after
28.5 h, 8850585 after 8.9 h, 8850586 not started). At that point 21 of 40 runs were labelled and 11,768 draws saved;
every draws.jsonl line parsed (no line cut by the cancel). The rest was resubmitted to scavenger (preemptible, requeued
on preemption, same RTX A6000 GPUs, same code and settings incl. `PREFIX_CACHE=1`), 3 jobs with `--only`: 8859284
(shard 0, all 20), 8859285 (shard 1: 023-1, 059-0, 042-3, 055-1, 063-0, 067-0, 001-3, 008-0, 013-1), 8859286 (shard 1:
045-0, 049-2, 080-2, 083-3, 087-3, 095-0, 107-3, 112-0, 021-0, 031-0, 035-1). Runs resume from their saved draws.

**Move to RTX A5000 (2026-12-11, before any result was looked at).** On scavenger the A6000 jobs (8859284-86) did not
start in 16 h, and the scheduler expected them to start on 12-19. No scavenger job was running on any A6000, and most
scavenger A6000 jobs that did start in the previous two days were preempted within two hours. They were cancelled and
resubmitted on RTX A5000s (24 GB), each 32B model split over two of them (vLLM `--tensor-parallel-size 2`, `TP=2` in
`tau_retail.sbatch`; 4 GPUs per job): 8871964 (shard 0, all 20), 8871965 and 8871966 (shard 1, the same `--only`
groups as above). Same weights, sampling settings, per-draw seeds and code. Splitting a model over two GPUs changes the
order of floating-point sums, so a draw can differ from what an A6000 would have given. Draws are still from the same
policy and simulated user. One more draw was saved while the cancelled 8850585 shut down: 11,769 draws (not 11,768),
all made on A6000. `formal-32b/hardware_cut.json` records each run's line count and file hash at the switch (lines
after that count come from A5000). The report states how many draws came from each GPU type and, as a descriptive
check only, the win rate of the value draws (ground truth and method) on each.

**Added secondary analysis: decisive range (2026-12-11, before any 32B result was looked at).** Added at the user's
request: a range-level view of where a failed run is decided, next to the earliest flip. It is secondary and
descriptive. The hypothesis, primary outcome, key secondary and the write-up rule above are unchanged, and the
write-up does not use this analysis to say replay beats VinePPO-style.
- *Definition (decisive range = collapse range).* From the ground-truth value curve (16 draws per state, phase gtv;
  V(s_T) = 0; step j is the logged action in s_{j-1}): W = ceil(T / 10) steps; the range is the W consecutive steps
  a .. a+W-1 with the largest drop V(s_{a-1}) - V(s_{a+W-1}), ties to the earliest a. A run has a range only if that
  drop is at least 0.25; runs without one are counted and left out of this analysis.
- *Scoring.* A method hits the range when its blamed step (the blames above, unchanged) lies in it. Chance = W / T,
  a step drawn uniformly from 1 .. T.
- *Reported.* Every method's in-range rate over runs with a range, and over runs with a range and a ground-truth
  flip; replay with looser accept minus VinePPO-style at matched cost (largest one-step drop), and minus the smoothed
  drop, paired, with the primary outcome's cluster bootstrap over tasks; chance; how many runs have a range, W and the
  drop; where the earliest flip lies relative to the range (inside, before, after). Sensitivity: W = ceil(T / 5). No
  directional hypothesis. Reported in full whatever it shows.
- *What was known when this was written.* The 7B results had been seen, including hits within 1 and 2 steps (7B
  confirmation, replay minus VinePPO-style at matched cost: +21 exact, +9 within 1, -6 within 2). No 32B result had
  been looked at: only checks that the saved draws parse and which runs are labelled. W and the 0.25 minimum drop were
  chosen from the shapes of the 7B ground-truth curves only (range width; how many runs reach a 0.25 drop), not from
  any method's in-range hits. A first idea, the steps from the last state with V >= 0.5 to the first lost state, was
  dropped because in most 7B runs no state before the run is lost reaches 0.5 (22 of 34 formal, 24 of 46
  confirmation). The same analysis on the 7B cells is reported as post hoc.
- *Code.* `analysis/range_report.py tau DIR --looser` (sha256 92e989b088e2735b7e14cb70142e3bf9e4a13c4b357a25d74e57efd0982e7dae). It computes the blames as
  `matched_cost_report.py` does; checked by reproducing the 7B exact-hit rates (formal 25% vs 12%, confirmation 48%
  vs 27%) before it was run for in-range hits.
