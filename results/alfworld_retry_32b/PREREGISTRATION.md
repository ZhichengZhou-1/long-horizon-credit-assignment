# ALFWorld with the 32B policy (format retry) — fixed before running

Written 2026-12-09, before the sample was drawn and before any draw of this run was made.

**Why.** This tests whether replay still localizes better than VinePPO-style at the same cost on ALFWorld when the
policy is a large model: untrained Qwen2.5-32B-Instruct-AWQ, the ALFWorld 32B cell of the model grid in
`results/matched_cost/PLAN.md`. It is the ALFWorld counterpart of `results/tau_retail_32b`. The ground truth, replay
and VinePPO-style rules are those of the mix30 run (`results/alfworld_mix30/PREREGISTRATION.md`); only the policy and
the sample change. The mix30 run at matched cost gave replay 24% vs VinePPO-style 14% exact, +10 [-14, +33], 21 runs
with a flip (`results/matched_cost/RESULTS.md`). The paper does not claim a trend across model sizes (decided with the
user 2026-12-09). The user asked on 2026-12-09 to run this after the tau-bench 32B run.

**Hypothesis.** On mixed-game failed runs of the 32B policy, replay finds the earliest flip exactly more often than
VinePPO-style at matched cost (largest one-step drop).

**Policy.** The 32B retry pilot (`alfworld-W/retry/32b/results`, job 8829113): 100 valid_seen games x 4, 61.5%
success; games 24 always-fail, 28 mixed, 48 always-win; 1.21 policy calls per step; 106 of 11,667 steps (0.9%) still
invalid after 5 attempts. Qwen2.5-32B-Instruct-AWQ (float16, 4k window), verl-agent ALFWorld prompt (history 2),
temperature 1.0, top_p 1, max 512 tokens, 50 steps; an output that does not parse to an admissible action is sampled
again with a new seed derived from the step's seed, up to 4 more times (`credit/alfworld_retry.py`, RETRIES = 4); if
every attempt fails the last one is kept. The ground truth and all methods use this policy. vLLM 0.8.5.post1, one RTX
A6000 per job.

**Sample (fixed).** `sample.json` in this folder, drawn by
`credit/alfworld_retry.py sample --n-mixed 28 --n-fail 0` (seed 20261206, the mix30 rule): all 28 mixed games
(1-3 of 4 episodes failed), one failed run per game chosen at random (sha256
4cb331754aaffae981aaa926a75a7fe86cfa7ea0c9f9a7fbe365dc0996360dbb, job 8832249; all 28 runs time out at 50 steps).
No game is excluded: no value curve of this
policy was looked at. Always-fail games are left out, as in mix30. Runs are not added, dropped or replaced.

**Ground truth (as mix30).** Steps are 1-based: step j is the logged action in state s_{j-1}. V(s) = policy success
rate from s (16 draws per state, phase `gtv`). Candidate steps: V(s_j) <= 0.25 and the mean of V(s_j) .. V(s_{j+4})
<= 0.25 (V of the final state of a failed run = 0). Scan the first 5 candidates in order; at s_{j-1} every other
admissible action gets 4 draws, those with >= 2 wins get 12 more (phase `gta`); a flip needs one alternative with
>= 12 of 16 wins. Earliest flip = the first scanned candidate with a flip; runs without one have no flip.

**Methods (independent seeds).**
- **Replay (as mix30):** its own value curve with 2 draws per state (phase `mv`, reps 0-1) and the same candidate
  rule; at each of its first 5 candidates, one draw per alternative; a winning alternative continues until 6 wins
  (accept) or 2 losses (reject); after an accepted alternative, fresh draws of the logged action's value V(s_j) until
  6 losses (accept) or 3 wins (reject). Blame = first candidate with both accepted; else its first candidate; else
  none. Cost B_r = its value draws (reps 0-1), alternative draws and check draws, in policy calls including retries.
- **VinePPO-style at matched cost (primary comparison):** per run, the method value draws in random passes over the
  states until B_r is spent (`results/matched_cost/PLAN.md`: pass order seeded by run key and pass, stop before the
  first draw that would exceed the budget, up to 10 passes, V of the final state = 0); blame = largest one-step drop,
  ties to the earliest step.
- Secondary: the same at matched cost with the 5-state smoothed drop; VinePPO-style at a fixed K = 1..4 draws per
  state.

**Primary outcome.** Runs with a ground-truth flip: exact hit of the earliest flip, replay minus VinePPO-style at
matched cost, paired, 95% interval from a bootstrap over runs (one run per game; 2000 resamples, seed 0). Confirmed if
the lower bound is above 0. With 28 runs and mix30's flip rate (21 of 30) about 20 runs are expected to have a flip,
so only a large difference can be confirmed.

**Key secondary.** The same against the smoothed drop at matched cost. The write-up says replay beats VinePPO-style at
matched cost only if the primary lower bound is above 0, and says separately whether it beats the smoothed one.

**Other secondary.** Hits within 1 and 2 steps; all methods' rates; flip rate and positions; cost per run (policy
steps and retries); draws per state VinePPO got and how many runs ran out of passes before the budget.

**Reporting.** All 28 runs are run and reported in this form whatever the result, alongside the mix30 run. Report
script `analysis/matched_cost_report.py alfworld DIR` (used on mix30, 2026-12-09). Code: `credit/alfworld_retry.py`
(wrapping `credit/alfworld_formal.py` and `credit/alfworld_topup.py`, both unchanged),
`cluster/nexus/alfworld_sizes.sbatch` mode `formal-topup-retry` (the formal run, then the extra method value passes up
to 10, in place), `SIZE=32b`, output `alfworld-W/retry/32b/formal`, 4 shards of 7 runs, queued after the tau-bench
32B jobs.

**Move to the scavenger partition (2026-12-10, before any draw).** The tron jobs 8832253-56 (queued after tau, never
started) were cancelled to free the shared account's tron GPUs and resubmitted to scavenger (preemptible, requeued on
preemption; runs resume from their saved draws): 8859287-90, `SHARD=0/4..3/4`, 1x RTX A6000 each, 3-day limit, no
longer waiting for tau (scavenger has no per-user GPU limit). Same code and settings; `alfworld_sizes.sbatch` now also
removes stale /tmp and /dev/shm stages left by this user's preempted jobs.

**Move to RTX A5000 (2026-12-11, before any draw).** The scavenger A6000 jobs 8859287-90 had not started (scheduler
estimate 12-20; A6000s rarely free on scavenger). They were cancelled and resubmitted on two RTX A5000s per shard, with
the 32B model split over both (vLLM `--tensor-parallel-size 2`, `TP=2` in `alfworld_sizes.sbatch`): 8871967-70,
`SHARD=0/4..3/4`, 52 GB host memory, 3-day limit. The policy weights, sampling settings, retry rule and seeds are
unchanged. The pilot that defined the sample ran on one A6000. Every formal draw (ground truth, replay, VinePPO-style
and top-up) runs on this A5000 setup.

**Added secondary analysis: decisive range (2026-12-11, before any draw of this run).** Added at the user's request:
a range-level view of where a failed run is decided, next to the earliest flip. It is secondary and descriptive. The
hypothesis, primary outcome, key secondary and the write-up rule above are unchanged, and the write-up does not use
this analysis to say replay beats VinePPO-style.
- *Definition (decisive range = collapse range).* From the ground-truth value curve (16 draws per state, phase gtv;
  V of the final state of a failed run = 0; step j is the logged action in s_{j-1}): W = ceil(T / 10) steps (5 for a
  50-step run); the range is the W consecutive steps a .. a+W-1 with the largest drop V(s_{a-1}) - V(s_{a+W-1}), ties
  to the earliest a. A run has a range only if that drop is at least 0.25; runs without one are counted and left out
  of this analysis.
- *Scoring.* A method hits the range when its blamed step (the blames above, unchanged) lies in it. Chance = W / T,
  a step drawn uniformly from 1 .. T.
- *Reported.* Every method's in-range rate over runs with a range, and over runs with a range and a ground-truth
  flip; replay minus VinePPO-style at matched cost (largest one-step drop), and minus the smoothed drop, paired, with
  the primary outcome's bootstrap over runs; chance; how many runs have a range, W and the drop; where the earliest
  flip lies relative to the range (inside, before, after). Sensitivity: W = ceil(T / 5) (10 steps). No directional
  hypothesis. Reported in full whatever it shows.
- *What was known when this was written.* The 7B results had been seen, including hits within 1 and 2 steps (mix30,
  replay minus VinePPO-style at matched cost: +10 exact, +10 within 1, +19 within 2), and mix30's value drops are
  spread out (largest single step 21% of a run's drop; 10-step segments 59%; `results/step_importance.txt`). No draw
  of this 32B run existed. W and the 0.25 minimum drop were chosen from the shapes of the 7B ground-truth curves only
  (range width; how many runs reach a 0.25 drop), not from any method's in-range hits. A first idea, the steps from
  the last state with V >= 0.5 to the first lost state, was dropped because in most 7B tau-bench runs no state before
  the run is lost reaches 0.5 (22 of 34, 24 of 46), so it could not be used in both environments. The same analysis
  on mix30 is reported as post hoc.
- *Code.* `analysis/range_report.py alfworld DIR` (sha256 92e989b088e2735b7e14cb70142e3bf9e4a13c4b357a25d74e57efd0982e7dae). It computes the blames as `matched_cost_report.py`
  does; checked by reproducing mix30's exact-hit rates (24% vs 14%) before it was run for in-range hits.

**Accidental cancel and resume (2026-12-12 23:42, mid-run, no result looked at).** Jobs 8871967-70 were cancelled
by mistake after about 30 h. 12 of the 28 runs had their label; 12 more had saved draws (every `draws.jsonl` line
complete); 4 had not started. They were resubmitted at 2026-12-13 00:04 with the same command, script
(`alfworld_sizes.sbatch` md5 703601da…) and settings (2x RTX A5000, `TP=2`, 4 CPUs, 52 GB, 3-day limit, nice 1000):
8902767-70, `SHARD=0/4..3/4`. `alfworld_formal.py run` skips runs that have a label and reuses saved draws by id, so
no draw is repeated or redrawn. Draws in flight at the cancel were lost and are drawn again from the same seed
specification.

**Preemptions and the finish (2026-12-14/15, no result looked at).** 8902767 and 8902769 completed. 8902768 and
8902770 were preempted on 12-14 at 15:46 (27 of 28 runs labelled by then). Their 3-day limit could not start before the
12-17 maintenance, so it was lowered to 36 h. Both requeued jobs then landed on vulcan33, whose /tmp was too full, and
exited at once (exit 3). They were resubmitted with the same command, a 36 h limit and vulcan33 excluded: 8951301
(shard 1) and 8951302 (shard 3), both completed (top-up done). Final data: 28/28 labelled, 51,590 draw lines, all
parse. Reports run on 2026-12-15 with the pre-registered scripts: `matched_cost.txt`, `range.txt`.
