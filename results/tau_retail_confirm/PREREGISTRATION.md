# tau-bench retail confirmation at a 50% rescue bar — fixed before running

Written 2026-12-07, before any draw of this run was made.

**Why.** The pre-registered first run (`results/tau_retail_formal`) found a decisive step in only 8 of 24 mixed-task
runs, because a rescued state rarely reaches 12 of 16 wins with this agent and simulated user. An exploratory
re-analysis of its saved draws (`results/tau_retail_formal/exploratory_relaxed_bar.txt`, written after seeing the
results) lowered the bar to 8 of 16 and found a decisive step in 18 of 24 mixed runs; there a replay variant that
accepts a candidate after 3 wins before its 2nd loss ("looser accept") found the earliest flip exactly in 44% of runs,
VinePPO-style K=4 in 17% (+28 points [+11, +50]) and the 5-state smoothed K=4 in 22% (+22 [+6, +44]). That bar and
that variant were chosen after seeing the data. This run tests them on runs not used before.

**Hypothesis.** On new mixed-task runs, with the ground-truth bar at 8 of 16, replay with looser accept finds the
earliest flip exactly more often than VinePPO-style K=4 (largest one-step drop).

**Sample (fixed, no randomness).** `sample.json` here, written by `credit/tau_formal.py sample-confirm --bar 8`
(sha256 008edb32badb0a869ed68170f5e3b3523ff8ce921301d5330575ba8dbed2c4d0): every failed pilot run of the 19 mixed
tasks (1-3 of 4 pilot episodes failed) that neither the pilot value curves (8 tasks) nor the first formal run (34
tasks) used: tasks 5, 7, 17, 25, 33, 42, 43, 44, 47, 53, 59, 61, 65, 67, 70, 75, 78, 80, 85; 46 runs. Runs are not
added, dropped or replaced. No always-fail tasks (the first run found no flips there, down to bar 8).

**Setup, candidates, draws: unchanged** from `results/tau_retail_formal/PREREGISTRATION.md` (tau-bench 59a200c, retail
test tasks, agent Qwen2.5-7B-Instruct, simulated user Qwen2.5-32B-Instruct-AWQ, generation-config sampling, vLLM 0.8.5
V0 after the 48-request self-test, RTX A6000 only; candidates = distinct actions among 8 agent samples plus read-only
lookups, at most 20; a continuation that outgrows the agent's context window ends with reward 0). Same code
(`credit/tau_formal.py run`); its seeds depend on the run, so all draws are new.

**Ground truth: the first run's, with one change, the bar.** 16 value draws per state; candidate steps: V(s_j) <= 0.25
and the mean of V(s_j) .. V(s_{j+4}) <= 0.25; scan the first 6 in order; at s_{j-1} every candidate gets 4 draws, those
with >= 2 wins 12 more; a flip needs one candidate with **>= 8** of 16 (was 12). Earliest flip = first scanned step
with a flip.

**Methods (the first run's draws and rules).**
- **Replay, looser accept (primary method):** replay's own 2-draw value curve, the same candidate rule, its first 6
  candidate steps; one draw per candidate, a winning candidate continues until 6 wins or 2 losses. Blame = first
  scanned step where some candidate won >= 3 of its draws before its 2nd loss; else its first candidate step; else none.
- Replay as pre-registered in the first run (accept at 6 wins, then the logged-action check), from the same draws.
- VinePPO-style: largest drop of the method value curve at K = 1, 2, 4 draws per state (ties to the earliest step);
  5-state smoothed drop at K = 4.
- Fixed positions: always step 1, 2, 3; best single position picked on the answers (oracle).

**Primary outcome.** Runs with a ground-truth flip: exact hit of the earliest flip, replay with looser accept minus
VinePPO-style K=4, paired, 95% interval from a cluster bootstrap over tasks (all runs of a task resampled together;
2000 resamples, seed 0). Confirmed if the interval's lower bound is above 0. Expected from the exploratory analysis:
about 3 in 4 runs with a flip, 44% vs 17%.

**Key secondary.** The same against the smoothed K=4. The write-up says replay beats the value-curve baselines only if
both lower bounds are above 0; otherwise it says which one it beats.

**Other secondary.** Hits within 1 and 2 steps; pre-registered replay vs both baselines; all methods' rates; steps
claimed on runs without a flip; flip rate and positions; where the rescuing candidates came from; cost in agent + user
calls per run.

**Reporting.** All 46 runs are run and reported in this form whatever the result. Report script
`analysis/tau_confirm_report.py` (checked on the first run's draws, where it reproduces the exploratory numbers at bar
12). Code: `credit/tau_formal.py`, `credit/tau_retail.py`, `cluster/nexus/tau_retail.sbatch` (mode `formal`,
`FORMAL_OUT=confirm`).

## Deviation (2026-12-07 18:35, during the run, before any run had finished)

Run 025-1 stopped in its ground-truth value draws: the simulated user's conversation grew past the user server's
16,384-token window (16,510 prompt tokens + 512 for the answer). The rule written for the first run (a continuation
the agent's window can no longer hold ends with reward 0, as tau-bench's run.py scores any exception) covered only
the agent's window. It now covers the user's as well, including a candidate reply the user can no longer answer; such
draws are marked `context_overflow: "user"` (the agent's stay `true`). The first run had no such draw: it would have
stopped that run, and all 34 finished. Shards 0 and 1 were already running the old code, so a run they stop this way
is resumed later from its saved draws with the new code; draws saved before the stop are unchanged. No label existed
when this was written. The report counts these draws by phase and by whose window overflowed.

## Deviation 2 (2026-12-07 22:55, during the run; 22 runs had finished, none of their labels had been looked at)

Run 085-1 stopped in the replay scan. The scan reached the last candidate step, j = T (the state after the run's
final action), found an accepted alternative there, and then tried to draw V(s_T) for the logged-action check. The
episode is over at s_T, so that state cannot be restored as a live one. The value of s_T for a failed run is 0 by
definition (it is already the last entry of every value curve), so the check now counts 6 losses there without
drawing: the logged action is accepted as losing, and the label marks the check `terminal`. Runs that end at the step
limit instead of ending themselves already gave 6 losses there through draws, so the rule is unchanged for them. No
run of the first experiment met this case (checked in its labels). 085-1 is resumed from its saved draws with this code.
