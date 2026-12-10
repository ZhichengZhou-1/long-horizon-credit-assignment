# tau-bench retail ground truth (second environment) — fixed before running

Written 2026-12-06, before any draw of this run was made.

**Question.** In a tool-using customer-service task with a simulated user, does replay (trying alternative actions)
find the step where a failed run became lost better than a drop in Monte Carlo state values (VinePPO-style) or a fixed
step position, at a similar rollout budget? Separately for tasks the policy sometimes solves and tasks it never solves.

**Why tau-bench.** ALFWorld goes into the limitations: there failed runs slide to a loss over many steps and a single
decisive step is only loosely defined. In tau-bench retail, failures mostly follow consequential actions (database
writes, transfers to a human), and a pilot (results/tau_retail_pilot) found mixed-task runs that lose most of their
success within 2-4 steps. The simulated user is an LLM, so the environment is not deterministic: the database is
restored exactly by replaying logged actions and logged user replies (460 of 460 pilot episodes matched), and every
continuation samples the user afresh.

**Setup (unchanged from the pilot).** tau-bench 59a200c, retail test tasks, tool-calling agent prompt (wiki as system
prompt, first tool call per message, at most 30 agent steps). Agent Qwen2.5-7B-Instruct (a09a354); simulated user
Qwen2.5-32B-Instruct-AWQ (5c7cb76), tau-bench's LLM user prompt; both with the models' generation config (temperature
0.7, top_p 0.8, top_k 20, repetition penalty 1.05). vLLM 0.8.5 V0 engine, eager mode, cascade attention off, prefix
caching on, after a 48-request self-test; RTX A6000 only. Pilot success 20.2% (115 tasks x 4).

**Sample (fixed).** `sample.json` here, drawn by `credit/tau_formal.py sample` with seed 20261207 (sha256
5f017bed5a57dcefefc811668d2c1f37f5b9265b18c5f8bb2a3b849d6b430da9). Tasks whose value curves were looked at in the
pilot (8) are excluded. 24 of the 43 remaining mixed tasks (1-3 of 4 pilot episodes failed) and 10 of the 61
always-fail tasks, one failed pilot run each, chosen at random. Runs are not added, dropped or replaced.

**Candidates** at a state, generated once and shared by the ground truth and the methods: distinct actions among 8
agent samples at that state (at most 2 plain replies), minus the logged action; plus read-only lookups of order, user
and product ids already in the conversation but not yet looked up; at most 20, policy samples first.

**Ground truth.** Steps are 1-based (step j: the logged action in s_{j-1}). V(s) = success rate from s with the agent
and the user sampled afresh (16 draws per state, phase `gtv`). Candidate steps: V(s_j) <= 0.25 and the mean of
V(s_j) .. V(s_{j+4}) <= 0.25. Scan the first 6 candidate steps in order; at s_{j-1} every candidate gets 4 draws,
those with >= 2 wins 12 more (phase `gta`); a flip needs one candidate with >= 12 of 16. Earliest flip = first scanned
step with a flip; otherwise no flip.

**Methods (independent seeds).**
- Replay (two stages): its own value curve with 2 draws per state (phase `mv`, reps 0-1), the same candidate rule; at
  each of its first 6 candidate steps one draw per candidate; a winning candidate continues until 6 wins (accept) or 2
  losses (reject); then fresh draws of V(s_j) until 6 losses (accept) or 3 wins (reject). Blame = first step with
  both accepted; else its first candidate step; else none.
- VinePPO-style: largest drop V(s_{j-1}) - V(s_j) from the method value draws, K = 1, 2, 4 per state (ties to the
  earliest step), and the 5-state smoothed drop at K = 4.
- Fixed positions: always step k; best single position picked on the answers (oracle).

**Primary outcome.** Mixed stratum, runs with a ground-truth flip: exact hit of the earliest flip, replay minus
VinePPO-style K = 4, paired bootstrap 95% interval over runs (2000 resamples). Cost in agent + user calls per run.

**Secondary.** The same for the always-fail stratum and for both pooled; hits within 1 and 2 steps; flips claimed by
replay on runs without a ground-truth flip; where the rescuing candidates at ground-truth flips came from (policy
samples, lookups); flip rates and positions.

**Reporting.** All 34 runs are run in one go and reported in this form whatever the result. Code:
`credit/tau_formal.py`, `credit/tau_retail.py`, `cluster/nexus/tau_retail.sbatch` (mode `formal`), report script
`analysis/tau_formal_report.py`.

## Deviation (2026-12-07, during the run)

One continuation of run 002-3 (ground-truth value draws) grew past the agent server's 32,768-token context window
(33,097 prompt tokens + 1,024 for the answer); vLLM refused it and the run stopped. Fix: a continuation whose next
agent call no longer fits ends there with reward 0, as tau-bench's own runner scores any exception (run.py), and the
draw is marked `context_overflow`. The rule applies to every draw of every phase. Runs finished before the fix (13)
cannot contain such a draw, because any such draw would have stopped them; their draws are unchanged. 002-3 is
resumed from its saved draws. The report states how many draws ended this way.
