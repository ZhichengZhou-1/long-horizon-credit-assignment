# ALFWorld ground truth on a weaker policy (mix30) — fixed before running

Written 2026-12-06, before any draw of this run was made.

**Question.** On ALFWorld, with a policy that fails often enough for decisive mistakes to exist, does replay
(trying alternative actions) find the step where a failed run became lost better than a drop in Monte Carlo state
values (VinePPO-style) or a fixed step position, at a similar rollout budget?

**Why this setup.** With the official GiGPO-7B policy (97% success) failed runs have no step after which they stay lost:
the value drifts around 0.5 and falls only as the 50-step limit nears, and a flip label at one state is not
reproducible (split halves of a 16-draw reference agree on at most 43% of earliest flips). A pilot with weaker
policies (results/alfworld_W_pilot) found such steps in 3 of 6 failed runs of mixed games (e.g. taking a tomato
instead of the apple), none in always-fail games (value about 0 from the first state).

**Policy.** mix30: per-tensor linear interpolation 0.7 Qwen2.5-7B-Instruct (revision a09a354) + 0.3
GiGPO-Qwen2.5-7B-Instruct-ALFWorld (revision 895c9fe), `credit/interpolate_weights.py`, bf16, a stand-in for a
mid-training checkpoint. verl-agent ALFWorld prompt (history 2), temperature 1.0, top_p 1, max 512 tokens, 50 steps.
Pilot: 57.5% success on 100 valid_seen games x 4 (24 always-fail, 40 mixed games). vLLM 0.8.5.post1 on RTX A5000 only.

**Sample (fixed).** `sample.json` in this folder, drawn by `credit/alfworld_formal.py sample` with seed 20261206
(sha256 c2db6550e8a1db5ebb9b2e966033794ba46c3b678ce0338f1b6e7ca546108fe9): 30 of the 37 mixed games (1-3 of 4
episodes failed), excluding the 3 mixed games whose value curves were looked at in the pilot (9, 45, 92); one failed
run per game, chosen at random. All 30 runs time out at 50 steps. Runs are not added, dropped or replaced.
Always-fail games are left out (no step can be blamed when the value is about 0 from the start; reported as a
limitation together with the pilot curves).

**Ground truth.** Steps are 1-based: step j is the logged action in state s_{j-1}. V(s) = policy success rate from s
(16 draws per state, phase `gtv`). Candidate steps: V(s_j) <= 0.25 and the mean of V(s_j) .. V(s_{j+4}) <= 0.25 (the
run stays lost; V(s_50) = 0). Scan the first 5 candidates in order; at s_{j-1} every other admissible action gets 4
draws, those with >= 2 wins get 12 more (phase `gta`); a flip needs one alternative with >= 12 of 16 wins. Earliest
flip = the first scanned candidate with a flip; runs without one have no flip. (The 4-draw screen misses an
alternative with true success 0.75 with probability 5%.)

**Methods (independent seeds).**
- Replay (two stages): its own value curve with 2 draws per state (phase `mv`, reps 0-1) and the same candidate rule;
  at each of its first 5 candidates, one draw per alternative; a winning alternative continues until 6 wins (accept)
  or 2 losses (reject); after an accepted alternative, fresh draws of the logged action's value V(s_j) until 6
  losses (accept) or 3 wins (reject). Blame = first candidate with both accepted; else its first candidate; else none.
- VinePPO-style: blame = largest drop V(s_{j-1}) - V(s_j) from the method value draws, K = 1, 2, 4 per state
  (reps 0..K-1 of phase `mv`), ties to the earliest step; also the 5-state smoothed drop at K = 4.
- Position: always step k; best single position picked on the answers (oracle upper bound).
- The 16-draw ground-truth value curve's own largest drop (diagnostic, not a method).

**Primary outcome.** Over runs with a ground-truth flip: exact hit of the earliest flip, replay vs VinePPO-style
K = 4, paired difference with a bootstrap 95% interval over runs (2000 resamples). Cost in policy calls per run.

**Secondary.** Hits within 1 and 2 steps; all VinePPO K; how often replay reports a flip on runs without a
ground-truth flip and vice versa; the ground-truth flip rate and position distribution; cost by phase.

**Reporting.** All 30 runs are run in one go and reported in this form whatever the result. The pilot is reported as
a pilot. Code: `credit/alfworld_formal.py`, `cluster/nexus/alfworld_weak.sbatch` (mode `formal`),
`analysis/alfworld_formal_report.py`.
