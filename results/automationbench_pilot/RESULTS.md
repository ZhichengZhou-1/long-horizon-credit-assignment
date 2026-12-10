# AutomationBench pilot — results (2026-12-08)

**Question.** Can AutomationBench (Zapier, arXiv 2604.18934; public set, repo commit 4a8e106) serve as an environment
for the step-localization study with agents we can run on nexus? The study needs runs that sometimes succeed, and
failed runs where changing one step lets the agent finish.

**Setup.**
- Agents: Qwen2.5-7B-Instruct (bf16) and Qwen2.5-32B-Instruct-AWQ. Each runs on one RTX A6000, served by vLLM with
  the flags of the tau-bench agent and Qwen's own sampling (T 0.7, top_p 0.8, top_k 20, repetition penalty 1.05),
  with up to 2,048 tokens per reply.
- Runner: Zapier's `auto-bench`, `limited_zapier` toolset (each task's own tools given directly; the easiest of the
  three toolsets in the paper), at most 50 steps, 1 run per task.
- Tasks: a seeded random sample (seed 0) of 20 tasks from each of the 6 scored domains (120 tasks), plus 20 tasks
  from the unscored `simple` domain as a check that the harness works. The sample is in `sample.json` and
  `tasks.txt`.
- Code: `credit/automationbench_sample.py`, `cluster/nexus/automationbench_pilot.sbatch`,
  `analysis/automationbench_pilot_report.py`. Full numbers: `report.txt`. Transcripts (22 MB):
  `~/lhca-bench-data/automationbench_pilot/`. Cost: 1 job, 2 GPUs, 65 min.

**Results.**

| | 7B | 32B-AWQ |
|---|---|---|
| scored tasks passed (all assertions) | 0 of 120 | 2 of 120 (both operations) |
| mean share of assertions met (partial credit) | 11% | 19% |
| scored runs with partial credit >= 0.5 / >= 0.8 | 6 / 2 | 22 / 5 |
| `simple` tasks passed | 12 of 20 | 17 of 20 |
| steps per scored run: mean, 90th percentile | 5.1, 8 | 4.7, 9 |
| scored runs the agent ended itself (reply without a tool call) | 118 of 120 | 120 of 120 |
| API errors, context overflows, empty replies | 0 | 0 |

**Reading.**
- **The harness works.** The models call tools correctly, including several calls at once. The 32B passes 17 of 20
  simple tasks. No request failed.
- **The scored tasks are out of reach.** The 7B passed none and the 32B passed 2 of 120. With success this rare,
  almost every task is always-fail, so there are no mixed tasks and no failed runs a single changed step could
  rescue. Binary success gives no ground truth here. The paper's frontier models are also low on the harder private
  set (1.5–10%).
- **The runs are short, not long-horizon.** The agents stop on their own after about 5 steps (frontier models in
  the paper take 13–22), reporting the job done when it is not. This is the "false confidence" failure the paper
  describes. The decisive mistake is then nearly always the final reply that stops early, which a localization
  method does not need to find.
- **Recommendation.** Do not use AutomationBench for the localization study with these agents. A partial-credit
  ground truth would need a new definition and its own pre-registration, and the short runs would still make it a
  poor long-horizon test. Keep tau-bench retail as the third environment.
