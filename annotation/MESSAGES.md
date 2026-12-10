# 可以直接复制的几段话（2026-12-01，已按“遮住结果”更新；2026-12-07 改为三名标注者）

只有第 1、2 段发给标注者，每人单独发，不要拉群。方括号里换成实际的链接和日期。

## 1. 发给标注者的邀请（中文）

```text
你好！想请你帮我一个研究项目做人工标注，大约 3–5 小时，可以分几次做完。

这是做什么的：我们在研究，一个 AI agent 做多步任务失败时，怎么找出真正导致失败的那一步。数据来自一个模拟购物网站（WebShop）：一个大语言模型 agent 按购物目标去搜索、点商品、选颜色尺码、下单。你会看到 50 条这样的完整记录，包括每一步它看到的网页、它写的推理和它做的动作。页面上不显示它最后成没成功，需要你看完自己判断。每条请你先判断它成功还是失败，再判断它最早在哪一步犯了“决定性错误”，也就是只要把这一步换个做法，它就很可能成功；你认为它成功了，或者找不出这样的单独一步，就标 NONE。你和另外两位标注者的结果会作为人工参考答案，和几种自动方法的结果做比较，写进论文。

怎么做：打开 [链接 / 附件 zip 解压后的 index.html]，先把页面上的标注说明读完（中英文都有），再按说明填表格模板 labels_template.csv，每条轨迹一行：你判断的成败（success / failure / unsure）、步号或 NONE、信心 1–3、一两句备注。填完把 CSV 发回给我就行。

几点请求：
1. 请独立完成。交表之前不要和任何人讨论这些轨迹，包括其他标注者。
2. 不要看我们项目仓库里的结果、报告或论文草稿，也不要用 ChatGPT 之类的 AI 工具帮忙判断。
3. 完全按你自己的判断来，不用猜我们希望得到什么答案。
4. 希望在 [日期] 之前发回。页面打不开或显示有问题，随时找我。

非常感谢！
```

## 1b. 发给标注者的邀请（英文）

```text
Hi! Could you help with some annotation for a research project? It takes about 3–5 hours and can be split over several sittings.

What it is for: we study how to find the step that actually caused an AI agent to fail at a multi-step task. The data come from WebShop, a simulated shopping website, where a language-model agent searches, opens products, picks options such as size and color, and buys something for a given shopping goal. You will see 50 complete runs: for every step, the page the agent saw, its reasoning and its action. The pages do not say whether a run succeeded; you judge that yourself after reading it. For each run, please first judge whether it succeeded, then mark the earliest step that was its "decisive error", meaning that changing only that step would very likely have led to success, or NONE if you think the run succeeded or no single step like that exists. Your labels and those of two other annotators will serve as a human reference that we compare with several automatic methods in a paper.

How: open [link / index.html in the attached zip], read the instructions there first, then fill in the label template labels_template.csv as described, one row per run (your outcome judgment success / failure / unsure, the step number or NONE, confidence 1–3, a sentence or two of notes). Send the CSV back to me when you are done.

Please:
1. Work independently: do not discuss these runs with anyone, including the other annotators, until you have sent me your file.
2. Do not look at our project repository's results, reports or paper drafts, and do not use AI tools such as ChatGPT to decide.
3. Go by your own judgment; there is no answer we are hoping for.
4. If possible, send it back by [date]. Tell me any time if a page does not open or looks broken.

Thank you very much!
```

## 2. 简短版（按你原来的写法改的）

```text
一共 50 条轨迹，是从我们 benchmark 用的 WebShop 运行记录里抽的，顺序已经打乱。页面上不显示每条最后成没成功，需要你看完自己判断。

打开 index.html（解压后最外层那个，或者我发的链接），先把上面的标注说明读完，再点编号一条条看。每条在表格 labels_template.csv 里填一行：
- judged_outcome：你判断它成功还是失败，填 success / failure / unsure
- decisive_step：最早的“决定性错误”是第几步，就是只把这一步换成别的动作，后面就很可能成功的那一步；你判断它成功了，或者找不出这样单独的一步，就填 NONE
- confidence：1–3，越大越确定
- notes：一两句理由，比如这一步应该换成什么动作

请自己独立标，交表之前别和别人讨论，也别看 repo 里的 results/。标完把 CSV 发我就行。
```

## 3. 标注者问“轨迹是怎么选的”时

```text
这些轨迹是按事先定好的规则，从 agent 在几百个购物任务上的运行记录里随机抽出来的，顺序也打乱了，编号和原来的任务编号无关。具体规则等你标完再告诉你，现在说可能会影响你的判断。
```

## 4. 给不参与标注的队友（标注者交表之前别给标注者看）

```text
人工标注用的 50 条轨迹是这样选的：

1. 来源：都来自 GiGPO-7B（温度 1.0）在 WebShop 600 个购物目标上的运行记录。replay 实验里，每个有失败的目标取了一条失败轨迹，去掉不可能拿满分的目标（商品库里没有完全符合的商品）后，一共 123 条失败轨迹，另有 8 条成功轨迹做对照。

2. 核心 40 条：reeval_all 抽到的 40 条失败轨迹全部放进来。这 40 条的每一步、每个候选动作都用新种子重测过（每个 16 次），所以它们的参考答案（GT_all，即哪一步换个动作就能救回来）不依赖第一遍 replay，拿人工标注跟它比最有说服力。
   当时是分层抽的：在 GT_3（第一遍之后只重测原动作和第一遍挑出的候选）下，有 flip 的 102 条里抽 30 条，没有 flip 的 21 条里抽 10 条。flip 指的是：原动作成功率不超过 25%，而某个替代动作成功率至少 75%。没有 flip 的这层故意多抽，是为了有足够多“找不出单独错误步”的失败轨迹，看人会不会硬标出一步。算一致率时再按层加权回 123 条。

3. 成功对照 5 条：从 8 条成功轨迹里随机抽 5 条。页面上不显示结果，所以它们用来检验标注者能不能看出成功、会不会在成功的轨迹上硬找错误。

4. 额外失败 5 条：从 reeval_all 没有全量重测的 83 条失败轨迹里随机抽 5 条（它们在 benchmark 第一遍里用过）。它们只有 GT_3，主要用来多算一些三名标注者之间、以及方法和人之间的一致性。

5. 抽样和打乱顺序都用固定种子 20261129，编号 T01–T50 和原始任务编号无关，总共 443 步。

标注者能看到：购物目标、每一步 agent 看到的页面、它的推理和动作。页面是在 WebShop 里按日志动作重放恢复的，每一步都和日志里的 prompt 哈希核对过，全部一致。
标注者看不到：得分和成败（他们自己判断，填在 judged_outcome 列）、任务编号、replay 结果、任何方法的打分。

T 编号对应哪条原始轨迹，记在 repo 的 annotation/private/key.csv，没有放进发给标注者的材料。标完之后的分析计划在 annotation/ANALYSIS_PLAN.md。
```

## 5. 论文或给审稿人的回复（英文）

“all-candidate re-estimate” 指 GT_all，“three-candidate re-estimate” 指 GT_3（reeval16），换成论文里用的名称。

```text
Three annotators independently labeled 50 trajectories. The set consists of (i) all 40 failed runs of the all-candidate re-estimate (30 drawn from the 102 failed runs with a flip step under the three-candidate re-estimate and 10 from the 21 without one), whose ground truth does not depend on the first replay pass; (ii) 5 of the 8 successful control runs; and (iii) 5 failed runs drawn uniformly from the 83 failed runs outside that sample. All draws used a fixed seed; the 50 runs were then shuffled and given anonymous IDs. At each step, annotators saw the shopping goal, the page the agent saw (recovered by replaying the logged action prefix and checked against the logged prompt hash at all 443 steps), and the agent's reasoning and action. They did not see the final score or whether the run succeeded, nor any run identifiers or replay or method output. For each run they first judged whether it succeeded (success, failure or unsure), then marked the earliest step at which the agent's action made success unlikely and a single alternative available at that step would very likely have led to success, or NONE for runs judged successful and for failed runs without such a step, with a confidence from 1 to 3. A run's human label is the label chosen by at least two of the three annotators; a run on which all three differ has no human label and counts as a disagreement. We also report each annotator separately and measure inter-annotator agreement with Fleiss' κ. Agreement on the 40 re-estimated runs is reweighted to all 123 failed runs by stratum.
```
