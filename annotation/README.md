# 人工标注材料包（盲标）— 组织者用

审稿人要求的人工标注：50 条 WebShop 轨迹，3 名标注者独立标出“决定性错误”步。本文件只给组织者看。

## 目录

| 路径 | 内容 | 给标注者？ |
|---|---|---|
| `blind/` | `index.html`（中英文说明 + 轨迹列表）、`trajectories/T01.html … T50.html`、`labels_template.csv`、`INSTRUCTIONS_zh.md`、`INSTRUCTIONS_en.md` | **只发这个文件夹**，已打包成 `webshop_annotation.zip` |
| `webshop_annotation.zip` | `blind/` 的 54 个文件，解压后是 `webshop_annotation/` 文件夹 | 发这个 zip |
| `private/` | `key.csv`（匿名编号 → idx, k, 组别, 步数, 得分）、`selection.json`（种子和规则）、`pool.json`、`restored.jsonl`（恢复出的页面，含 idx/k）、`restore.log`、`spotcheck.log` | 不发；已写进 `annotation/.gitignore`，不会被误 commit |
| `build/` | 生成和核对脚本（不含结论，但没必要发） | 不发 |
| `ANALYSIS_PLAN.md` | 标完以后的分析计划 | 不发 |
| `MESSAGES.md` | 可以直接复制的几段话：发给标注者的邀请、被问到怎么选轨迹时的回答、给不参与标注的队友的说明、论文里的方法段落 | 只有邀请那段发给标注者 |
| `webshop_annotation/` | zip 解压出来的副本，内容与 `blind/` 相同 | 不用单独发 |

**2026-12-01 起遮住了结果**（用户要求）：轨迹页和网页版都不再显示每条轨迹的得分、成败和“第几步购买”。标注者看完全部步骤后，自己在 `judged_outcome` 列填 success / failure / unsure，判断为 success 的填 NONE。在这之前发出去的 zip 或网页版显示了结果，要重新发。

**2026-12-07 起按三名标注者分析**：实际有三名标注者，`ANALYSIS_PLAN.md` 已改成三人版（多数票）。发给标注者的说明（`blind/` 里的 `index.html`、`INSTRUCTIONS_zh.md`、`INSTRUCTIONS_en.md`；zip 和网页版内容相同）写的是“两位标注者 / 另一位标注者”。材料已经发出，没有改，这句话不影响标注规则。

对照表备份在 Zaratan：`/scratch/zt1/project/cmsc848n/user/zzhou121/credit/lhca-runs/annotation_restore/key.csv`（md5 与本地相同）。

## 选了哪 50 条

2026-11-29 用户确认按下面的配法（40 + 5 成功 + 5 额外失败）定稿。

- 核心 40 条：reeval_all 抽样的全部失败轨迹（`sample.json` 里的 `picked.flip` 30 条 + `picked.noflip` 10 条），它们有 GT_all。
- 成功对照 5 条：从 `picked.success` 的 8 条里随机抽 5 条。页面不显示结果，所以它们检验两件事：标注者能不能看出这条成功了，以及会不会在成功的轨迹上硬找错误。失败但找不出单步错误的情况，看 10 条 noflip。
- 额外失败 5 条：从 reeval_all 没抽到的 83 条失败轨迹（可解目标）里随机抽 5 条，只有 GT_3。这次抽到的 5 条在 GT_3 下都有 flip。
- 抽样和打乱都用 `random.Random(20261129)`，规则写在 `private/selection.json`。共 443 步。
- 轨迹页上只有：购物目标、每一步 agent 看到的页面（全文，没截短；最长约 1,800 字符）、agent 的推理和动作。不显示得分和成败，最后一个动作之后的页面（购买确认页）也不显示。没有 idx/k，也没有任何 replay 或方法的输出。
- 标注表的列：`anon_id, judged_outcome, decisive_step, confidence, notes`。步号从 1 开始；分析时 `t = decisive_step − 1`。

## 页面是怎么恢复的、核对结果

- `episodes.jsonl` 里每步只存了页面哈希。`build/restore_pages.py` 在 Zaratan 登录节点上（只用 CPU，WebShop 环境，不调 LLM）按日志动作重放，记录每步之前的页面和可点击项，并逐步核对：重建的 agent prompt 的哈希等于日志里的 `prompt_sha`、执行后的页面哈希等于日志里的 `obs`、每步奖励和最终得分等于日志。
- 结果：候选池 131 条轨迹全部一致，`prompt_sha` 1205/1205 步一致（`private/restore.log`）。
- 独立抽查：`build/spotcheck_restore.py` 用项目自己的 `credit/branch_llm.restore()`（每一步都从 reset 重新重放前缀）恢复了 7 条（T21、T10、T26、T42、T04、T02、T40，四个组别都有），73/73 步 `prompt_sha` 一致，恢复出的页面与材料包里的完全相同（`private/spotcheck.log`）。
- `build/verify_package.py`：50 个页面的目标、步数、每步页面元素和动作都与数据一致；轨迹页（去掉 WebShop 页面文字和 agent 自己的输出后）、`index.html`（去掉说明后）和网页版里都没有结果字样（score、success、failure、bought、purchase、得分、成功、失败、购买、结果等），也没有这条轨迹的得分数值。拿旧版页面测试，这项检查 50/50 都能报出来。模板 50 行 5 列；`blind/` 里只有预期的 54 个文件，没有外部链接；泄露关键词扫描只命中无关文字（例如商品名 “Flip Flops”、agent 推理里的普通英文词）。
- 页面上的“页面不变”提示：verl-agent 的 `valid=False` 只是格式标记（缺 `<think>`、含中文等），环境照样执行抽出来的动作，所以提示只按“这个动作在当时页面上能不能做”给出；有下一步的地方都核对过下一页确实没变。

## 怎么发、怎么收

1. 两种发法，内容完全一样（`build/make_hosted.py` 生成时逐条和 zip 页面比对过）：
   - **zip**：把 `webshop_annotation.zip` 用邮件、Slack 或微信分别发给三名标注者。对方解压后用浏览器打开 `webshop_annotation/index.html`。如果重新生成了 `blind/`，要重新打包这个 zip。
   - **网页链接**：https://claude.ai/artifact/6vgY2yBEruaz9pjo2ELg7C （私有，发布时只有你能打开）。在页面的 Share 菜单里把三人加进去，或者开链接分享。**只给查看权限，不要给评论权限**：三人看的是同一个页面，评论会互相看到。页面上有按钮下载表格模板，下载不了时可以复制模板文字。地址末尾的 `#T01` … `#T50` 可以收藏。
2. 提醒他们独立标、不要讨论、不要看 repo 的 `results/`（说明里已写）。不要把 `private/`、本文件和 `ANALYSIS_PLAN.md` 发出去。
3. 收回 `labels_<缩写>.csv`，按 `ANALYSIS_PLAN.md` 分析。

更新网页：先跑 `make_package.py`，再跑 `python3 annotation/build/make_hosted.py <输出目录>`，把 `<输出目录>/index.html`（连同旁边的 `trajectories.json`，声明 `downloads` 能力）发布到同一个链接。在别的对话里更新时要给出上面的 URL。

## 重新生成

```bash
# Zaratan 登录节点（只用 CPU）；D 是新建目录，不碰已有数据
C=/scratch/zt1/project/cmsc848n/user/zzhou121/credit; D=$C/lhca-runs/annotation_restore
/usr/bin/python3 $D/select_pool.py "$C/lhca-runs/merged_0_99+100_349+350_599" $C/lhca-runs/reeval_all $D/pool.json
source $C/lhca/env.sh && source $C/lhca/cluster/local_envs.sh
cd $D && LHCA_CREDIT_DIR=$C/lhca/credit $WS_PY restore_pages.py --pool pool.json --out restored.jsonl
```

```bash
# 本地：把 pool.json 和 restored.jsonl 拷进 private/，然后
python3 annotation/build/make_package.py --n-success 5 --n-extra 5 --seed 20261129
python3 annotation/build/make_hosted.py <网页版输出目录>
python3 annotation/build/verify_package.py <网页版输出目录>
```

之后重新打包 `webshop_annotation.zip`（`blind/` 的 54 个文件，放在 zip 里的 `webshop_annotation/` 文件夹下），并把 `webshop_annotation/` 副本同步成 `blind/` 的内容。
