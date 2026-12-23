<!--
status: draft
kind: measured
evidence: reports/2026-12-23-sft-c11m.md; reports/2026-12-23-sft-c11m-100k.md; reports/2026-12-24-sft-d26m-2b-100k.md; reports/2026-12-24-sft-bins.md; configs/sft-checklist.yaml; experiments/E7_sft_contract.py
-->

# 31 · SFT 之后怎么评估

## 问题

微调跑完了。你怎么知道它成了，又怎么知道它没有把出发时的那个模型弄坏？

TinyLLM 已经跑过 SFT，并且给每次运行打了一份指令清单（第 29 章）。本章点名一份报告需要的两把标尺——故事标尺与指令标尺——并报告实现与实测运行实际给出的结果。图 31-1 仍然是设计的示意图；表里的数是实测的。

## 先建立直觉

微调一个人，像一个本来就读书很流利的人学填表。结束之后要同时成立两件事：表填对了，而且他还读得下去。一张试卷考不了这两件事。阅读考试考的是原本就有的本事；表格是一项新技能，旧试卷从来不问。

预训练的标尺就是留出故事上的验证损失，按每字节比特数算（第 6 章），也就是那张阅读试卷。它在故事切分的每一个位置平均 $-\\ln p$，只回答一个问题：模型还给故事文本分配合理的概率吗？SFT 之后这件事当然要测：微调会把模型从故事分布上挪开，这个移动就是第 29 章的 $\\Delta_{\\text{forget}}$。可是 val bpb 看不见新技能。故事切分里没有角色标记，没有回合结束，也没有指令。一个照样把每个故事续得很好、却对每个问题视而不见的模型，拿到的 val bpb 和会答题的模型一样。故事标尺对**格式**是瞎的。

SFT 损失在另一个方向上也是瞎的。它只在指令对子的回答词元上取平均（第 28 章），第 29 章已经讲清楚为什么它掉得又快又稳，不管模型有没有学到任何一般性的东西。两个数单独都判不了这次微调。你还需要第二把标尺：一份留出的指令清单，逐条打分。

清单上放什么？三组，因为要数的是三类不同的失败。**格式遵循**问的是回答有没有穿上第 26 章的模板：以助手角色标记开头，以回合结束词元结尾，里面不再出现第二个角色标题，而且自己停下来，不是一路写到词元预算用完。这一项是机械检查，分词器就能回答。**指令遵循**问的是回答有没有照提示要求去做。对 TinyLLM 的模板化故事对子，提示要的是“讲一个关于某个主题的故事”；通过就是讲那个主题的故事，而不是接着讲别的故事。这一项需要评分标准。**分布外**数的不是拒答行为，而是故事语料答不了的提示：法国的首都是哪里、天为什么是蓝的、列出三种动物、写一段 Python 代码。这一组仿的是安全文献里的拒绝率计数（那里模型被训练成会拒绝）；TinyLLM 的数据没有拒绝可模仿，所以这一组主要抓的是退化，也常常是故事形状的非答案，必须按退化来读。三组分着数很重要：一个笼统的“通过率”会把多余的角色标记和空回答算成同样的错。实现的清单有 {{num:eval.checklist.prompts}} 条——{{num:eval.checklist.format}} 条格式、{{num:eval.checklist.instruction}} 条指令、{{num:eval.checklist.off_distribution}} 条分布外（E7）。

图 31-1 把两把标尺摆在一起：左边是分成三组的清单，下面是故事验证集 bpb 真正看得见的那一条。

<figure>
{{#include ../../../figures/31-1-a-checklist-not-a-loss.zh.svg}}
</figure>

图 31-1 · 要的是一份清单，不是一个损失——把 {{num:eval.checklist.prompts}} 条清单读成三组（格式遵循、指令遵循、分布外），旁边是故事验证集 bpb 唯一看得见的东西：基础分布是否还在；**示意图**

由此立刻有两条实际问题。第一，每个微调检查点都要在**两个轴**上打分：清单给出三组通过率，再在 {{num:splits.val.stories}} 个故事组成的验证切分上重测一次 val bpb，对基础检查点算出 $\Delta_{\text{forget}}$。只报一个轴，是格式学会了却忘了故事、或者故事守住了却从不照指令做的微调被叫作成功的方式。第二，清单要在**两个模型、同一批题**上打分：基础检查点和 SFT 检查点，解码设置完全相同。第 1 章的固定提示包（`reports/2026-07-25-samples.md`）和 E3 的五条指令形状提示（`facts/experiments/E3.md`）就是本书已经有的定性基线：问 `Q: What is the capital of France?` 再接 `A:`，C-11M 会接上 `Quick! He was so excited to go to the capital...`，而在三十二个新词元里，它对回合结束词元的概率始终不超过 {{num:fig_25_1.eos_p_max}}。那是一行基础模型的成绩：格式遵循不通过，指令遵循不通过，而且它不知道什么时候停。实测的清单只在微调后的检查点上跑过——每份 SFT 报告都是 {{num:sft.checklist.pass_rows}} 通过行——所以基础模型那一列仍是 E3 基线，把基础检查点在同一批 {{num:eval.checklist.prompts}} 条题上打分是一眼可见的下一个检查。Ouyang 等（2022）在更大的尺度上说的是同一件事。

## 公式

清单和遗忘是两条很短的均值。对一个有 $n_b$ 条题、逐题通过指示为 $p_i \\in \\{0, 1\\}$ 的组 $b$：

$$ r_b = \\frac{1}{n_b} \\sum_{i=1}^{n_b} p_i, \\qquad \\Delta_{\\text{forget}} = L_{\\text{pre}}(\\theta_{\\text{after}}) - L_{\\text{pre}}(\\theta_{\\text{before}}) $$

这里 $b$ 取三组（格式遵循、指令遵循、分布外），三组的题数加起来是 {{num:eval.checklist.prompts}} 条：格式题 {{num:eval.checklist.format}} 条、指令题 {{num:eval.checklist.instruction}} 条、分布外题 {{num:eval.checklist.off_distribution}} 条。$r_b$ 是该组的通过率，0 到 1 之间的数。第二行里，$L_{\text{pre}}$ 是故事验证切分上的预训练损失，$\theta_{\text{before}}$ 是基础检查点，$\theta_{\text{after}}$ 是微调后的检查点；$\Delta_{\text{forget}}$ 为正表示基础分布变差了，正是第 29 章那个量。

动手算一个例子。假设一次运行报告：格式题 {{num:eval.checklist.format}} 条全部通过、指令题 {{num:eval.checklist.instruction}} 条里通过两条、分布外题 {{num:eval.checklist.off_distribution}} 条全部通过，那么三组通过率分别是 1、二分之一和 1。因为三组题数相等，全部 {{num:eval.checklist.prompts}} 条的合并通过率是 $(4 + 2 + 4)/12 = 10/12 = 5/6$，恰好是三组组率的平均——而它仍然说不出是哪一组失败了。本章初稿曾提议 20、20、10 条三组，那样合并会把最弱的一组整个藏起来；实现的清单把三组做成等长，让合并数至少可解释，并且仍然把三组通过率都印出来。另一个轴上，C-11M 的 val bpb {{num:era_b.c11m.val_bpb}} 和它的一次性测试 bpb {{num:test.c11m.bpb}} 相差 {{num:test.c11m.bpb_delta}}；A-260K 相差 {{num:test.a260k.bpb_delta}}。这是权重一点没动、只换了切分时的变化量，所以 $\Delta_{\text{forget}}$ 要放在这个尺度上看：实测的运行付了 {{num:sft.r0.delta_forget}}（C-11M）与 {{num:sft.s2.delta_forget}}（D-26M 2B）bpb，都远小于切分自己的差。

## 在 TinyLLM 里看哪里

两把标尺住在两个模块里。故事标尺在 `tinyllm/evaluate.py`：`evaluate_tokens()` 给一个 `TokenizedSplit` 打分，`add_bpb()` 用清单里的词元数和字节数把损失换成每字节比特数，`split_meta_from_manifest()` 读那些计数，命令行的 `--split` 只有两个选择：`val` 和 `test`。那里没有“提示”这个概念。指令标尺在 `tinyllm/sft.py`：`evaluate_pairs()` 用带掩码的交叉熵给 held-out 对文件打分——保留行回答上的一个损失，降幅就是从它算的——`run_checklist()` 对清单提示做贪心解码并套三步规则（以 EOS 结尾、非空、有期望词时提到期望词）。题目列表是 `configs/sft-checklist.yaml`：{{num:eval.checklist.prompts}} 条提示，三组 {{num:eval.checklist.format}} / {{num:eval.checklist.instruction}} / {{num:eval.checklist.off_distribution}}（E7）。

故事标尺唯一的细分是按位置分箱：`evaluate_tokens()` 把词元位置切成 1–64、65–256、257–512 三段（`BINS`），`reports/2026-11-07-test-once.md` 也印了这两个模型的分箱损失。那些箱子说的是故事里的第几个位置，不是清单上的第几条题；位置分箱能告诉你长故事的后半段更难，却回答不了任何一条提示过没过。

数据这一边已经替这件事分好了。`data/manifest.json` 的 `row_splits` 记的是 `test [0, 5000)`、`reserved [5000, 10000)`、`val [10000, 20000)`、`train [20000, 2732634)`，`reserved_rows_skipped` 为 {{num:splits.reserved.stories}}。那 {{num:splits.test.stories}} 条测试行只在 `reports/2026-11-07-test-once.md` 里被打过一次分：协议在训练前就冻住，A-260K 和 C-11M 都在 0–4,999 行上打分，这些数从没有用于调参或选模型；报告给出 A-260K 的 test bpb 是 {{num:test.a260k.bpb}}，C-11M 是 {{num:test.c11m.bpb}}。那 {{num:splits.reserved.stories}} 条保留行 5,000–9,999，按报告的说法“保持保留，任何第一阶段脚本都没读过”，而 `TinyLLM-plan` PLAN §6 交代了它们的用途：**第二阶段评估**。它们现在变成了 {{num:sft.data.heldout_pairs}} 对的 held-out 文件（{{num:sft.data.heldout_dropped}} 行因 512 词元窗口被丢）：这些对上的掩码损失就是降幅所用的留出指令数。清单提示是另一种留出——`configs/sft-checklist.yaml` 里固定的手写提示，不由任何语料故事模板化，所以没有一条提示与训练对子共用故事。

每份 SFT 报告把清单印成一张表——id、组、通过与否、输出的前 120 个字符——放在 held-out 对表与带 Δ_forget 的故事 val 复测旁边。带清单的报告里每一行都是通过（每份 {{num:sft.checklist.pass_rows}}）。分布外那几行是最诚实的部分：模型在那里也返回故事（关于首都的故事、关于蓝天的故事），因为语料里没有这些形式——所以这一组叫分布外，不叫拒绝。

## 动手环节

读清单与一份报告，并重算一个数。不训练、不联网；在 `~/git/TinyLLM` 里跑：

```
cat configs/sft-checklist.yaml
python3 -m tinyllm.sft --help
../TinyLLM/.venv/bin/python ../llm-training-book/experiments/E7_sft_contract.py
```

第一条显示 {{num:eval.checklist.prompts}} 条提示与它们的分组；E7 打印清单计数与每份 SFT 报告的通过行。打开 `reports/2026-12-24-sft-d26m-2b-100k.md`：它的清单表有 12 条，它的 held-out 表有损失与相对 C-11M 基座的降幅，它的 val 一节有带 Δ_forget 的故事复测。用报告自己的数重算降幅与 Δ_forget；然后找出三组通过率（那次运行三组都是 1），并说出若有一组失败了、一个合并数会藏住什么。

配套的练习：用 `run_checklist()` 给基础检查点在同一批 {{num:eval.checklist.prompts}} 条题上打分再比较——基础模型那一列报告至今缺着（只有 E3 的定性基线），所以这个比较是读者能补上的空白。最后在同一个 {{num:splits.val.stories}} 个故事的验证切分上重测故事标尺，算出 Δ_forget。“val bpb 对清单说了什么？”的固定答案是：直接什么都没说，它只填第二个轴，两个轴必须一起读。

## 常见误解

**误解一：“val bpb 动了，所以微调成了（或者败了）”。** val bpb 是阅读试卷。小幅度上升就是 $\\Delta_{\\text{forget}}$：基础分布付出了代价。它没说格式有没有站住，也没说指令有没有被遵循；模型可以在故事 bpb 上变差却通过每一条格式题，也可以故事 bpb 一点没动却什么都答不对。把清单和重测的 val bpb 当成两个轴来读，永远不要当成一个带方向的分数。

**误解二：“一个通过率就是评估”。** 整份清单合成一个百分比，会把组和题都藏起来。在实现的等长三组下，合并通过率只是三组组率的平均；两次总通过率相同的运行，可能败在正相反的组上，而合并数分不出它们。要报逐条的通过/不通过向量（哪几条没过、怎么没过），旁边放三组通过率。短清单也只是冒烟测试，不是基准：12 条题里一条题就能让一组的通过率动四分之一，所以逐条报告才是唯一能看见变化的办法。

**误解三：“留出的提示按定义就没有污染”。** “留出”是一个关于重叠的说法，而重叠必须去查。如果一条清单提示是套在某个故事上的模板，而那个故事也出现在训练对子里，或者只是近似重复，那么一次通过测到的是对那个故事的记性，不是指令遵循。污染检查是一个过滤阶段，不是脚注（第 27 章）。本章实现的清单提示是手写的固定提示（`configs/sft-checklist.yaml`），没有任何一条由语料故事模板化，所以与训练对子不重叠；把提示和回答跟训练对子比对这个检查，换一份清单时仍然要做。

### 自测

1. 为什么故事上的验证 bpb 不能告诉你 SFT 模型会不会照指令做？它能告诉你什么？
2. 说出图 31-1 的三组，并各举一个算“通过”的做法。
3. 写出 $r_b$ 和 $\\Delta_{\\text{forget}}$，并说明每个量是在哪对模型之间量的。
4. 为什么留出清单要在基础模型和 SFT 模型两边都打分？E3 里基础模型的回合结束概率是多少？
5. 保留行 5,000–9,999 现在拿来做什么？清单那些（手写的）提示靠什么留出论证？

## 本章用到的证据

| 量 | 取值 | 来源 |
|---|---|---|
| 一次性测试 bpb，A-260K / C-11M | {{num:test.a260k.bpb}} / {{num:test.c11m.bpb}} | `reports/2026-11-07-test-once.md` |
| C-11M 测试损失 | {{num:test.c11m.loss}} 纳特每词元 | 同一份报告 |
| val 到 test 的 bpb 差，A-260K / C-11M | {{num:test.a260k.bpb_delta}} / {{num:test.c11m.bpb_delta}} | 同一份报告 |
| C-11M 基础 val bpb | {{num:era_b.c11m.val_bpb}} | `reports/2026-04-25-c11m.md`；第 19 章 |
| 测试故事 / 保留行 / 验证故事 | {{num:splits.test.stories}} / {{num:splits.reserved.stories}} / {{num:splits.val.stories}} | `data/manifest.json`；`reports/2026-03-21-splits.md` |
| 保留行 5,000–9,999 | 任何第一阶段脚本都没读过；落成 {{num:sft.data.heldout_pairs}} 对的 held-out 文件 | `reports/2026-11-07-test-once.md`；`TinyLLM-plan` PLAN §6；`experiments/E7_sft_contract.py` |
| held-out 对损失，基座 → R0 / D1 / S2 | {{num:sft.base.heldout}} → {{num:sft.r0.heldout}} / {{num:sft.d1.heldout}} / {{num:sft.s2.heldout}} | `reports/2026-12-24-sft-bins.md`；第 29 章 |
| 清单（三组） | {{num:eval.checklist.prompts}} = {{num:eval.checklist.format}} + {{num:eval.checklist.instruction}} + {{num:eval.checklist.off_distribution}} | `configs/sft-checklist.yaml`；`experiments/E7_sft_contract.py` |
| 清单通过行（每份 SFT 报告） | {{num:sft.checklist.pass_rows}} | `experiments/E7_sft_contract.py`；各报告的表 |
| Δ_forget：R0 / λ=0.1 / S2 | {{num:sft.r0.delta_forget}} / {{num:sft.lambda1.delta_forget}} / {{num:sft.s2.delta_forget}} bpb | `reports/2026-12-23-sft-c11m.md`；`-lambda01.md`；`reports/2026-12-24-sft-d26m-2b-100k.md` |
| 基础模型的回合结束概率（E3） | 32 步内最高 {{num:fig_25_1.eos_p_max}} | `facts/experiments/E3.md` |
| 指令标尺 | `evaluate_pairs()`（held-out 对损失）、`run_checklist()`、`configs/sft-checklist.yaml` | `tinyllm/sft.py`；`configs/sft-checklist.yaml` |
| 故事标尺 | `evaluate_tokens()`、`add_bpb()`、`--split val\|test` | `tinyllm/evaluate.py` |
| 文献 | InstructGPT（Ouyang 等 2022）；LIMA（Zhou 等 2023） | 正文引用 |
