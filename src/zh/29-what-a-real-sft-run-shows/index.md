<!--
status: draft
kind: measured
evidence: reports/2026-12-23-sft-c11m.md; reports/2026-12-23-sft-c11m-lambda01.md; reports/2026-12-23-sft-c11m-100k.md; reports/2026-12-23-sft-c11m-100k-lr2e.md; reports/2026-12-23-sft-c11m-100k-e4.md; reports/2026-12-23-sft-d26m-100k-probe.md; reports/2026-12-24-sft-d26m-1b-100k.md; reports/2026-12-24-sft-d26m-2b-100k.md; reports/2026-12-24-sft-bins.md
-->

# 29 · 一次真实的 SFT 跑起来是什么样

## 问题

数据你有了（第 27 章），目标函数你有了（第 28 章）。你跑起微调。日志会是什么样，里面哪些数会骗你？

v1.0 时这是一章路线章：还没跑过 SFT，图 29-1 是示意图，本章只能列出报告该印的列。后来它跑了——八份 SFT 报告，名单在文末——所以下面五条经验之谈可以对着本仓库自己的日志核对。图 29-1 仍然是列的示意图；表里的数是实测的。

## 先建立直觉

一次微调的训练日志和预训练日志列是一样的（第 9 章）：损失、梯度范数、学习率，按间隔打印的评估。变的是哪几列带信息。损失是在对上算的；梯度范数在批次碰上没见过的格式时会跳；学习率很小；而评估只有落在这次没训过的指令上才有意义。一份只有这四列、外加一次训练对上的评估的日志，几乎告诉不了你这次微调有没有用。

看起来像一次真实的 SFT 跑，几乎总出现五件事，而五件都关于“看对那个数”。

<figure>
{{#include ../../../figures/29-1-what-a-real-sft-run-looks-like.zh.svg}}
</figure>

图 29-1 · 一次真实的 SFT 跑起来是什么样——**列的示意图**：指令对上的 SFT 损失很快下降并变平（把这些对过拟合是正常的），而在同一故事切分上重测的预训练验证损失上升（遗忘）

*SFT 损失降得很快。把这些对过拟合也是正常的。* 用一千量级的人工精选对（LIMA，Zhou 等，2023）或几十万行的合成数据（smol-smoltalk，Allal 等，2025），被计分词元的数目相比预训练是小的（第 27 章的“epochs”算术），所以一至三个 epoch 就会把训练损失压得很低，常低到 E4 那个玩具去的地方（第 11 章）。这不是警告信号；它只是损失在它反复看见的数据上精确地做着它被要求做的事。告诉你微调**有没有用**的不是这个损失；有用的是模型没训过的提示上的评估（第 31 章）。TinyLLM 第一次运行把这点写在一行里：{{num:sft.r0.steps}} 步、{{num:sft.data.pairs20k}} 对，训练损失从 {{num:sft.r0.first_loss}} 降到 {{num:sft.r0.final_loss}}（均值 {{num:sft.r0.mean_loss}}），而 held-out 对损失停在 {{num:sft.r0.heldout}}。

*学习率比预训练小得多。* 微调是从一个好点出发的短途，不是从头开始的搜索：权重里已经装着这门语言，任务是把它们移动得足够让回答分布改变。TinyLLM 的契约把选择写得明确：第二阶段新增自己的配置（`configs/sft-c11m.yaml`），是新增文件而不是改预训练配置。造出来的配方用 1e-4 的学习率、短预热和余弦尾，跑 {{num:sft.d1.steps}} 步；在同一批 {{num:sft.data.pairs100k}} 对上把它翻倍到 2e-4，dev 损失反而更差（{{num:sft.d2a.dev}} 对 {{num:sft.d1.dev}}）——这是同一个论证的实测版。

*一至三个 epoch。* 和预训练的 epoch 数对比：第 24 章量到 C-11M 在整份语料上是 1.69 轮。SFT 数据集小，所以一遍往往远远不够；通常的配方是几个 epoch，并在一个留出集上早停：留出的是**对**，不是故事。{{num:sft.data.pairs100k}} 对两个 epoch 是 {{num:sft.d1.steps}} 步；四个 epoch（{{num:sft.d2b.steps}} 步）把训练损失压到 {{num:sft.d2b.final_loss}}，dev 损失却变差了，{{num:sft.d2b.dev}} 对 {{num:sft.d1.dev}}——按日程过拟合了。

*遗忘，以及显示它的那个数。* 微调之后重测预训练验证损失（第 6 章那 {{num:splits.val.stories}} 条故事的验证切分）。它通常上升：网络把容量花在了对的格式上，离故事分布远了一点。这就是文献里说的“灾难性遗忘”（Kirkpatrick 等，2017），也是第 11 章 E4 在某一条故事上展示过的同一个张力。标准缓解手段都很简单、也都有代价：更小的学习率、更少的步数、把一小部分预训练批次混回 SFT 批次。实测：C-11M 上的纯微调把故事 val bpb 从 {{num:era_b.c11m.val_bpb}} 抬到 {{num:sft.r0.val_bpb}}（Δ_forget {{num:sft.r0.delta_forget}}）；混入十分之一预训练批次的那次付的是 {{num:sft.lambda1.delta_forget}}（{{num:sft.lambda1.val_bpb}}），而 held-out 对损失基本没动（{{num:sft.lambda1.heldout}} 对 {{num:sft.r0.heldout}}）。

*损失值不能跨阶段比较。* 第 28 章的算术足够看清理由：预训练损失是在故事的所有词元上平均，SFT 损失只在回答词元上平均。一份印着“loss”却不说这数出自哪个目标的报告，没法与任何东西比较，包括它自己更早的跑。TinyLLM 的 D-26M 2B 运行正是一个这种形状的陷阱：它的预训练验证损失是 {{num:d26m_2b.val_loss}}，SFT 损失是 {{num:sft.s2.heldout}}——更小的那个不是“更好”，只是分母不同、而且提示里已经带着问题。

怎么在不重测预训练损失的情况下发现遗忘？三条路，书里都已经有。第 6 章的验证 bpb 是快代理：用 `tinyllm/evaluate.py` 给微调后的检查点在 {{num:splits.val.stories}} 条验证切分上打分，与基础模型的 {{num:era_b.c11m.val_bpb}} 比。第 1 章的提示包是定性检查。第 24 章的记忆探针是极端对照。三条都不能替代预训练验证损失，但每一条都是今天就能用已有代码在任何检查点上算出来的数。

还有一件日程上的事要先说清：评估安排。一份 SFT 报告的评估通常至少有三项：训练对上的损失（看它有没有学）、留出对上的损失或分数（看它学到的是不是能迁移）、以及基础分布的复测（看它丢了什么）。前两项落在哪一边，取决于留出集怎么切：切得太像训练对，第二项就成了第一项的影子；切得离任务太远，它又什么都测不到。

报告的抬头还值得读一遍，因为它决定了表里的数能不能被人复查：设备、dtype、torch 版本、配置哈希、清单与分词器的 sha256、初始检查点的 sha256、训练文件的 sha256、模板的 sha256 全都印在开头；一次没有这些记录、只印损失曲线的运行，在本书里不算测量。墙钟也照实分开：{{num:sft.r0.wall_s}} 秒那一次是端到端的短跑，{{num:sft.d1.wall_s}} 秒的 100k 运行多了十倍对与五倍数据，而 D-26M 上的两次各是 {{num:sft.s1.wall_s}} 秒与 {{num:sft.s2.wall_s}} 秒——大部分时间花在每步重新分词，不在 GPU 上。检查点（{{num:sft.d1.wall_s}} 秒的 100k 运行所存的那个）留在 `runs/` 里；报告与哈希入库，所以读者即使不重跑，也能核对两次运行是否真的同配置。

## 公式

三行式子把这次运行的记账变得精确。SFT 损失是第 28 章那个带掩码的均值；遗忘是微调前后两个预训练损失之差：

$$ \mathcal{L}\_{\text{SFT}}(\theta) = \frac{\sum\_p -\ln p\_\theta(x\_t \mid x\_{<t}) m\_t}{\sum\_p m\_t}, \qquad \Delta\_{\text{forget}} = L\_{\text{pre}}(\theta\_{\text{after}}) - L\_{\text{pre}}(\theta\_{\text{before}}) $$

其中求和跑遍对的各个位置，$m_t$ 在回答词元上为 1。若批次里混入比例为 $\lambda$ 的预训练数据，该步的目标就是凸组合：

$$ \mathcal{L}(\theta) = (1 - \lambda) \\, \mathcal{L}\_{\text{SFT}}(\theta) + \lambda \\, \mathcal{L}\_{\text{pre}}(\theta) $$

$\lambda = 0$ 是纯微调，$\lambda = 1$ 是完全不微调；有价值的是小的非零 $\lambda$，而它的交换在两项评估上都看得见。Epoch 数是第 27 章的求和：

$$ \text{epochs} = \frac{\text{steps} \times \text{batch} \times \text{block}}{N_{\text{scored}}} $$

这三行里没有哪一行是 TinyLLM 特有的。仓库现在把数填进去了，运行说明每一列值多少：

| 运行 | 基座 / 对 | 最终训练损失 | dev | held-out（困惑度） | 降幅 | val bpb（Δ） | 清单 | 墙钟 |
|---|---|---|---|---|---|---|---|---|
| R0 λ=0 | C-11M / {{num:sft.data.pairs20k}} | {{num:sft.r0.final_loss}} | — | {{num:sft.r0.heldout}}（{{num:sft.r0.ppl}}） | {{num:sft.r0.reduction}}% | {{num:sft.r0.val_bpb}}（{{num:sft.r0.delta_forget}}） | {{num:sft.checklist.pass_rows}} | {{num:sft.r0.wall_s}} 秒 |
| D1 | C-11M / {{num:sft.data.pairs100k}} | {{num:sft.d1.final_loss}} | {{num:sft.d1.dev}} | {{num:sft.d1.heldout}}（{{num:sft.d1.ppl}}） | {{num:sft.d1.reduction}}% | {{num:sft.d1.val_bpb}}（{{num:sft.d1.delta_forget}}） | {{num:sft.checklist.pass_rows}} | {{num:sft.d1.wall_s}} 秒 |
| 探针 | D-26M 0.5B / {{num:sft.data.pairs100k}} | {{num:sft.probe.final_loss}} | {{num:sft.probe.dev}} | {{num:sft.probe.heldout}}（—） | {{num:sft.probe.reduction}}% | {{num:sft.probe.val_bpb}}（{{num:sft.probe.delta_forget}}） | {{num:sft.checklist.pass_rows}} | {{num:sft.probe.wall_s}} 秒 |
| S1 | D-26M 1B / {{num:sft.data.pairs100k}} | {{num:sft.s1.final_loss}} | {{num:sft.s1.dev}} | {{num:sft.s1.heldout}}（{{num:sft.s1.ppl}}） | {{num:sft.s1.reduction}}% | {{num:sft.s1.val_bpb}}（{{num:sft.s1.delta_forget}}） | {{num:sft.checklist.pass_rows}} | {{num:sft.s1.wall_s}} 秒 |
| S2 | D-26M 2B / {{num:sft.data.pairs100k}} | {{num:sft.s2.final_loss}} | {{num:sft.s2.dev}} | {{num:sft.s2.heldout}}（{{num:sft.s2.ppl}}） | {{num:sft.s2.reduction}}% | {{num:sft.s2.val_bpb}}（{{num:sft.s2.delta_forget}}） | {{num:sft.checklist.pass_rows}} | {{num:sft.s2.wall_s}} 秒 |

上面学习率与 epoch 那两句背后的两次 dev 扫描在脚注里：lr 2e-4 到 dev {{num:sft.d2a.dev}}（最终训练 {{num:sft.d2a.final_loss}}，{{num:sft.d2a.wall_s}} 秒），四 epoch 到 {{num:sft.d2b.dev}}（最终训练 {{num:sft.d2b.final_loss}}，{{num:sft.d2b.steps}} 步，{{num:sft.d2b.wall_s}} 秒），都是对 D1 的 {{num:sft.d1.dev}}。一份站得住的报告印的正是这些列——对上的 SFT 损失、留出对上的损失、微调前后的预训练验证损失、epoch 数，以及每个数背后的掩码。

混入权重可以这样具体地读：$\lambda$ 等于十分之一时，十个批次里有一个是预训练文本、九个是对，而基础分布一直得到刷新。那种运行里要盯的是预训练验证损失和留出对评估一起看，两个数一起看，才不至于把交换误当成退步。实测给了一个例子：λ=0.1 把 Δ_forget 从 {{num:sft.r0.delta_forget}} 降到 {{num:sft.lambda1.delta_forget}}，held-out 对损失基本不变（{{num:sft.r0.heldout}} 对 {{num:sft.lambda1.heldout}}）。

## 在 TinyLLM 里看哪里

`TinyLLM-plan` PLAN §6 的第一阶段→第二阶段契约是要读的东西，它主要是一张“第一阶段**保留**了什么”的清单，为的是让微调纯属加法：第二阶段新增 `tinyllm/sft.py`、`scripts/build_sft_data.py` 与 `configs/sft-c11m.yaml`，加上测试、报告与新提交（版本升到 v0.2.0），不改第一阶段任何代码。这些现在全都在了：`tinyllm/sft.py`（模板切分、掩码、数据集、训练器、held-out 评估、清单运行器、报告写出、命令行）、带清单 `sft` 块的数据构建器（第 27 章）、配置 `sft-c11m.yaml` / `sft-c11m-100k.yaml` / `sft-d26m-1b-100k.yaml` / `sft-d26m-2b-100k.yaml`、清单 `configs/sft-checklist.yaml`，以及 `tests/test_sft_data.py` / `tests/test_sft_mask.py`。它依赖契约点名的第一阶段产物：带 byte-fallback 的 tok2048（指令文本编码时没有 `<unk>`，第 14 章）、保留的测试行、归档的 `runs/archive/c11m-v0.1.pt` 与 `--init-from`（只加载权重、全新优化器、从第 0 步开始；`init_from_checkpoint()` 核对配置与分词器 sha，第 27 章）、以及带 `labels = -1` 的掩码损失（`cross_entropy(...)`、`tests/test_model.py::test_masked_labels_ignore_index`，第 28 章）。

一次运行究竟显示什么，现在在报告里：每次运行写一份 markdown 报告，带它的头（设备、dtype、torch 版本、配置哈希、清单 / 分词器 / 初始检查点的哈希、训练文件 sha256 与模板 sha256）和四节——训练、dev 对（给了 dev 文件时）、held-out 对、带 Δ_forget 的故事 val 复测——加上 12 条清单表。报告是 `reports/2026-12-23-sft-c11m.md`、`-lambda01.md`、`-100k.md`、`-100k-lr2e.md`、`-100k-e4.md`、`reports/2026-12-23-sft-d26m-100k-probe.md`、`reports/2026-12-24-sft-d26m-1b-100k.md` 与 `reports/2026-12-24-sft-d26m-2b-100k.md`；按回答位置拆分的分解是 `reports/2026-12-24-sft-bins.md`。检查点与日志留在 `runs/`（不入版本库）；报告及其哈希入库，确定性主张就是第 15 章教的那条：同一配置与种子两次运行在最终损失上一致。

契约里还有两条边界要单独记住。评估用保留行：5,000–9,999 这五千条从未被第一阶段任何脚本、报告或分词器采样读过（契约的原话是“never read by any Phase 1 script, report, or tokenizer sample”； `data/manifest.json` 的 `row_splits.reserved` 就是它的机器可读记录）。另一条是分词器：tok2048 训练时打开了 `byte_fallback`，所以指令文本里的标点、数字和模板词都能编码、不会掉到 `<unk>`。

还有一件容易忽略的事：这份清单与 held-out 对损失是两个不同的数，别把它们互相替代。held-out 对损失是回答词元上的连续量（打底的分母是 {{num:sft.data.heldout_scored}} 个词元里的回答位置），清单是 12 个通过/不通过；一个降了 0.05 纳特的运行可能在清单上仍然全过，因为清单只检查格式与是否答到题、检查不了故事的流畅；反过来一个清单全过的模型也可能故事变差。第 31 章会说明三种尺子各自看得见什么，这里先记住：报告把三者并排印出，不是为了让读者挑一个好看的，而是因为它们各瞎一个方向。

## 动手环节

读一份真实报告并核它的算术。不训练、不联网：

```
python -m tinyllm.sft --help
python3 scripts/build_sft_data.py check
../TinyLLM/.venv/bin/python experiments/E7_sft_contract.py
```

打开 `reports/2026-12-23-sft-c11m-100k.md`，手算它的两个头条数：对基座（{{num:sft.base.heldout}}）的 held-out 降幅，以及它相对自己基座 val bpb 的 Δ_forget；然后核对报告声称的它的 val 切分与预训练是同一批 {{num:splits.val.stories}} 条故事。这道练习还有下半场：对着上面的表，为一次新运行提出 $\lambda$ 与 epoch 数，并说明若 $\lambda$ 太大，两项评估里哪一个会先动。

## 常见误解

**误解一：“SFT 损失几乎为零，所以模型很会听指令”。** 这个损失是在模型训练过的对上量的。第 11 章 E4 已经展示过一个小模型能把一个窗口压到近零多快，而它别处一点没变好；四 epoch 扫描在 TinyLLM 的尺度上量到了同一件事——最终训练损失 {{num:sft.d2b.final_loss}}，dev 损失 {{num:sft.d2b.dev}}（比 D1 的 {{num:sft.d1.dev}} 更差）。微调有用的证据在留出训练之外的对上（第 31 章），不在它的训练损失上。把训练损失压到近零、与在留出对上答对，是两件事；能当判据的只有后者。

**误解二：“遗忘说明微调太久了”。** 遗忘是一种交换，不只是日程的意外：更小的学习率、混入一小份 $\lambda$ 的预训练批次、以及少跑几个 epoch 都能把它压低，代价是 SFT 那一侧学得更慢。实测把这点摆出来了：十分之一预训练批次把 Δ_forget 从 {{num:sft.r0.delta_forget}} 变成 {{num:sft.lambda1.delta_forget}}，而 held-out 对损失没动（{{num:sft.r0.heldout}} 对 {{num:sft.lambda1.heldout}}）。一份印出 $\Delta_{\text{forget}}$ 的报告能让读者看到这个交换；不印的就把它藏起来了。

### 自测

1. 为什么一次 SFT 的训练损失会降得这么快？该看的又是哪个数？请给出 R0 或四 epoch 扫描的实测对。
2. 写出 $\Delta_{\text{forget}}$，并说出它是哪两次评估之差。
3. 混入权重 $\lambda$ 在交换什么？它变大时，两项评估里你各会看到什么？
4. 保留行是为什么留的？为什么训练对不能从它们里来？
5. 第一阶段→第二阶段契约说第二阶段新增哪些文件？它依赖第一阶段的哪些产物（至少说三个）？这些文件今天哪些存在，哪份报告显示了它们的输出？

## 本章用到的证据

| 量 | 取值 | 来源 |
|---|---|---|
| 第二阶段新增（全部存在） | `tinyllm/sft.py`、`scripts/build_sft_data.py`、`configs/sft-c11m.yaml`、`configs/sft-checklist.yaml`、v0.2.0/v0.3.0 | `TinyLLM-plan` PLAN §6、§14；`TinyLLM` 仓库 |
| 保留行（第二阶段评估） | {{num:splits.reserved.stories}} | `data/manifest.json` 的 `row_splits.reserved` |
| 重测用的验证切分 | {{num:splits.val.stories}} 条故事 | `data/manifest.json`；第 6 章 |
| 微调前基础模型的分数 | 验证 bpb {{num:era_b.c11m.val_bpb}} | `reports/2026-05-06-compare.md` |
| 初始点 | `--init-from runs/archive/c11m-v0.1.pt` | `tinyllm/train.py`；`tinyllm/sft.py` |
| 掩码 | `cross_entropy(..., ignore_index=-1)` | `tinyllm/model.py`；`tinyllm/sft.py`；`tests/test_sft_mask.py` |
| 第一次运行 R0（λ=0）：对、步数、损失 | {{num:sft.data.pairs20k}} 对；{{num:sft.r0.steps}} 步；{{num:sft.r0.first_loss}} → {{num:sft.r0.final_loss}} | `reports/2026-12-23-sft-c11m.md` |
| R0 held-out、降幅、val bpb（Δ） | {{num:sft.r0.heldout}}；{{num:sft.r0.reduction}}%；{{num:sft.r0.val_bpb}}（{{num:sft.r0.delta_forget}}） | 同一报告；`reports/2026-12-24-sft-bins.md` |
| λ=0.1 运行：held-out、降幅、val bpb（Δ） | {{num:sft.lambda1.heldout}}；{{num:sft.lambda1.reduction}}%；{{num:sft.lambda1.val_bpb}}（{{num:sft.lambda1.delta_forget}}） | `reports/2026-12-23-sft-c11m-lambda01.md` |
| 100k 运行（D1）：步数、dev、held-out、降幅 | {{num:sft.d1.steps}}；{{num:sft.d1.dev}}；{{num:sft.d1.heldout}}；{{num:sft.d1.reduction}}% | `reports/2026-12-23-sft-c11m-100k.md`；bin 报告 |
| 100k 运行 val bpb（Δ）、墙钟 | {{num:sft.d1.val_bpb}}（{{num:sft.d1.delta_forget}}）；{{num:sft.d1.wall_s}} 秒 | 同一报告 |
| dev 扫描：lr 2e-4 / 4 epoch | dev {{num:sft.d2a.dev}} / {{num:sft.d2b.dev}}；最终训练 {{num:sft.d2a.final_loss}} / {{num:sft.d2b.final_loss}} | `reports/2026-12-23-sft-c11m-100k-lr2e.md`；`-e4.md` |
| D-26M 探针（0.5B）：held-out、dev、val bpb（Δ） | {{num:sft.probe.heldout}}；{{num:sft.probe.dev}}；{{num:sft.probe.val_bpb}}（{{num:sft.probe.delta_forget}}） | `reports/2026-12-23-sft-d26m-100k-probe.md` |
| D-26M 1B（S1）：held-out、dev、val bpb（Δ） | {{num:sft.s1.heldout}}；{{num:sft.s1.dev}}；{{num:sft.s1.val_bpb}}（{{num:sft.s1.delta_forget}}） | `reports/2026-12-24-sft-d26m-1b-100k.md` |
| D-26M 2B（S2）：held-out、dev、val bpb（Δ） | {{num:sft.s2.heldout}}；{{num:sft.s2.dev}}；{{num:sft.s2.val_bpb}}（{{num:sft.s2.delta_forget}}） | `reports/2026-12-24-sft-d26m-2b-100k.md` |
| 清单通过行（每份 SFT 报告） | {{num:sft.checklist.pass_rows}} | `experiments/E7_sft_contract.py`；各报告的清单表 |
| 文献 | InstructGPT（Ouyang 等 2022）；LIMA（Zhou 等 2023）；SmolLM2/smol-smoltalk（Allal 等 2025）；EWC（Kirkpatrick 等 2017） | 正文引用 |
