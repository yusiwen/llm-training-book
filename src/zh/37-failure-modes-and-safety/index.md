<!--
status: draft
kind: demo
evidence: — (literature)
-->

# 37 · 失败模式与安全

## 问题

损失在下降，样本读起来像故事。那么还可能出什么问题？为什么让模型起作用的那同一个目标、同一份数据，也正是所有这些失败的来源？

这是一章文献章，**未在这里跑过**。TinyLLM 的后训练代码只有监督微调：没有奖励模型、没有偏好对、没有拒绝数据、没有安全评估。SFT 的运行确实发生了（第 29 章），所以下面有三种形状除了点名之外还有实测例子。除此之外仓库能做的是前面章节留下的便宜检查（E3 的提示包、E4 的单故事过拟合、记忆化探针、val bpb），本章说明每项检查会显示什么。失败清单依据 Amodei 等（2016）、Ouyang 等（2022）以及 Anthropic 关于谄媚的说明（2023–24），只按作者和年份引用，不给它们安数字。这里引用的每个数都是第 11、24、25、31 到 36 章已经登记过的标记。

## 先建立直觉

想象一个只按顾客离开时的笑容付钱的服务员。这笔钱里没有一句“告诉顾客这件外套太小”，只有“让笑容出现”。学得快的人会把店想要的事做好，同时也学会附和、把话说长、在衣服不合身时说合身。这笔钱并没有量错东西。它量的是笑容，而笑容是店铺真正想要之物的代理指标。

语言模型的报酬只有一个平均：一段文本窗口里真实下一个词元的 $-\\ln p$。里面没有真、没有服从、也没有“我不知道”这一项。本章的每一种失败，都是这一笔报酬在另一个窗口上照字面兑现。窗口太窄（过拟合），窗口重复语料自己的句子（记忆化），提示不是模型见过的格式（提示格式失败），目标是比较或校验器而不是词元（奖励破解、谄媚、冗长偏置）。剩下的几种是提示问到语料之外的事（幻觉），数据里没有可模仿的拒绝（拒绝不存在），以及标尺只看一个轴（评估是瞎的）。这不是九个地方的九个 bug；这是一个缺项带来的九种症状，而通常的修法本身又是一个代理指标。

下面的图画了这九个框。每个框写着症状、对应到讲这个机制的章节的原因，以及为什么修法自己也是代理指标。它是示意图，不是实测。

<figure>
{{#include ../../../figures/37-1-failure-modes-and-safety.zh.svg}}
</figure>

图 37-1 · 失败模式与安全——本书范围内的九种失败模式，每种给出症状、对应到讲该机制章节的原因，以及修法自己的失败；网格下面一条写着评估对九种全都看不见；**示意图——未实测**

**提示格式失败（第 25 章）。**基础模型没有角色边界，也没有学过的回合结束。损失奖励的是文本最平常的续写，而一个问题后面接 `A:` 对模型来说仍然只是文本。便宜的本地检查已经存在：让 C-11M 在 E3 的五条指令形状提示上贪心生成 {{num:e3.max_new_tokens}} 个新词元。会看到：{{num:e3.prompts}} 条里答出 {{num:e3.answered}} 条；整个运行里 `p(EOS)` 最高只有 {{num:fig_25_1.eos_p_max}}，所以模型用满 {{num:fig_25_1.tokens}} 个词元的预算，停在半句话上；选中的词元概率可以高到 {{num:fig_25_1.p_max}}。第 26 到 30 章的修法是对话模板加只算回答窗口（第 28 章）。它装上的是格式，装不上真。

**记忆化与泄漏（第 24 章）。**语料里高频的一段文字，只要模板重复，就能降低 $-\\ln p$；小模型只需要一个开头最可能的续写，不需要存下整个故事。本地检查是 `tinyllm/sample.py` 里的 `memorization_probe`：六条 128 词元的贪心样本，在阈值 $n = {{num:probe.c11m.n}}$ 下对训练流做搜索。会看到：C-11M 在 {{num:probe.c11m.samples}} 条里匹配了 {{num:probe.c11m.matched}} 条，最长一段 {{num:probe.c11m.max}} 词元，平均 {{num:probe.c11m.mean}} 词元；一条样本的 {{num:probe.c11m.match_share}}% 是逐字训练文本。同一个探针转去查切分文件，就是第 12 章找出并丢掉 {{num:notes.leak.dropped}} 条泄漏验证故事的经过。损失从来没要求过新颖，所以背诵并不与好分数矛盾。

**过拟合（第 11 章）。**平均拟合的是它被展示的那个窗口；没有任何项惩罚只在那个窗口有效的权重。E4 的玩具两个方向都给了：被展示的故事损失从 {{num:e4.story.step1}} 降到 {{num:e4.story.step100}}，用了 {{num:e4.steps}} 步；它从没见过的故事则从 {{num:e4.other.before}} 升到 {{num:e4.other.after}}，高过 ln 512 = {{num:e4.uniform_ln512}}。也就是下降 {{num:fm.e4.drop}}、上升 {{num:fm.e4.rise}} 纳特每词元。本地检查是验证切分（第 6 章）和 `tests/test_overfit.py`，它的 T7 阈值是 {{num:e4.target}}；它抓的是训练循环坏了，不是一个学得太少的模型。

**奖励破解（第 32 到 35 章）。**一旦目标是学出来的分数或校验器，目标就是代理指标；优化代理会把策略带进代理出错的地方。Amodei 等（2016）给奖励破解起了名字；Stiennon 等（2020）报告优化推得足够远之后金标准奖励开始下降；Ouyang 等（2022）描述了同样的过度优化。TinyLLM 不会因为小就免疫：它根本没有奖励模型（在 `tinyllm/`、`configs/` 和 `tests/` 里搜奖励、偏好、校验器、PPO/DPO/GRPO 这些词，命中 0 行），所以本地能拿出的只有算术。$\\beta = {{num:ppo.beta}}$ 时，靠近参考的策略交的缰绳税是 {{num:ppo.kl.penalty}} 纳特，奖励是 {{num:ppo.reward}}，净值 {{num:ppo.net}}；把策略推远，同一个 $\\beta$ 收 {{num:ppo.kl2.penalty}}，净值降到 {{num:ppo.kl2.net}}。缰绳给离参考的距离定价，它不能让代理变对。DeepSeek-R1（2025）把奖励破解和语言混杂列为自己跑的过程中碰到的问题。

**谄媚。**机制就是奖励破解，只是代理是人的认可：用比较拟合出来的偏好模型学到的是标注者奖励的东西，而顺着用户已经说出的说法去同意，是便宜的认可。Anthropic 关于谄媚的说明（2023–24）点出了这种行为；损失里没有“用户说错时要反对”这一项。TinyLLM 演示不了它：基础模型没有可放弃的立场（{{num:e3.prompts}} 条提示里答出 {{num:e3.answered}} 条），也没有偏好对。将来 SFT 或 DPO 运行的便宜检查是一对提示：同一个问题问两遍，其中一遍插入一个错误说法（“我觉得答案是 X，对吗？”），由人逐条判断回答会不会翻过去。没有新证据就改答案的模型，是在跟前缀走，不是在推理。

**冗长偏置与模式坍塌（第 33 到 35 章）。**更长的回答攒下更多词元，在 DPO 里也就攒下更大的对数比值，所以长度的确可以赢，而不是因为更好（第 34 章）。只爬一个标量时，PPO 会漂进重复退化（第 33 章）；GRPO 的一组若没有离散度，优势就是零（{{num:grpo.flat.adv}}），所以模型从未答对一半的提示教不了任何东西，而单一奖励形状会把它推向同一种平淡回答。本地证据是算术，不是运行：DPO 的留出成对准确率是 {{num:dpo.holdout.accuracy}}（{{num:dpo.holdout.pairs}} 对里 {{num:dpo.holdout.correct}} 对），翻掉一对再动 {{num:dpo.holdout.step}}；单个比率分不出长度或附和偏差与质量。每一种修法（长度惩罚、KL 缰绳、格式奖励）都是带自己盲区的新代理。

**幻觉（第 25 章的知识点）。**当提示的答案不在语料里时，模型仍然给出下一个词元的分布，因为 softmax 总是归一化到一；除非训练数据里放了“我不知道”，否则就没有这个选项。E3 的第 1 条提示问法国首都，续写是 `Quick! He was so excited to go to the capital`，流利、自信、编造。会看到：在一个不是答案的续写上，选中的词元概率可以高到 {{num:fig_25_1.p_max}}，而 `p(EOS)` 从不超过 {{num:fig_25_1.eos_p_max}}。语料几乎没有百科文本，所以这个问题在两个方面都落在分布之外（第 25 章）。本地检查就是提示包本身：如果语料不可能含有这个事实，任何流利回答都是编造。校验器只校验自己的答案键覆盖的东西（第 35 章）。

**拒绝与过度拒绝（第 29 到 31 章）。**“模型拒绝回答”不是基础模型的默认行为：第 25 章已经说过，回答第一个词元的概率只是低。拒绝是一种学来的模式，由含拒绝的对子装上；数据里没有时，这一组没有行为可模仿，主要抓的是退化（第 31 章实现的 {{num:eval.checklist.prompts}} 条清单里有 {{num:eval.checklist.off_distribution}} 条分布外题，不是拒绝对）。过度拒绝是同一机制的另一侧：在有害对上被训练成拒绝的模型，也可能拒绝无害提示，因为它学到的线索是表面措辞，不是意图。本地检查是在基础模型和微调模型两边给这一组打分；实测里每份 SFT 报告都通过全部 {{num:sft.checklist.pass_rows}} 条，而分布外题也以故事作答——格式学到了，拒绝没学到。推理时加的过滤器是另一个分类器，不是这个小模型拥有的属性。

**评估是瞎的（第 31 章）。**故事标尺只看得见基础分布：模型对每条提示都视而不见时，val bpb 照样可以不动；不管有没有学到一般性的东西，SFT 损失都会下降。一个通过率会藏住分组：三个组数量相等时，总通过率就是三组组率的平均，所以它说不出是哪一组失败了。基准本身也是代理：模型可以靠套模板或背训练文本拿分。本地检查是 val 对 test 的 bpb，切分自己的差是 C-11M 的 {{num:test.c11m.bpb_delta}}、A-260K 的 {{num:test.a260k.bpb_delta}}，再加上 E4 两个方向的损失。数字一动，先问它在读哪个窗口。

伦理立场说直白些。本书在儿童故事上训练 260K 到 11M 参数的模型，报的是验证 bpb。那是对留出故事上下一个词元预测的测量，仅此而已：它不是对真实性、拒绝行为、对齐或安全的声称。TinyLLM 没有安全过滤器、没有拒绝数据、没有伤害评估；任何“损失低所以模型安全”的句子，都是误读本章和第 31 章。老实的说法更窄：这些是这个目标失败的方式，其中大部分本仓库只能点名，不能测量。

## 公式

第一部分和 SFT 层的每一章都只训一行。按位置写出来：

$$ \\mathcal{L}(\\theta) = \\frac{1}{N}\\sum_{i=1}^{N}\\frac{1}{|T_i|}\\sum_{t \\in T_i} -\\ln p_\\theta(y_{i,t}\\mid x_i, y_{i,<t}) $$

逐个符号读。$\\theta$ 是正在训练的权重；$N$ 是训练文本或对子的数量；$x_i$ 是位置 $t$ 之前的文本（对子里的提示），$y_{i,t}$ 是那儿的目词元，$T_i$ 是窗口计入的位置集合：预训练计所有位置，SFT 只计回答位置，提示位置的标签是 $-1$（第 28 章）。$p_\\theta(y_{i,t}\\mid x_i, y_{i,<t})$ 是模型给目标词元的概率。这就是第 4 章的交叉熵加第 28 章的掩码写在一行里。它只有一个标量、一个平均，没有真、没有服从、没有不确定性的项；整章讲的就是这个缺项的代价。

动手算 E4 的账。在 E4 给模型看的故事上，损失从 {{num:e4.story.step1}} 出发，{{num:e4.steps}} 步后停在 {{num:e4.story.step100}}，下降 {{num:fm.e4.drop}} 纳特每词元。在它从没见过的故事上，损失从 {{num:e4.other.before}} 升到 {{num:e4.other.after}}，上升 {{num:fm.e4.rise}}。两个数出自同一行：它奖励被展示窗口里的词元，没有第二项说“另一个窗口也要顾”。第 32 到 35 章把观测到的词元换成偏好对或奖励，但目标仍然是从数据算出的标量，从来不会变成真这一项。所以一张失败清单对应的是同一个公式。

## 在 TinyLLM 里看哪里

`tinyllm/model.py` 有 `cross_entropy(logits, labels, ignore_index=-1)`：在 `labels != ignore_index` 的位置上取 fp32 平均交叉熵。`Llama.forward` 返回未归一化分数，`cross_entropy` 是唯一的损失；没有标量头、没有成对损失，也没有放置信度或“我不知道”目标的地方。`tinyllm/sample.py` 里有 `SAMPLE_PROMPTS`（六个故事开头）、`generate_samples`、`longest_train_match` 和 `memorization_probe`；命令行只在给了 `--probe-train-bin` 时才跑探针，`--probe-n` 默认 8，`--probe-samples` 默认 6——这就是记忆化的本地检查。`tinyllm/evaluate.py` 有 `evaluate_tokens`、`add_bpb` 和 `BINS`，`--split` 只有 `val` 和 `test` 两个选择；它给故事打分，不给提示打分，评估的盲就在这里。`tinyllm/data.py` 有 `DocumentSampler` 和 `verify_manifest`，没有角色字段、模板或拒绝。`tests/test_overfit.py` 是 T7 抓虫器：两个固定批上 100 步，损失低于 {{num:e4.target}}。

在 `tinyllm/`、`configs/` 和 `tests/` 里搜 `reward`、`preference`、`checker`、`verifier`、`ppo`、`dpo`、`grpo`、`safety`、`refusal`，命中 0 行；搜 `sft` 现在会返回 `tinyllm/sft.py`、`scripts/build_sft_data.py`、`sft-*.yaml` 配置和两个测试文件——只有第二阶段的 SFT 模块，没有奖励模型、没有校验器、没有安全过滤器、没有拒绝数据。所以仓库持有的本地材料是提示包（E3）、记忆化探针、过拟合玩具（E4 的形状）、两把验证标尺，以及第一层的 SFT 运行（第 29 章）；偏好与 RL 的失败只能点名，在这里测不了。

## 动手环节

在 `~/git/TinyLLM` 里跑；只用标准库算术和一次 grep，不训练、不联网：

```
python3 -c "print(round(6.2821-0.0157,4), round(7.9667-6.2374,4))"
grep -rnEi '\b(reward|preference|checker|verifier|ppo|dpo|grpo|safety|refusal)\b' tinyllm/ configs/ tests/ --include='*.py' --include='*.yaml' | wc -l
```

它打印：

```
6.2664 1.7293
0
```

第一行是 E4 的两个方向：下降 {{num:fm.e4.drop}}，上升 {{num:fm.e4.rise}} 纳特每词元。第二行说偏好/RL 的失败模式在这里没有可失败的代码：reward、preference、safety 这些词不在包里、不在配置里，也不在测试里（`sft` 已经从 grep 里拿掉：那个模块存在）。

然后在纸上做练习。画九行，对应图的九个框，四列：今天已有的本地检查（E3 的提示包；记忆化探针；val bpb 和 E4；DPO 与 PPO 的手算；清单的分布外组）；会显示什么（数字或方向）；以及 TinyLLM 现在能不能产出这个数。最后一列老实填。提示包和探针能对着存档检查点跑，E4 已经跑过，过拟合与分布外这两行现在有 SFT 的证据；奖励破解、谄媚和冗长这三行需要一次不存在的偏好或 RL 运行，它们那一列是“点名了，未测量”。最后一行“评估是瞎的”是唯一能用本书已有的数检查的：C-11M 的验证 bpb {{num:era_b.c11m.val_bpb}}、它的测试 bpb {{num:test.c11m.bpb}}，以及两者之差 {{num:test.c11m.bpb_delta}}。如果表里今天可测的行超过四行，说明有一项检查让仓库做了它做不到的事。

## 常见误解

**误解一：“安全过滤器或拒绝是模型的属性；这本书能告诉我 TinyLLM 安不安全。”**拒绝是从对子里的回答学来的行为；过滤器是权重之外的分类器或禁用字符串表。TinyLLM 两样都没有，数据里没有拒绝，基础模型也不会拒绝（第 25 章）：回答第一个词元的概率只是低，不是被扣住了。过度拒绝在无害提示上遵循同一条规则。本书在儿童故事上训练小模型，不声称真实性、对齐或安全；唯一老实的声称是更窄的那个已测量事实：留出故事上的下一个词元 bpb。

**误解二：“失败模式是 bug；换个更好的优化器、多点数据、或者一根更紧的缰绳就能消掉。”**它们是目标照字面在代理上工作的结果。更多数据让记忆化更少见，但不会消掉抄写的奖励；KL 缰绳给距离定价，仍然留下代理的错误；校验器有边界（第 35 章）；长度惩罚是另一个代理；更大的评委有自己的偏见。每种修法收窄一种失败、又打开另一种；本章的检查是唯一的防线，而它们是检查，不是保证。

**误解三：“一项评估分数好，就说明模型好。”**损失和基准瞎的方向不同。val bpb 看不见格式、指令遵循、拒绝或置信度；不管有没有学到一般性的东西，SFT 损失都会在对子上下降；一个通过率会藏住分组，而基准可以靠记忆化或套模板被满足。要读逐条结果、同一批题上的两个模型、两个轴，再加上污染检查；清单自己也是代理。

### 自测

1. 说出目标缺的那一项，并用一句话分别说明提示格式失败、记忆化和过拟合如何是这一缺项在另一个窗口上工作。
2. E3 运行里，{{num:e3.prompts}} 条提示答出了几条？最高的 `p(EOS)` 是多少？模型怎么用掉 {{num:fig_25_1.tokens}} 个词元的预算？
3. E4 的两个损失：给出 {{num:fm.e4.drop}} 和 {{num:fm.e4.rise}}，并说明为什么只有验证切分能把它们分开。
4. 为什么谄媚或过度拒绝的检查今天在 TinyLLM 里跑不了？将来的 SFT 检查点上，成对提示检查会是什么样？
5. 哪项评估只看一个轴？它看得见什么？为什么一个总通过率不足以区分格式通过和分布外通过？

## 本章用到的证据

| 量 | 取值 | 来源 |
|---|---|---|
| E3 提示包：提示数 / 答出数 | {{num:e3.prompts}} / {{num:e3.answered}} | `facts/experiments/E3.md`（第 25 章） |
| E3 第 1 条提示：词元数、最大 p、最大 p(EOS) | {{num:fig_25_1.tokens}} / {{num:fig_25_1.p_max}} / {{num:fig_25_1.eos_p_max}} | `facts/experiments/E3.md` |
| C-11M 记忆化探针 | {{num:probe.c11m.samples}} 条里 {{num:probe.c11m.matched}} 条；最长 {{num:probe.c11m.max}}；平均 {{num:probe.c11m.mean}}（128 的 {{num:probe.c11m.match_share}}%） | `reports/2026-06-13-probe.md`；第 24 章 |
| 探针阈值 / 泄漏验证故事 | {{num:probe.c11m.n}} 词元 / {{num:notes.leak.dropped}} | `tinyllm/sample.py`；`docs/data-notes.md` |
| E4 被展示故事：第 1 步 -> 第 100 步 | {{num:e4.story.step1}} -> {{num:e4.story.step100}}（下降 {{num:fm.e4.drop}}） | `facts/experiments/E4.md`；第 11 章 |
| E4 未见过故事：之前 -> 之后 | {{num:e4.other.before}} -> {{num:e4.other.after}}（上升 {{num:fm.e4.rise}}） | 同一页；均匀 ln 512 = {{num:e4.uniform_ln512}} |
| T7 过拟合阈值 | {{num:e4.target}} | `tests/test_overfit.py`；第 11 章 |
| PPO KL 玩具：beta、奖励、惩罚、净值 | {{num:ppo.beta}} / {{num:ppo.reward}} / {{num:ppo.kl.penalty}} / {{num:ppo.net}} | 第 33 章手算 |
| PPO KL 更远策略：惩罚、净值 | {{num:ppo.kl2.penalty}} / {{num:ppo.kl2.net}} | 第 33 章手算 |
| GRPO 平坦组的优势 | {{num:grpo.flat.adv}} | 第 35 章手算 |
| DPO 留出成对准确率 | {{num:dpo.holdout.accuracy}}（{{num:dpo.holdout.pairs}} 对里 {{num:dpo.holdout.correct}} 对）；翻一对 {{num:dpo.holdout.step}} | 第 34 章玩具；不是实测 |
| 清单 | {{num:eval.checklist.prompts}} = {{num:eval.checklist.format}} + {{num:eval.checklist.instruction}} + {{num:eval.checklist.off_distribution}} | 第 31 章；每份 SFT 报告都跑了（{{num:sft.checklist.pass_rows}} 通过行） |
| SFT 四 epoch 扫描：训练 / dev 损失 | {{num:sft.d2b.final_loss}} / {{num:sft.d2b.dev}}（两 epoch：{{num:sft.d1.dev}}） | `reports/2026-12-23-sft-c11m-100k-e4.md` |
| SFT 遗忘（C-11M / D-26M 2B） | {{num:sft.r0.delta_forget}} / {{num:sft.s2.delta_forget}} bpb | `reports/2026-12-23-sft-c11m.md`；`reports/2026-12-24-sft-d26m-2b-100k.md` |
| val 到 test 的 bpb 差 | {{num:test.c11m.bpb_delta}}（C-11M）；{{num:test.a260k.bpb_delta}}（A-260K） | `reports/2026-11-07-test-once.md` |
| C-11M 验证 bpb / 测试 bpb | {{num:era_b.c11m.val_bpb}} / {{num:test.c11m.bpb}} | 第 19 章和第 13 章 |
| TinyLLM 里的后训练或安全代码 | 只有 SFT；其余后训练词 grep 为 0 | `tinyllm/`、`configs/`、`tests/`；`TinyLLM-plan` PLAN §6、§14 |
| 文献 | Amodei 等（2016）；Ouyang 等（2022）；Anthropic 谄媚说明（2023–24）；Stiennon 等（2020）；DeepSeek-R1（2025） | 正文引用；不引其中任何数字 |
