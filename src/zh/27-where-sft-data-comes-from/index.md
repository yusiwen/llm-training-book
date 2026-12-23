<!--
status: draft
kind: demo
evidence: — (literature)
-->

# 27 · SFT 数据从哪里来

## 问题

监督微调就是在另一个窗口上做预训练（第 5 章与第 28 章）。那么这些窗口从哪里来，什么样的指令-回答对
来源才算可用？

本章是一章路线章：它引用来源、写明约定；**它没有在这里跑过**。TinyLLM 第二阶段的数据还没有造出来，本书
也没有任何模型被微调过。本章能做的是把设计决定摆出来，并指出仓库里**已经存在**的那部分。

## 先建立直觉

三个问题决定数据的形状，而它们相互独立：对从哪里来、怎么过滤、许可能干什么。图 27-1 画出了这条流水线，
并把三个真实来源并排放在一起。

<figure>
{{#include ../../../figures/27-1-where-sft-data-comes-from.zh.svg}}
</figure>

图 27-1 · SFT 数据从哪里来：原始来源 → 过滤与格式化 → 指令-回答对，三个来源并排——LIMA 的
{{num:lit.lima.examples}} 条人工精选例子、HuggingFaceTB/smol-smoltalk 的 {{num:lit.smoltalk.rows}} 行合
成数据（apache-2.0），以及 TinyLLM 保留的 {{num:splits.reserved.stories}} 行（CDLA-Sharing-1.0，第二阶
段，未跑）

*人工精选。* LIMA（Zhou 等，2023）用 {{num:lit.lima.examples}} 条精心挑选的提示与回答训练了一个 65B 的
模型，发现这足以解锁指令跟随；“more is more”的反面那个结果就是它。教训的意思并不是“任何任务一千条就够了”：
**第一批**挑选得当的对的边际价值极大，它们教会格式与回答风格，而这正是第 25 章说基础模型缺的东西。
精选意味着每一对都被人（或同一份评分标准）判断过。

*合成。* smol-smoltalk 是本书参考文献里的开源例子：{{num:lit.smoltalk.rows}} 行会话，由教师模型生成，为
1B 以下的小模型构建（SmolLM2 作者，Allal 等 2025），以 apache-2.0 发布。它站在 LIMA 的对极：当答案由教师
模型生成时，数量很便宜，而小模型需要很多格式例子才学得会一种格式。它也是这张图里许可最清楚的来源，这
是设计特点而非巧合：合成数据可以按作者能说清的条款生成。

*从自己的语料派生。* TinyLLM 的路线图说得很直白：第二阶段是“SFT on C-11M using template instruction
pairs derived from the corpus; the `runs/archive/c11m-v0.1.pt` checkpoint is the intended starting
point.”。对的来源就是基础模型读过的同一份 TinyStories 语料（第 12 章），经模板变成问题与回答。而保留的行 5,000–9,999、那 {{num:splits.reserved.stories}} 条预训练不许
看见的故事（第 13 章）是留给这次微调**评估**用的（由 `TinyLLM-plan` PLAN §6 的第一阶段→第二阶段
契约规定），不是它的训练对。这是字节上最便宜的
选项，也是与本书自身证据联系最紧的选项；同时它的范围最窄：故事能告诉你模型能模仿什么，而不是它能回答答
案不在语料里的问题（第 25 章的知识点）。

一对不一定只有一轮。会话是一串消息（smol-smoltalk 的 `messages` 列里会话长度从 2 条到 58 条不等），多轮模
板每轮重复一次角色块（第 26 章的格式重复 k 次），掩码给每个助手轮计分、跳过每个用户轮。多轮数据每例更贵
（要付更多角色词元），也教得更多（第二个回答依赖第一个的对话）。合会话数据集通常多轮的原因就在这里：教师
模型随手就能生成一个跟进问题，人工精选做不了四十六万次。对 TinyLLM 第二阶段来说，从故事派生的自然单位
是一句提问加一篇故事作回答：一轮、一个回答，最便宜的形状。

过滤阶段之前有两个设计选择，都在来源自己的卡片上看得见。第一是**谁写了回答**：人（LIMA）、教师模型
（smol-smoltalk），还是把语料本身变成问题（TinyLLM 的计划）。第二是**问题覆盖什么**：任务、开放对话，还
是故事生成。手工精选以每例的覆盖度为目标，因而小；合成集以格式覆盖为目标，因而大；语料派生集以许可、以
与基础模型自身数据的一致性为目标（模型本来就读得懂语料，所以一篇模板化的故事是它能模仿的回答），代价是
任务多样性。


质量过滤有两种口味。启发式过滤便宜且可核对：最小/最大长度、角色交替、重
复、以及与评估切分的污染检查。模型式过滤（用一个判分模型给回答打有用性或正确性分）昂贵、本身受所用判分
器偏见影响、难以复现；而合成来源的“质量”正是这样被定义的。对像 TinyLLM 第二阶段这样一轮、语料派生的
集合，启发式就是全部过滤：回答是一篇已经过语料自己的清洗（第 12 章）的故事，模板是固定的（第 26 章），
污染风险则靠构造控制——保留的行从未进过预训练。

*过滤*阶段是三种来源变得平等的地方。每个来源在它的行能算作一对之前都要过同样的检查：角色交替（第 26 章
的模板，微调两侧都要完全一致）、长度（太短没有回答，太长撑破 512 词元的窗口）。重复与近似重复（重复的一
对就是被加重权的一对）、对评估切分的污染（含验证故事的配对就是泄漏）以及许可那一列，也都要过。最后一项
不是记账：
TinyLLM 派生对的语料是 CDLA-Sharing-1.0，要署名；而 smol-smoltalk 是 apache-2.0。一对会把来源的许可带
进微调后模型的分布，而这是有人在训练之前就必须做的决定，不是训练之后再补的事。

再往细里说，过滤的每条检查都在表达一种具体的失败。长度太短：一个只有两三个词元的回答对损失几乎没贡
献，却占了模板的词元；长度太长：一个超过窗口的对话会被截断，截断点两侧的角色可能就配错了。角色交替：模
板写错一个冒号（`Assistant:` 写成 `Assistant :`）就会让整份数据变成模型没见过的格式，而这件事不会在损失
上报警，它只是让微调看起来没用。重复：若某句话在语料里常见，模板生成的对也会重复它，于是它被反复计分；
去重是按文本哈希还是按近似相似度，决定了这种偏差的大小。污染：评估用验证切分，微调数据里若混进验证故
事，验证数就会好看而不可信；TinyLLM 的保留行制度（第 13 章）就是为了从构造上排除这一类。

## 公式

一份 SFT 数据集是若干对加一个掩码（第 28 章）。数清它真正训练了什么，是三个求和：

$$ N\_{\text{scored}} = \sum\_{i=1}^{n\_{\text{pairs}}} \left(|\text{prompt}\_i| \\, 0 + |\text{response}\_i|\right), \qquad \text{epochs} = \frac{\text{steps} \times \text{batch} \times \text{block}}{N\_{\text{scored}}} $$

第一个求和就是掩码的算术：提示词元贡献 0，回答词元各算一次。第二个与预训练同一条预算算术（第 9 章），
只是把语料换成被计分的词元。对的长度之所以要紧，也在这里：{{num:lit.lima.examples}} 条每条 200 个回答词元
的样本是二十万个被计分词元，在本书的批大小下只有几步。所以 LIMA 量级的运行是很少几个 epoch，风险是**把
这些对过拟合**，不是欠训练（第 29 章讲 SFT 损失骤降这个诊断）；{{num:lit.smoltalk.rows}} 行、每行几百词
元就是几亿个被计分词元的语料，而这是另一个方向：那里一两个 epoch 才是正常日程。

数据改变不了损失的**形式**：仍然是回答位置上的 $-\ln p$，仍然由对中的计数估计。回答全是同一种风格的数
据只教一种风格；回答里从不说“我不知道”的数据教不会模型说“我不知道”。图 27-1 里的许可与来
源列要和规模并列，原因就在这里：它们约束你被允许往那个求和里放什么。

## 在 TinyLLM 里看哪里

三样东西存在，一样不存在。`README.md` 的路线图带着上面引过的那句第二阶段；同一个文件的数据注记写了切分
（“rows 0-4,999 test, 5,000-9,999 reserved for Phase 2, 10,000-19,999 val, 20,000+ train”），而
`data/manifest.json` 把它记成机器数据：`row_splits.reserved = [5000, 10000)`，配
`reserved_rows_skipped` {{num:splits.reserved.stories}}（第 13 章）。`tinyllm/model.py` 的 `cross_entropy`
接受 `ignore_index=-1`（SFT 公式需要的掩码已经在损失里），而且
`tests/test_model.py::test_masked_labels_ignore_index` 把它钉住了：前缀位置标签设成 -1，这些位置就不影响
损失（第 28 章的 E6 玩具是同一事实的算术面）。`tinyllm/train.py` 有 `--init-from` 与
`init_from_checkpoint()`：加载检查点权重、先核对配置与分词器 sha 才允许从第 0 步开始：这是第二阶段
的入口，而它会拒绝分词器不匹配（第 14 章的身份规则在尽职）。

不存在的是：任何指令对、任何模板函数、任何 `sft.py`、任何第二阶段报告。仓库对此很诚实：README 自己
写的是 “out of scope for v0.1”。所以本章描述的是一份带契约的计划，而路线章被允许做的正是这种事，这也是为什
么它表里没有一项背后有实验。

还有一件要提前想清楚的事：第二阶段真正要新写的代码并不多。它们是：一个模板函数（把“问题 + 故事”拼成第 26 章的
字符串）、一个把保留行渲染成 `.jsonl` 或 `.bin` 的脚本、一个把提示位置标成 `labels = -1` 的数据加载器，
以及一份报告（第 29 章会说它该长什么样）。训练循环、优化器、损失、评估协议全都复用：`train.py` 的
`--init-from` 只换权重起点，`evaluate.py` 的协议与 `add_bpb` 对微调后的模型照旧适用；虽然“好”的含义变
了，这一点第 29 章会专门说；到那时它会用一份实测报告来对照。

## 动手环节

从仓库本身读出这份契约，不用训练、不用联网：

```
python3 -c "import json; d=json.load(open('data/manifest.json')); print(d['row_splits']['reserved'], d['reserved_rows_skipped'])"
```

它印出保留区间的范围与跳过了多少行；然后读 `README.md` 的路线图与 `tests/test_model.py` 里的掩码测试。
练习是在纸上决定：图 27-1 的三个来源里，你会用哪一个做 TinyLLM 第二阶段，以及第一步之前要查什么？站得
住的答案会点出模板（第 26 章）、对的来源（从语料派生的模板对，而不是保留行：那是第二阶段的评估集）、掩码（提示上 `labels = -1`）、初始检查点
（`--init-from runs/archive/c11m-v0.1.pt`）以及派生对的语料的许可，再加上污染检查。

一点算术让这个选择更具体。{{num:lit.lima.examples}} 对、每对约两百个回答词元，是二十万个被计分词元，在
本书 64×512 的批下，每个 epoch 大约六步优化（第 9 章的每步词元数）。同样的预算放到
{{num:lit.smoltalk.rows}} 对上，就是几亿个被计分词元的语料。从保留行派生的
{{num:splits.reserved.stories}} 对集落在中间：小到能过好几个 epoch，大到几百步也不是故事的全部。

## 三条常见误解

**误解一：“SFT 数据越多越好”。** 这张图的两极都站得住：LIMA 里 {{num:lit.lima.examples}} 条精选对解
锁了指令跟随，而 {{num:lit.smoltalk.rows}} 行合成数据才是 1B 以下模型的 SFT 配方实际用的量。错的是把规模
当唯一坐标：十万条模板化故事只教故事格式（“派生”那个来源正被这样限制），而一千条手挑的对教格式与风格，
但覆盖面窄。

**误解二：“合成数据是免费的”。** 它生成起来便宜，但并不免除约束：教师模型的条款适用，教师模型的错误
会变成学生的习惯，而这些对可能漏进你本想留着的基准（污染是过滤阶段，不是脚注）。smol-smoltalk 的
apache-2.0 许可也是它价值的一部分；一份没有写许可的合成集，就没有你能填的许可列。

**误解三：“我们自己的语料随便用”。** TinyLLM 的语料是 `karpathy/tinystories-gpt4-clean`，仓库的许可行
写着 “Dataset: TinyStories family, CDLA-Sharing-1.0 (attribution required)”，拿它做对仍然带着署名要求；
而保留行之所以存在，正是为了让从它们里抽出的对不是模型已背过的预训练行（第 24 章的探针就是查这件事的）。

### 自测

1. 说出图 27-1 的三个来源，并各写一条另外两个没有的性质。
2. 那保留区的 {{num:splits.reserved.stories}} 行是为谁留的？为什么对不能从它们里抽？
3. `tinyllm/` 哪一行实现了掩码？哪个测试把它钉住？
4. 写出公式里的两个求和，并说明每一个告诉了你日程的什么。
5. 一位同事提议用 LIMA 的 {{num:lit.lima.examples}} 对作为第二阶段数据集。第 29–30 章计划里的哪个评估
   会告诉你它有没有用？你会留出什么？

## 本章用到的证据

| 量 | 取值 | 来源 |
|---|---|---|
| LIMA：精选例子数 | {{num:lit.lima.examples}} | Zhou 等 2023，arXiv:{{num:lit.lima.arxiv}} |
| smol-smoltalk：行数（train + test） | {{num:lit.smoltalk.rows}}（train {{num:lit.smoltalk.train}}） | HuggingFaceTB/smol-smoltalk 数据集卡片，apache-2.0，arXiv:{{num:lit.smoltalk.arxiv}} |
| TinyLLM 为第二阶段保留的行 | {{num:splits.reserved.stories}} | `data/manifest.json` 的 `row_splits.reserved`；`reports/2026-03-21-splits.md` |
| 第二阶段计划 | 在 C-11M 上做 SFT，语料派生的模板对，`--init-from` 起点 | `README.md` 路线图 |
| 掩码 | `cross_entropy(..., ignore_index=-1)` | `tinyllm/model.py`；`tests/test_model.py::test_masked_labels_ignore_index` |
| 初始检查点接口 | `--init-from`、`init_from_checkpoint()` | `tinyllm/train.py` |
| 语料许可 | CDLA-Sharing-1.0（要求署名） | `README.md` 许可行；第 12 章 |
| 运行状态 | 未在这里跑——第二阶段 “out of scope for v0.1” | `README.md`；`PLAN.md` §6 |
