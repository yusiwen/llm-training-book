<!--
status: draft
kind: measured
evidence: reports/2026-12-24-sft-bins.md; experiments/E7_sft_contract.py; configs/sft-checklist.yaml; data/manifest.json (sft block); scripts/build_sft_data.py
-->

# 27 · SFT 数据从哪里来

## 问题

监督微调就是在另一个窗口上做预训练（第 5 章与第 28 章）。那么这些窗口从哪里来，什么样的指令-回答对来源才算可用？

TinyLLM 第二阶段的数据现在造出来了。`scripts/build_sft_data.py` 把语料渲染成带模板的对、记进清单，并把保留行留给评估集；读这些对的微调是第 29 章与第 38 章。本章做的是把设计决定摆出来——对从哪里来、怎么过滤、许可能干什么——并报告造出来的数据实际是什么。

## 先建立直觉

三个问题决定数据的形状，而它们相互独立：对从哪里来、怎么过滤、许可能干什么。图 27-1 把这条流水线画出来，并把三个真实来源并排放在一起：LIMA 的 {{num:lit.lima.examples}} 条人工精选例子、HuggingFaceTB/smol-smoltalk 的 {{num:lit.smoltalk.rows}} 行合成数据（apache-2.0），以及 TinyLLM 从语料派生的对（CDLA-Sharing-1.0），其 held-out 集来自那 {{num:splits.reserved.stories}} 行保留行。

<figure>
{{#include ../../../figures/27-1-where-sft-data-comes-from.zh.svg}}
</figure>

图 27-1 · SFT 数据从哪里来：原始来源 → 过滤与格式化 → 指令-回答对，三个来源并排——LIMA 的 {{num:lit.lima.examples}} 条人工精选例子、HuggingFaceTB/smol-smoltalk 的 {{num:lit.smoltalk.rows}} 行合成数据（apache-2.0），以及 TinyLLM 从语料派生的对（CDLA-Sharing-1.0），held-out 集取自 {{num:splits.reserved.stories}} 行保留行

*人工精选。* LIMA（Zhou 等，2023）用 {{num:lit.lima.examples}} 条精心挑选的提示与回答训练了一个 65B 的模型，发现这足以解锁指令跟随；“more is more”的反面那个结果就是它。教训并不是“任何任务一千条就够了”：**第一批**挑选得当的对的边际价值极大，它们教会格式与回答风格，这正是第 25 章说基础模型缺的东西。

*合成。* smol-smoltalk 是本书参考文献里的开源例子：{{num:lit.smoltalk.rows}} 行会话，由教师模型生成，为 1B 以下的小模型构建（SmolLM2 作者，Allal 等 2025），以 apache-2.0 发布。它站在 LIMA 的对极：答案由教师生成时数量很便宜，而小模型需要很多格式例子才学得会一种格式。它也是这张图里许可最清楚的来源。

*从自己的语料派生。* TinyLLM 的第二阶段兑现了路线图写的那句：“SFT on C-11M using template instruction pairs derived from the corpus; the `runs/archive/c11m-v0.1.pt` checkpoint is the intended starting point.”。对的来源就是基础模型读过的同一份 TinyStories 语料（第 12 章），经第 26 章的模板变成问题与回答。builder 是确定性的：问题从故事第一句切出来（有主语短语就用它，否则用开头一行的引语），再按每行种子从四种固定句式里选，没有人手写问题。保留行 5,000–9,999、那 {{num:splits.reserved.stories}} 条预训练不许看见的故事（第 13 章），留给这次微调的**评估**——从不做训练对。它们变成 held-out 文件：{{num:sft.data.heldout_pairs}} 对（{{num:sft.data.heldout_scored}} 个计分词元，其中 {{num:splits.reserved.stories}} 行里有 {{num:sft.data.heldout_dropped}} 行因整对放不进 512 词元窗口被丢掉）。这是字节上最便宜、与本书自身证据联系最紧的选项；也是范围最窄的：故事能告诉你模型能模仿什么，而不是它能回答答案不在语料里的问题（第 25 章的知识点）。

一对不一定只有一轮。会话是一串消息（smol-smoltalk 的 `messages` 列里会话长度从 2 条到 58 条不等），多轮模板每轮重复一次角色块（第 26 章的格式重复 k 次），掩码给每个助手轮计分、跳过每个用户轮。多轮数据每例更贵，也教得更多（第二个回答依赖第一个的对话）。对 TinyLLM 第二阶段来说，从故事派生的自然单位是一句提问加一篇故事作回答：一轮、一个回答，最便宜的形状。

过滤阶段之前有两个设计选择，都在来源自己的卡片上看得见。第一是**谁写了回答**：人（LIMA）、教师模型（smol-smoltalk），还是把语料本身变成问题（TinyLLM 的实际选择）。第二是**问题覆盖什么**：任务、开放对话，还是故事生成。手工精选以每例的覆盖度为目标，因而小；合成集以格式覆盖为目标，因而大；语料派生集以许可、以与基础模型自身数据的一致性为目标，代价是任务多样性。

质量过滤有两种口味。启发式过滤便宜且可核对：最小/最大长度、角色交替、重复、以及与评估切分的污染检查。模型式过滤（用一个判分模型给回答打有用性或正确性分）昂贵、本身受判分器偏见影响、难以复现。对像 TinyLLM 第二阶段这样一轮、语料派生的集合，启发式就是全部过滤：回答是一篇已经过语料清洗（第 12 章）的故事，模板是固定的（第 26 章），污染风险则靠构造控制——保留的行从未进过预训练。

*过滤*阶段是三种来源变得平等的地方。每个来源在它的行能算作一对之前都要过同样的检查：角色交替（第 26 章的模板，微调两侧都要完全一致）、长度（太短没有回答，太长撑破 512 词元的窗口）、重复与近似重复（重复的一对就是被加重权的一对）、对评估切分的污染（含验证故事的配对就是泄漏）以及许可那一列。造出来的 TinyLLM 对把长度与去重规则落得很实：回答至少 64 词元，整轮最多 512 词元，故事按 sha256 去重，训练行从 20,000 起，不会与保留区重叠。第一版构建从 60,000 条候选行里得到 20,000 对（{{num:sft.data.scored20k}} 个计分词元）；更大的变体从 320,000 条候选里得到 {{num:sft.data.pairs100k}} 对（{{num:sft.data.scored100k}} 个计分词元），并把其中 {{num:sft.data.dev_pairs}} 对切成 dev 文件供调参。最后一项不是记账：TinyLLM 派生对的语料是 CDLA-Sharing-1.0，要署名；而 smol-smoltalk 是 apache-2.0。一对会把来源的许可带进微调后模型的分布，而这是训练之前就必须做的决定。

数据构建的可复现性也写进了清单：每次构建固定种子、固定模板与 builder，两个 sha256 都在 `sft` 块里，所以换了模板或改了过滤规则，旧文件与旧哈希立刻对不上，读者能看出是哪一处动过。`--tag 100k` 走的是同一份 builder 与同一套过滤，只是多读了 260,000 条候选；它另外把一部分训练行切成 dev 文件，让调参有一个不碰 held-out 的内部尺子（第 29 章的两次扫描只用 dev 就做出了决定）。

## 公式

一份 SFT 数据集是若干对加一个掩码（第 28 章）。数清它真正训练了什么，是三个求和：

$$ N\_{\\text{scored}} = \\sum\_{i=1}^{n\_{\\text{pairs}}} \\left(|\\text{prompt}\_i| \\\\, 0 + |\\text{response}\_i|\\right), \\qquad \\text{epochs} = \\frac{\\text{steps} \\times \\text{batch} \\times \\text{block}}{N\_{\\text{scored}}} $$

第一个求和就是掩码的算术：提示词元贡献 0，回答词元各算一次。第二个与预训练同一条预算算术（第 9 章），只是把语料换成被计分的词元。对的长度之所以要紧，也在这里：{{num:lit.lima.examples}} 条每条 200 个回答词元的样本是二十万个被计分词元，在本书的批大小下只有几步。所以 LIMA 量级的运行是很少几个 epoch，风险是**把这些对过拟合**，不是欠训练；{{num:lit.smoltalk.rows}} 行、每行几百词元就是几亿个被计分词元的语料，而这是另一个方向：那里一两个 epoch 才是正常日程。

数据改变不了损失的**形式**：仍然是回答位置上的 $-\\ln p$，仍然由对中的计数估计。回答全是同一种风格的数据只教一种风格；回答里从不说“我不知道”的数据教不会模型说“我不知道”。图 27-1 里的许可与来源列要和规模并列，原因就在这里：它们约束你被允许往那个求和里放什么。

## 在 TinyLLM 里看哪里

构建是一个脚本加清单里的一个块。`scripts/build_sft_data.py build` 写出 jsonl 文件，并把 `sft` 块追加进 `data/manifest.json`（schema 1；这个块挨着 `row_splits`，那里早已写着保留区间 `[5000, 10000)` 与跳过数 {{num:splits.reserved.stories}}，第 13 章）。这个块记下模板 v{{num:sft.template.version}} 与它的 sha256、builder 的 sha256，以及每个对文件的 sha256、对与计分词元的体量、来源行范围。`--check` 会重新哈希每个文件并重读每个行号，所以事后被改过的 jsonl 会让检查变红。它沿用的是第 26 章的模板词汇：`tinyllm/sft.py` 的 `turn_ids` 在 `Assistant:` 角色片之后切开渲染好的轮，`make_example` 把一对变成 512 槽的 `(x, labels)`、提示一侧全掩掉——这条算术由 `tests/test_sft_data.py` 与 `tests/test_sft_mask.py` 钉住。`tinyllm/model.py` 的 `cross_entropy` 接受 `ignore_index=-1`；`tinyllm/sft.py` 通过 `--init-from` 加载 `runs/archive/c11m-v0.1.pt` 的权重（新优化器、核对分词器 sha 才从第 0 步开始，第 14 章的身份规则在尽职）。

清单里的 `sft` 块与 `row_splits` 挨着，这意味着任何一个查切分的读者，读到的保留区间与跳过数仍然与第一阶段完全一致；阶段二只做了追加，没有改旧字段。`scripts/build_sft_data.py check` 与 `tests/test_sft_data.py` 一起守这两件事：前者重算盘上的哈希与行号，后者用构造的小语料测模板、掩码与去重规则。

造出来的数据**没有**什么也值得说：每一对都是一轮、一篇故事；没有 LIMA 式精选任务，没有多轮对话，也没有拒绝对，因为语料里就没有这些。每对带的问题由它故事的第一句派生，所以答案的一部分已经在提示里给了提示——这对学格式没问题，也是第 29 章的 held-out 损失落在那个位置的原因，但它不是开放式问答的测试。

一行真实 SFT 数据（三个字段）与一行真实偏好对（七个字段）印在附录 I 第 3、5 节。

## 动手环节

从仓库本身检查造出来的数据，不用训练、不用联网：

```
python3 -c "import json; d=json.load(open('data/manifest.json'))['sft']; print(d['train']['pairs'], d['train']['scored_tokens'], d['heldout']['pairs'])"
python3 scripts/build_sft_data.py check
```

第一行对第一版构建印出 {{num:sft.data.pairs20k}}、{{num:sft.data.scored20k}}、{{num:sft.data.heldout_pairs}}；第二条重新哈希每个文件并印出 `sft manifest OK`。读 `scripts/build_sft_data.py` 的过滤规则（最短回答长度、512 词元窗口、sha256 去重、行范围）与 `tests/test_sft_data.py` 里的掩码测试。练习是在纸上决定：图 27-1 的三个来源里，你会用哪一个做 TinyLLM 第二阶段，以及第一步之前要查什么？站得住的答案会点出模板（第 26 章，版本 {{num:sft.template.version}}）、对的来源（训练区故事，第 20,000 行起——不是保留行，那是评估集）、掩码（提示上 `labels = -1`）、初始检查点（`--init-from runs/archive/c11m-v0.1.pt`）以及派生对的语料的许可，再加上污染检查。

一点算术让这个选择更具体。{{num:lit.lima.examples}} 对、每对约两百个回答词元，是二十万个被计分词元，在本书 64×512 的批下，每个 epoch 大约六步优化（第 9 章的每步词元数）。同样的预算放到 {{num:lit.smoltalk.rows}} 对上，就是几亿个被计分词元的语料。造出来的集合落在中间：{{num:sft.data.pairs20k}} 对、{{num:sft.data.scored20k}} 个计分词元，每个 epoch 八十多步优化（{{num:sft.data.scored20k}} 除以 32,768）；{{num:sft.data.pairs100k}} 那个变体是 {{num:sft.data.scored100k}} 个计分词元，大五倍。保留那 {{num:splits.reserved.stories}} 行不在这笔求和里：它们是评估集（第 13 章定了的）。

## 常见误解

**误解一：“SFT 数据越多越好”。** 这张图的两极都站得住：LIMA 里 {{num:lit.lima.examples}} 条精选对解锁了指令跟随，而 {{num:lit.smoltalk.rows}} 行合成数据才是 1B 以下模型的 SFT 配方实际用的量。错的是把规模当唯一坐标。实测的梯子把它限制住了：五倍的对（{{num:sft.data.pairs20k}} → {{num:sft.data.pairs100k}}）只把 held-out 对损失从 {{num:sft.r0.heldout}} 推到 {{num:sft.d1.heldout}}，而在同一批对上把 epoch 翻倍反而让 dev 损失变差（第 29 章）。十万条模板化故事只教故事格式（“派生”那个来源正被这样限制），而一千条手挑的对教格式与风格，但覆盖面窄。

**误解二：“合成数据是免费的”。** 它生成起来便宜，但并不免除约束：教师模型的条款适用，教师模型的错误会变成学生的习惯，而这些对可能漏进你本想留着的基准（污染是过滤阶段，不是脚注）。smol-smoltalk 的 apache-2.0 许可也是它价值的一部分；一份没有写许可的合成集，就没有你能填的许可列。

**误解三：“我们自己的语料随便用”。** TinyLLM 的语料是 `karpathy/tinystories-gpt4-clean`，仓库的许可行写着 “Dataset: TinyStories family, CDLA-Sharing-1.0 (attribution required)”，拿它做对仍然带着署名要求。保留行之所以存在，是为了给第二阶段的评估留一块预训练没看过的干净尺子，不是拿来抽训练对的：训练对出自训练区的故事，而保留行从没进过预训练，留出指令那一路评估才不被记忆污染（第 24 章的探针查的正是训练区那份记忆）。

### 自测

1. 说出图 27-1 的三个来源，并各写一条另外两个没有的性质。
2. 那保留区的 {{num:splits.reserved.stories}} 行是为谁留的？为什么对不能从它们里抽？
3. `tinyllm/sft.py` 里哪个函数构造一对的标签，哪个测试钉住提示掩码？
4. 写出公式里的两个求和，并说明每一个告诉了你日程的什么。
5. 一位同事提议用 LIMA 的 {{num:lit.lima.examples}} 对作为这份语料的第二阶段数据集。哪个评估（第 31 章）会告诉你它有没有用？你会留出什么？

## 本章用到的证据

| 量 | 取值 | 来源 |
|---|---|---|
| LIMA：精选例子数 | {{num:lit.lima.examples}} | Zhou 等 2023，arXiv:{{num:lit.lima.arxiv}} |
| smol-smoltalk：行数（train + test） | {{num:lit.smoltalk.rows}}（train {{num:lit.smoltalk.train}}） | HuggingFaceTB/smol-smoltalk 数据集卡片，apache-2.0，arXiv:{{num:lit.smoltalk.arxiv}} |
| TinyLLM 为第二阶段保留的行 | {{num:splits.reserved.stories}} | `data/manifest.json` 的 `row_splits.reserved`；`reports/2026-03-21-splits.md` |
| 第二阶段构建 | 在 C-11M 上做 SFT，模板 v{{num:sft.template.version}} 语料派生对，`--init-from` 起点 | `scripts/build_sft_data.py`；`configs/sft-c11m.yaml`；`README.md` |
| 对文件：训练 20k / 100k、dev、held-out | {{num:sft.data.pairs20k}} / {{num:sft.data.pairs100k}}；{{num:sft.data.dev_pairs}}；{{num:sft.data.heldout_pairs}} | `experiments/E7_sft_contract.py`；`data/manifest.json` `sft` 块 |
| 计分词元：20k / 100k；held-out | {{num:sft.data.scored20k}} / {{num:sft.data.scored100k}}；{{num:sft.data.heldout_scored}} | 同上 |
| 因窗口被丢掉的保留行 | {{num:sft.data.heldout_dropped}}（从 {{num:splits.reserved.stories}} 到 {{num:sft.data.heldout_pairs}}） | 同上 |
| 掩码 | `turn_ids`、`make_example`；`cross_entropy(..., ignore_index=-1)` | `tinyllm/sft.py`；`tinyllm/model.py`；`tests/test_sft_mask.py` |
| 初始检查点接口 | `--init-from`、`init_from_checkpoint(..., expected_tokenizer_sha256=...)` | `tinyllm/train.py`；`tinyllm/sft.py` |
| 语料许可 | CDLA-Sharing-1.0（要求署名） | `README.md` 许可行；第 12 章 |
| 运行状态 | 已构建（v0.2.0）；SFT 运行与结果在第 29、38 章 | `reports/2026-12-23-sft-c11m.md`；`reports/2026-12-24-sft-d26m-2b-100k.md` |
