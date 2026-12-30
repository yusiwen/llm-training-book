<!--
status: draft
kind: demo
evidence: reports/2026-03-21-splits.md; docs/data-notes.md; data/manifest.json; tests/test_dataset.py
-->

# 12 · 语料与它的模板

## 问题

一个模型是对它那份数据的押注。TinyLLM 的语料里到底有什么，而一份由模板化儿童故事组成的语料，又为什么能让一个只有 {{num:a260k.params.total}} 个参数的模型说出任何像样的话？

## 先建立直觉

2026-03-14 项目换了语料：从 `roneneldan/TinyStories`（Era A）换成 `karpathy/tinystories-gpt4-clean` （Era B），即一份 673 MB 的 parquet，{{num:splits.total.rows}} 行，切分**按行号**定义，而不是靠打乱文件。README 一句话说清：第 0 到 4,999 行是 test，5,000 到 9,999 留给 Phase 2，10,000 到 19,999 是 validation，20,000 以后是 train；并且补一句，旧时代的报告留在它们自己的验证集上，逐字节不可比。 2026-03-21 那份报告把数字钉住：

| 切分 | 行 | 故事数 | 字节 | tok512 词元 | 词元/字节 |
|---|---|---|---|---|---|
| test | 0–4,999 | {{num:splits.test.stories}} | {{num:splits.test.bytes}} | {{num:splits.test.tokens}} | {{num:splits.test.tpb}} |
| reserved | 5,000–9,999 | {{num:splits.reserved.stories}} | 第一阶段不落盘；阶段二的 held-out 对 | — | — |
| val | 10,000–19,999 | {{num:splits.val.stories}} | {{num:splits.val.bytes}} | {{num:splits.val.tokens}} | {{num:splits.val.tpb}} |
| train | 20,000–2,732,633 | {{num:splits.train.stories}} | {{num:splits.train.bytes}} | {{num:splits.train.tokens}} | {{num:splits.train.tpb}} |

表里有三件事可以读出来。第一，四个行段正好拼满：{{num:splits.test.stories}} 加 {{num:splits.reserved.stories}} 加 {{num:splits.val.stories}} 加 {{num:splits.train.stories}} 就是 {{num:splits.total.rows}} 行总数，而“reserved”那一段是第一阶段**数了但跳过**的：它的存在是为了让后面的阶段有一份谁都没碰过的切分（第 13 章）。阶段二后来第一次读了它，而且只读进 held-out 对文件：从 {{num:splits.reserved.stories}} 行里得到 {{num:sft.data.heldout_pairs}} 对（其中 {{num:sft.data.heldout_dropped}} 行因整对放不进 512 词元窗口被丢掉；第 27 章）。第二，大小同时用故事数、字节和词元三种单位给出，因为同一份切分挑两副担子：**训练水库**（两百七十万条训练故事）与**尺子**（{{num:splits.val.stories}} 条验证故事， {{num:splits.val.bytes}} 字节，Era B 的每个 bpb 都拿它做分母）。第三，语料本身是什么？TinyStories 是一批由大模型合成（GPT-3.5 时代）的儿童短篇，`gpt4-clean` 是后来由 GPT-4 重新清洗过的一版；本项目的这份是 673 MB 的 parquet，修订号 `0397e27157956705a0260709da3095bb9c43d6a7`， `reports/2026-03-21-splits.md` 开头就把数据集、大小、sha256 与修订号列全，并在行尾补一句设备说明：这些计数是在 DGX Spark 的 CPU 上做的核对。一个只在文本上做切分的步骤也要写明出处，是因为下一章的切分、以及后面所有以“验证集字节数”为分母的指标，都建立在“这确实是哪一批字节”之上。

三个 `tokens/byte` 几乎贴在同一点上（{{num:splits.train.tpb}}、{{num:splits.val.tpb}}、{{num:splits.test.tpb}}）：三段是同一份文本分布的各自独立抽样，所以尺子量的是与训练同类的文本，切分之间若出现 bpb 差，那个差说的是模型，不是“验证集更简单”。

报告还印了那句让 test 切分真正值钱的话：**切分大小在训练之前冻结，任何模型选择都不能在一次性 v0.1 评估之前碰 test**。测试集只有在还没人看过的时候才是测试集。

按行号切而不是把文件打乱切成九比一，是因为行号稳定：同一段行号在每次检出、每份报告、每台机器上指的都是同一批故事，不依赖打乱种子或文件顺序。它也才让第四段成为可能：一个在后续阶段之前谁都不许碰的区块；而且让验证集可以被一句话说清：“第 10,000 到 19,999 行”就是完整规格。代价是语料作者的排序得被信任为近似随机；上面那三个词元/字节数就是这份信任的验证：如果三段是从偏斜的排序里抽的，它们不会齐齐落在千分之一之内。

现在打开一个故事，因为本章后半段就住在那里。图 12-1 把一个典型的 TinyStories 故事写成它本质上的大部分模样：一个带空的模板。

<figure>
{{#include ../../../figures/12-1-the-template-is-the-teacher.zh.svg}}
</figure>

图 12-1 · 一个 TinyStories 故事写成模板：五行骨架、一小池名字与开场、现成的结尾——一个 260K 模型能装进的形状

这个语料里的一个故事大约是这样：“Once upon a time, there was a little girl named Lily. She loved to play with her toys and eat yummy food. One day, Lily found a big, red apple in her yard. She was so happy and wanted to eat it right away. Lily's mom saw her with the apple and said, 'Lily, you can have the apple if you share with your brother, Tom.' Lily thought about it and decided to share the apple with Tom.” 其中有多少是家具：开场的套句、名字、那句 “One day” 的转折、带出处的引语、带道理的结尾句。把空填上另一个名字、另一个东西，就是另一个故事。这也是模型要学会做的事。

看看固定骨架对一个小模型意味着什么。语料的开场就那么几种写法（“Once upon a time, there was a little girl named …”），名字就那么几个（Lily、Tim、Sue、Tom、Mia），事件行一个形状（“One day, …”），对话一个形状，结尾则是两个空加一句道理。一个 {{num:a260k.params.total}} 参数的模型学不会英语；它能学会这个。模板就是老师：语料把“语言”约简成一小撮反复出现的套路加一个填空任务，这就是为什么连一个 260K 模型都能产出合乎语法的句子：它学会的是形状，不是语言。

让模型能说话的那份规律性，也正是让它成为背诵者的东西，而项目从 Era A 起就量过这件事。 `docs/data-notes.md` 记着 2024-06-08 的记忆探针结果：{{num:notes.probe.samples}} 个贪心样本**每一个**都复现了训练集里 {{num:notes.probe.min_run}} 到 {{num:notes.probe.max_run}} 个词元的连续串，最长 {{num:notes.probe.max_run}} 个词元，而且往往就是开场那一行，也就是选择最少的那部分。所以在这份语料上一个好的验证分数，**有一部分**是对现成套句的记忆；笔记把这点写在质量警示里，第 24 章会把这个问题正式接过去（2026-06-13 的探针重新测它）。在本书这个位置，诚实的话是：模板既是一个极小模型能说话的缘由，也是它的评估需要旁边陪一个记忆探针的缘由。

关于这份语料的历史，还有两件事要一并说。Era A 的语料 `roneneldan/TinyStories`（GPT-3.5 时代）带着一个预处理脚本发现的真实缺陷：它的验证文件里有 {{num:notes.leak.dropped}} 个故事**逐字**出现在训练文件里，约占 {{num:notes.val.stories}} 条验证故事的三成。修法是把这 6,601 条从**训练**集里删掉（而不是从验证集删），并且 `tests/test_dataset.py` 在这个删除被撤掉时会失败。于是 Era A 的训练集有 {{num:notes.train.stories}} 条故事（删除之后是 2,112,888 条），而 Era A 的验证尺子（{{num:era_a.val.tokens}} 词元）在大小与文本上都与 Era B 的不是同一把。这就是为什么第 10 章 `std` 那一行坚持每份报告都要写清单哈希：两个时代的 bpb 不在同一把尺上，而 GPT-4 清洗过的语料是另一批数据，不是换了个名字。

模板还不止影响学不学得会，它同时决定了你会**学到什么**。同几副骨架反复出现，模型最容易记住的正是选择最少的地方：名字、开场、转折句；而故事彼此不同的地方（那个事件、那句引语的下半截）选择最多、样本最稀，模型在那里最容易写出“看起来像、其实不是”的句子。第 24 章的记忆探针会用一个可数的办法把这两类内容分开：给一段生成，去训练集里找与它重合的最长连续串。开场的串长、事件的串短，那就是“背下来的”与“自己编的”的分界。模板是老师，但也是一份会偏心的老师：它先教套句，后教内容。

## 公式

切分算术是一次减法。总行数 $N_{total}$ 拿走 20,000 行给 test、reserved 与 validation，

$$ N_{train} = N_{total} - 20{,}000 = {{num:splits.total.rows}} - 20{,}000 = {{num:splits.train.stories}} $$

这四段在清单里写成半开区间 $[a, b)$：test 是 $[0, 5000)$，reserved 是 $[5000, 10000)$，val 是 $[10000, 20000)$，train 是 $[20000, 2732634)$。半开区间的好处是相邻两段天然不重叠又无空隙：上一段的右端点就是下一段的左端点，写代码时不必记住“每次减一”。行号从 0 开始（第一行是第 0 行），所以 2,732,634 行的文件最后一个行号是 2,732,633，`train` 的右端点写的正是总行数本身。

而四段半开区间无重叠、无空隙地铺满文件，正是清单测试所断言的东西。密度算术是一次除法： {{num:splits.val.tokens}} 词元除以 {{num:splits.val.bytes}} 字节等于 {{num:splits.val.tpb}} 词元每字节，它直接连到第 6 章那个指标：

$$ \text{bpb} = \frac{\text{loss}}{\ln 2} \cdot \frac{T}{B} \approx {{num:conv.era_b.bpb_per_nat}} \cdot \text{val loss} $$

在 Era B 的验证切分上，一 nat 的损失大约相当于每字节半比特；记住这个因子，两个指标就能互相读出来；而 $T/B$ 一变（换分词器、换语料），换算就跟着变；也正因为如此，只有在字节来源相同时 bpb 才跨语料可比。

## 在 TinyLLM 里看哪里

`data/manifest.json` 是上面那张表的机器可读形式，schema 1。它的 `row_splits` 块把四段半开区间写成数对，旁边的字段记下跳过数：

```json
"row_splits": {"test": [0, 5000], "reserved": [5000, 10000], "val": [10000, 20000], "train": [20000, 2732634]},
"reserved_rows_skipped": 5000
```

`tests/test_dataset.py` 把这些字段变成断言：test 区间是 `[0, 5000]`，reserved 是 `[5000, 10000]`， val 是 `[10000, 20000]`，train 从 20000 起；跳过数是 {{num:splits.reserved.stories}}；test 与 val 的处理行数等于切分大小，而 train 是 `total_rows - 20000`。同一个文件还检查数据集名是 `karpathy/tinystories-gpt4-clean`，以及清单里带着 64 个字符的 sha256 与一个 revision：没有溯源的清单和坏区间的清单一样过不了测试。

阶段二在同一个 schema 1 的清单上又追加了一个顶层块：`sft`。它记下模板版本（{{num:sft.template.version}}）与它的 sha256、builder 的 sha256，以及各对文件的哈希、大小与行范围——第一版构建 {{num:sft.data.pairs20k}} 对（`sft_train.jsonl`，{{num:sft.data.scored20k}} 个计分词元），`variants["100k"]` 变体 {{num:sft.data.pairs100k}} 对（{{num:sft.data.scored100k}} 个计分词元），{{num:sft.data.dev_pairs}} 对从训练行里切出的 dev，以及从保留行拿到的 {{num:sft.data.heldout_pairs}} 对 held-out（{{num:sft.data.heldout_scored}} 个计分词元）。`tests/test_sft_data.py` 像 `tests/test_dataset.py` 钉切分规则那样，钉住这些哈希与行范围。

清单的 `tokenizers` 块是 tokens/byte 这些数字的来处：对每个分词器（这里是 `tok512`），它记下词表大小、有没有 byte fallback、特殊符号、各切分的词元数与比率，外加一次 1,000 条故事的检查（含 `<unk>` 计数与往返结果）。比较两个时代的读者应当先比清单里的数据集 revision 与分词器字段，再比数字：2026-03-21 报告里的 tokens/byte 是在 gpt4-clean 的流上算的，而在这个语料上重新训练的分词器要到后面的行（2026-04-01）才登场，所以这里跨时代的比率差是文本差，还不是分词器差。

`docs/data-notes.md` 是读*教训*该去的文件：Era A 训练/验证文件的重叠（那次删除记在 `prep_stats.json` 的 `split_leakage.train_stories_dropped` 里）、模板重复与记忆的警示、tok512 的覆盖局限（509 个 BPE 片段、没有 byte fallback：任意 Unicode 都需要 `<unk>`，所以它不是通用分词器）、以及许可（语料是 CDLA-Sharing-1.0，代码是 MIT）。

`tests/test_dataset.py` 里还有一个特别之处：测试在清单还不存在时**跳过**而不是失败（“not built yet”的 skip），因为清单是在本地由预处理脚本生成的、不进版本库的二进制产物；而一旦清单在，所有断言就都要真跑。这种“文件缺失则跳过、文件存在则严格”的写法，是让一个仓库既能在没有数据的新克隆里跑测试、又能在有数据的机器上抓错的办法。清单里另有 `processed` 块，按切分记着故事数、字节数、sha256 与流文件长度，供下游的训练与评估各自核对，不必彼此信任对方的缓存。

这份语料的一行真实样子——`val.jsonl` 的 `text` 字段原文——印在附录 I 第 1 节。

## 动手环节

在 TinyLLM 的检出目录里，一行读出清单里的切分算术：

```
python -c "import json; m=json.load(open('data/manifest.json')); print(m['total_rows'], m['row_splits'], m['reserved_rows_skipped'])"
```

它先打印 `2732634`，再打印那四个区间，然后是 `5000`，和表里一样的数，也是测试做的同一个检查。用第一个数减去 20000 就得到训练条数 {{num:splits.train.stories}}；把四段区间的长度加起来，又回到它。然后跑 `python -m pytest -q tests/test_dataset.py`（如果检出里还没建清单，切分测试会自己跳过），把文件里第一个测试的断言对着这张表读一遍。有钱包里有原始 parquet 的话，手核两个数就够：`reserved_rows_skipped` 应等于 5000，训练总数应是总行数减 20000，两个都被断言了，所以与表不符的清单过不了测试套件。两个检查都只要一秒钟；先做它们，再信这一章里的任何数。

## 常见误解

**误解一：“语料当然是越多越好”。** 模板就是老师：260K 模型的容量限制了它能吸收多少种不同套路，而从同几副骨架里再抽几百万个故事，对它能学到的东西添得很少，对它能背下来的东西却添得很多。对极小模型来说，语料的问题不是只有“多少字节”，还有“多少种形状”。

**误解二：“公开的验证切分当然与训练切分不交”。** Era A 自己的文件里就有 {{num:notes.leak.dropped}} 条验证故事逐字出现在训练集里；那是数据集的噪声，不是流水线的 bug。而项目能发现它，只因为预处理里有一步在数重叠、并且有一个测试会在那次删除被去掉时失败。任何语料，无论多受尊敬，都需要把这项检查在它身上跑一遍。

**误解三：“tokens/byte 是一个要最大化的分词器分数”。** 这个比率同时取决于分词器和文本：Era A 的验证切分是 {{num:era_a.tok512.tokens_per_byte}} 词元/字节，Era B 的是 {{num:splits.val.tpb}}。这不是分词器变好或变坏了，而是两批语料、两套流。既然 bpb 已经把这个比率除掉（第 6 章），它正确的用法就是当一个换算因子，用来把损失与 bpb 互相读出来，不是拿来排行。

### 自测

1. 从清单写出四个区间，并说明它们如何无空隙、无重叠地铺满 {{num:splits.total.rows}} 行。
2. 为什么 Era A 的泄漏是从**训练**集删而不是从验证集删？
3. 一个模型在 Era B 验证切分上报 1.7 nats 的验证损失。这对应多少 bpb？你乘的是哪个常数？
4. 图 12-1 说被背下来的串出现在开场行。为什么开场行是最容易背的？
5. 同事把 Era A 的 {{num:era_a.a260k.val_bpb.a2000}} 与某个 Era B 的数相比，说这是“同一个模型在更难的语料上”。这个比较错在哪儿？

## 本章用到的证据

| 数字 | 取值 | 来源 |
|---|---|---|
| 总行数、训练故事数 | {{num:splits.total.rows}} / {{num:splits.train.stories}} | `reports/2026-03-21-splits.md` |
| test / reserved / val 故事数 | {{num:splits.test.stories}} / {{num:splits.reserved.stories}} / {{num:splits.val.stories}} | `reports/2026-03-21-splits.md` |
| 字节：test / val / train | {{num:splits.test.bytes}} / {{num:splits.val.bytes}} / {{num:splits.train.bytes}} | 同上报告 |
| tok512 词元：test / val / train | {{num:splits.test.tokens}} / {{num:splits.val.tokens}} / {{num:splits.train.tokens}} | 同上报告 |
| 词元/字节：test / val / train | {{num:splits.test.tpb}} / {{num:splits.val.tpb}} / {{num:splits.train.tpb}} | 同上报告 |
| Era A 泄漏删除数、验证故事数、训练故事数 | {{num:notes.leak.dropped}} / {{num:notes.val.stories}} / {{num:notes.train.stories}} | `docs/data-notes.md` |
| 记忆探针：样本数与串长 | {{num:notes.probe.samples}} 个样本、{{num:notes.probe.min_run}}–{{num:notes.probe.max_run}} 词元 | `docs/data-notes.md` |
| Era A 验证尺子 | {{num:era_a.val.tokens}} 词元、{{num:era_a.tok512.tokens_per_byte}} 词元/字节 | `docs/data-notes.md` |
| 清单字段与测试 | `row_splits`、`reserved_rows_skipped`、`test_manifest_schema_and_split_rules` | `data/manifest.json`、`tests/test_dataset.py` |
| 阶段二对文件（训练 20k / 100k 对；dev / held-out 对） | {{num:sft.data.pairs20k}} / {{num:sft.data.pairs100k}}；{{num:sft.data.dev_pairs}} / {{num:sft.data.heldout_pairs}} | `experiments/E7_sft_contract.py`；`data/manifest.json` 的 `sft` 块 |
| 阶段二计分词元（20k / 100k；held-out） | {{num:sft.data.scored20k}} / {{num:sft.data.scored100k}}；{{num:sft.data.heldout_scored}} | 同上 |
| 因 512 词元窗口被丢掉的保留行 | {{num:sft.data.heldout_dropped}} | 同上 |
| parquet 大小 | 673 MB | `reports/2026-03-21-splits.md` |
