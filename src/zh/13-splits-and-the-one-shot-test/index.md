<!--
status: draft
kind: demo
evidence: 2026-11-07 one-shot test report
-->

# 13 · 切分与只考一次的测试

## 问题

留出数据是模型“真的学会了预测”的证据。可如果反复看它、根据它来调模型，它不就又变成了一份训练材料吗？是什么守住了这条界线？

## 先建立直觉

把数据集想成一本练习册，里面有三类题。第一类是**训练集**里的题，你从头到尾反复做（第 11 章），做错了就改。第二类是**验证集**里的题，你可以随时翻开来检查自己，今天看一看、明天换个做法再看一看，用它决定该用哪种练法。第三类是**测试集**里的题，它被装进信封，课程结束才拆开，只考一次，成绩以它为准。这个顺序就是全部道理：考期里偷看密封卷、照着它复习，它就再也不是考试，而是一份特别贵的练习题；成绩也就不再说明这门课教了你什么。

TinyLLM 的第二代语料是 karpathy 的 gpt4-clean 小故事，按**行号**切分，而且四段范围在 2026-03-21、任何模型看到数据之前就已经冻住。图 13-1 画的就是这张图。整份文件有 {{num:splits.total.rows}} 行，四段首尾相接，既没有空隙也没有重叠：

| 切分 | 行范围 | 故事数 |
|---|---|---|
| 测试集 | {{num:splits.row.origin}}–{{num:splits.test.end}} | {{num:splits.test.stories}} |
| 保留行 | {{num:splits.reserved.start}}–{{num:splits.reserved.end}} | {{num:splits.reserved.stories}} |
| 验证集 | {{num:splits.val.start}}–{{num:splits.val.end}} | {{num:splits.val.stories}} |
| 训练集 | {{num:splits.train.start}}–{{num:splits.train.end}} | {{num:splits.train.stories}} |

<figure>
{{#include ../../../figures/13-1-row-map.zh.svg}}
</figure>

图 13-1 · 行图——把 {{num:splits.total.rows}} 行 gpt4-clean 数据切成测试集、保留行、验证集和训练集，并放大最前面的 {{num:splits.head.rows}} 行

图 13-1 把同样四块画成一根长条，再把文件开头那段放大。长条让人没法忽略一个事实：整套评估装置（测试集、保留行、验证集合起来）只占文件最前面的 {{num:splits.head.rows}} 行，大约 {{num:splits.head.share}}%；剩下 {{num:splits.train.share}}% 全是训练集（{{num:splits.train.stories}} 篇故事，{{num:splits.train.bytes}} 字节）。开头这 20,000 行里有两把尺子。**验证集**是常用的那把：{{num:splits.val.stories}} 篇故事、{{num:splits.val.bytes}} 字节，每存一个检查点、每改一个设置、每跑一轮扫描都要读它，并靠它决定哪次运行胜出。这本来就是验证集的用途，但每读一次就消耗它一点：一个被它的数字影响过的决定，会让这个数字对模型的描述略微偏乐观（第 11 章说的过拟合压力）。**测试集**则是那把从不参与决定的尺子：{{num:splits.test.stories}} 篇故事、{{num:splits.test.bytes}} 字节，只在 2026-11-07 的那份报告里被打过一次分。

表里还有第四块，要单独说明。第 5,000–9,999 行是**保留行**：数过、跳过，从不写进任何处理后的文件。`scripts/prep_corpus.py` 按顺序读 parquet，走到这几行时只把计数器加一然后 `continue`，注释写着 `# Phase 2 reserve: never materialised in Phase 1`。第二阶段（第 31 章的 SFT 评估）之所以能有自己完全没被碰过的故事，就是因为第一阶段一行都没花。报告的原话是：第 5,000–9,999 行“remain reserved and were never read by any Phase 1 script”。阶段二后来读了它们，走的是另一个脚本（`scripts/build_sft_data.py`），只写进 held-out 文件、从不写进训练文件：{{num:splits.reserved.stories}} 行变成 {{num:sft.data.heldout_pairs}} 对 held-out（{{num:sft.data.heldout_dropped}} 行因 512 词元窗口被丢；第 27 章）。

第二张图把这条规则画成时间线。训练可以随意读训练行；每一次取舍都读验证集；测试块只在 2026-11-07 打开一次，同一份报告里给两个模型都记了分。图 13-2 的下半部分还给出那次打开的结果：两个模型各自的验证 bpb 与测试 bpb，以及两者之差。

<figure>
{{#include ../../../figures/13-2-touched-once.zh.svg}}
</figure>

图 13-2 · 只碰一次——训练行一直读，验证集做取舍，测试块只打开一次；下方是 A-260K 与 C-11M 的验证到测试 bpb 对照

一份“只考一次”的测试报告有一套固定格式，2026-11-07 的报告开头就把协议写死：训练前冻结，在这里给两个模型各打一次分，绝不用于调参或选模型；选模型用的是验证集第 10,000–19,999 行。随后每个模型一行。A-260K 在 {{num:test.a260k.windows}} 个窗口、{{num:test.a260k.scored_targets}} 个计分目标上，测试损失 {{num:test.a260k.loss}} 纳特每词元，困惑度 {{num:test.a260k.ppl}}，**测试 bpb {{num:test.a260k.bpb}}**。C-11M 在 {{num:test.c11m.windows}} 个窗口、{{num:test.c11m.scored_targets}} 个计分目标上，测试损失 {{num:test.c11m.loss}}，困惑度 {{num:test.c11m.ppl}}，**测试 bpb {{num:test.c11m.bpb}}**。两个模型都是同一天在同一块 GPU 上跑的：把 bf16 训练出来的权重以 fp32 做评估，各用各自的分词器：A-260K 用 `tok512`，C-11M 用 `tok2048`。所以词元数不同（{{num:splits.test.tokens}} 对 {{num:test.c11m.tokens}}），字节数却一样（{{num:splits.test.bytes}}）。跨得过分词器的数是每字节比特，不是原始词元损失（第 6 章）。

再看差距。A-260K 的验证 bpb 是 {{num:era_b.a260k_clean.val_bpb}}，测试是 {{num:test.a260k.bpb}}，差 {{num:test.a260k.bpb_delta}}；C-11M 的验证 bpb 是 {{num:era_b.c11m.val_bpb}}，测试是 {{num:test.c11m.bpb}}，差 {{num:test.c11m.bpb_delta}}。两个差都很小而且为正：对选出来的模型来说，测试故事比验证故事稍微难一点。这正是想要的样子。差值若很大且为正，说明验证分数过于乐观：选择过程把验证集自己的噪声也拟合进去了；差值为负也不代表胜利，只有 {{num:splits.test.stories}} 篇测试故事时，它可能只是抽样运气。这两个差值的大小，就是以后任何“模型变了”的说法要对齐的刻度。

标题结论是：C-11M 的测试 bpb {{num:test.c11m.bpb}} 低于 {{num:era_a.gate.bpb_target}} 的门槛，与验证集的预测一致；A-260K 的 {{num:test.a260k.bpb}} 按设计就高于门槛，因为这条门槛是为 11M 模型定的，小基线从没被指望过门。发布检查报告里这一项只有一行：“one-shot test protocol — PASS — rows 0–4,999 scored once for A-260K and C-11M; rows 5,000–9,999 untouched.”

之所以不拿验证集当标题数字、要省掉测试集，是因为验证集不是中立的旁观者：模型身上的每个选择它都参与过。学习率、训练步数、dropout、留哪个检查点，都是看着验证集定的；就算完全出于好意，最后留下那个检查点的验证分数也是许多次比较里的赢家。测试集是唯一一个任何选择都不许看的数字。这也是测试集比验证集小的原因：它只需要被读一次，{{num:splits.test.stories}} 篇故事足够把 bpb 钉到千分之几（这里的两个差就是这个量级）；验证集则要大到能把不同运行排出先后而噪声不大。

还要说清“一次”指的是什么：它并不限制每份模型只能出一个数，它说的是测试集在一个阶段里只为一个最终声明服务。训练过程中当然可以随时在验证集上评估、比较不同配置；报告要对外给一个数时，才从密封的测试集里取，而那时模型、检查点和超参数都已经定死。测试集打分会把答案带出来，因此那次评估必须发生在所有会改变模型的决定之后。

按行号而不是随机打乱，还有一层工程上的好处：范围可以写成四个整数并在测试里逐条断言，谁改了切分都会立刻失败；而随机打乱后再切成文件，边界只藏在随机种子和执行顺序里，换一台机器、换一次重跑就可能悄悄改变。保留行从未被第一阶段生成出来；阶段二用独立脚本把它们只写成 held-out 对文件，这一步之后它们仍不写进任何训练文件。报告里那份任务清单把“第 5,000–9,999 行没被碰过”写成一行 PASS，也正是因为这件事可以被核对，而不是只能被相信。

另一半纪律是数据污染，它和“过度使用测试集”不是一回事。一份测试集即使只读一次，也可能早就被污染：只要它的文本也出现在训练数据里。Era A 的语料把这个教训摆得很具体：`docs/data-notes.md` 记着有 {{num:notes.leak.dropped}} 篇验证故事逐字出现在训练文件里，预处理把它们从训练侧删掉了。Era B 的切分在构造上更干净（按行号分段、不打乱），`tests/test_dataset.py` 也把它钉住：清单里的四段范围被断言，跳过数被断言为 {{num:splits.reserved.stories}}，还有一个测试检查验证集与测试集的故事文本集合互不相交。按行号切分能防止同一篇故事落进两块，但防不住近似重复出现在两处；所以换新语料时，第 24 章那种探测仍然值得跑一遍。卫生检查与只考一次的规则各管一段：一个管数据，一个管决策过程。

## 公式

报告算的量是验证到测试的每字节比特差：

$$ \Delta\_{\text{val} \to \text{test}} = \mathrm{bpb}\_{\text{test}} - \mathrm{bpb}\_{\text{val}} $$

其中 $\mathrm{bpb}$ 是第 6 章的每字节比特：平均损失（纳特每词元）除以 $\ln 2$，再乘该切分的每字节词元数。$\Delta$ 为正表示测试切分每字节花掉的比特比验证多，为负表示更少。两个模型各用自己的分词器，但 bpb 把两者放到同一个按字节计的标尺上，所以两个差可以互相比较。

把两个数都算一遍：A-260K 是 {{num:test.a260k.bpb}} − {{num:era_b.a260k_clean.val_bpb}} = {{num:test.a260k.bpb_delta}}；C-11M 是 {{num:test.c11m.bpb}} − {{num:era_b.c11m.val_bpb}} = {{num:test.c11m.bpb_delta}}。整份一次性测试报告的算术就是这两次减法；围绕它们的协议比公式长得多，要点就在这里：测试集的难处在流程，不在数学。若想把切分看成加法，四段范围的大小满足 5,000 + 5,000 + 10,000 + 2,712,634 = 2,732,634，正好是 parquet 的总行数。

## 在 TinyLLM 里看哪里

切分是 `scripts/prep_corpus.py` 里的四个常量，真正执行它们的是一个循环：

```python
TEST_ROWS = (0, 5_000)
RESERVED_ROWS = (5_000, 10_000)
VAL_ROWS = (10_000, 20_000)
TRAIN_START = 20_000
...
elif RESERVED_ROWS[0] <= i < RESERVED_ROWS[1]:
    skipped_reserved += 1
    continue  # Phase 2 reserve: never materialised in Phase 1
```

循环按行号遍历 parquet，把每一行路由到对应的文本文件；保留行被计数后丢掉，所以清单里 `reserved_rows_skipped` 记的就是 {{num:splits.reserved.stories}}。`data/manifest.json` 是这个决定的机器可读形式：`row_splits` 块写着 `test [0, 5000]`、`reserved [5000, 10000]`、`val [10000, 20000]`、`train [20000, 2732634]`，每个写出的文件都带计数与 sha256。

评估器在 `tinyllm/evaluate.py`。命令行参数 `--split` 只有两个可选值：`val` 和 `test`；没有 `reserved` 选项，也没有 `reserved.bin` 能传。所以报告里那两条命令都把切分名写清楚：

```bash
python -m tinyllm.evaluate --config configs/a260k.yaml --ckpt runs/2026-04-18-a260k-gpt4clean/ckpt.pt --split test --data-dir data --device cuda:0
python -m tinyllm.evaluate --config configs/c11m.yaml --ckpt runs/archive/c11m-v0.1.pt --split test --data-dir data --device cuda:0
```

这是 2026-11-07 在 GPU 上（NVIDIA GB10，把 bf16 检查点以 fp32 权重加载）跑的两条评估命令，只是照抄留档，本章不重跑。`add_bpb()` 用 `split_meta_from_manifest()` 从 `data/manifest.json` 读到的词元数与字节数把平均词元损失换成 bpb，所以字节分母就是测试切分自己的 {{num:splits.test.bytes}} 字节。切分测试在 `tests/test_dataset.py`：`test_manifest_schema_and_split_rules` 断言四段范围与跳过数，`test_test_and_val_stories_are_disjoint` 断言验证集与测试集的文本集合没有共同故事。

## 动手环节

用标准库从清单里读出四段范围，再用报告印出的两个 bpb 重算差值。两条命令都只跑 CPU：

```bash
python3 -c "import json; d=json.load(open('data/manifest.json')); s=d['row_splits']; print('test', s['test'], 'reserved', s['reserved'], 'val', s['val'], 'train', s['train']); print('skipped', d['reserved_rows_skipped'])"
python3 -c "print(round(0.815216-0.808979,6), round(0.440552-0.436430,6))"
```

输出是：

```
test [0, 5000] reserved [5000, 10000] val [10000, 20000] train [20000, 2732634]
skipped 5000
0.006237 0.004122
```

前两行是写成数据的切分规则：四个左闭右开区间，以及被计数并跳过的 {{num:splits.reserved.stories}} 行保留行。第三行是两个差，与报告里的 {{num:test.a260k.bpb_delta}} 和 {{num:test.c11m.bpb_delta}} 对得上。若改用 `reports/2026-11-07-test-once.md` 里未舍入的数重算，小数点后六位仍然一样。报告的精度就是这个。

再读报告自己的总结句：

```bash
grep -n "Val-to-test deltas are small" reports/2026-11-07-test-once.md
```

它说两个差都很小且为正，说明验证集没有被病态过拟合；C-11M 的测试 bpb {{num:test.c11m.bpb}} 是 v0.1 的标题数字，并且过了 {{num:era_a.gate.bpb_target}} 的门槛。检查报告（`reports/gate-v0.1.md`）把同一件事记成一条清单项，并归档了检查点 `runs/archive/c11m-v0.1.pt`（{{num:era_b.c11m.ckpt_mb}} MB）。这些数都不是为本章新造的，本章只读两份有日期的报告，并在清单上核对它们的算术。

信任任何切分表之前，可以手算一件检查：四段故事数加起来必须等于总数。{{num:splits.test.stories}} 篇测试故事、{{num:splits.reserved.stories}} 行保留行、{{num:splits.val.stories}} 篇验证故事与 {{num:splits.train.stories}} 篇训练故事相加，正好是清单首行的 {{num:splits.total.rows}}。如果以后流水线的某次修改弄坏了一段范围，第一个不平衡的就是这道加法，而最先失败的会是 `tests/test_dataset.py`。

## 常见误解

**误解一：“测试集就是第二个验证集，每个 epoch 都在上面打分好了”。** 如果你每个 epoch 都测一次、只留下测试 bpb 最好的检查点，测试集就变成了验证集。它的分数成了许多次噪声读数里的最大值，天然偏乐观，而且再也没有一份没被碰过的数据来检验这种乐观。验证集存在的意义就是让这种昂贵的搜索有地方发生；只考一次的规则存在的意义，则是让一个数字留在搜索之外。这里两个验证到测试的差（{{num:test.a260k.bpb_delta}} 与 {{num:test.c11m.bpb_delta}}）之所以小，正因为验证集没有被这样透支。

**误解二：“验证到测试差得少就说明数据干净”。** 这个差只量一件事：在验证集上做选择有没有搬到测试集上。它完全没回答某篇测试故事是否同时躺在训练集里。Era A 就是证据：它的验证覆盖率看着正常，却有 {{num:notes.leak.dropped}} 篇验证故事逐字出现在训练文件中，直到预处理把它们删掉。Era B 的互不相交测试与行号范围保护的是切分；模型层面的探测（第 24 章）防的是即使切分干净也依然存在的记忆化。污染是数据的属性，只考一次的规则是决策过程的属性，两样都需要。

**误解三：“第 5,000–9,999 行是备用的测试故事，测试不够就用它们”。** 它们不是备用测试数据，而是留给下一阶段评估、一直没动过的储备。它们在 `prep_corpus.py` 里被数过、跳过，没有任何处理后的文件；阶段二确实用了它们，但只用在 held-out 对文件里；它们是整份语料里唯一一块可以让第二阶段用来公平考核“在第一阶段数据上微调过的模型”的数据。现在用了它们，就等于把它们变成训练或选择数据，让下一阶段失去唯一的干净标尺。清单把它们记成 {{num:splits.reserved.stories}} 行被跳过的行，正是这个原因。

### 自测

1. 把四段范围的大小相加：{{num:splits.test.stories}} + {{num:splits.reserved.stories}} + {{num:splits.val.stories}} + {{num:splits.train.stories}}，是否等于 {{num:splits.total.rows}}？为什么最后一行训练行编号是 {{num:splits.train.end}}，而不是 {{num:splits.total.rows}}？
2. 用 {{num:era_b.a260k_clean.val_bpb}} 与 {{num:test.a260k.bpb}} 重算 A-260K 的差，是不是 {{num:test.a260k.bpb_delta}}？
3. 为什么两个模型的测试损失（{{num:test.a260k.loss}} 与 {{num:test.c11m.loss}}）不能直接比，而测试 bpb（{{num:test.a260k.bpb}} 与 {{num:test.c11m.bpb}}）可以？
4. 同事每个 epoch 都在测试集上评估，只报最好的测试 bpb。这个数有什么问题？那次搜索本来该用哪个切分？
5. 第 5,000–9,999 行在第一阶段从未被生成出来。现在是哪个脚本读它们，为什么不是 `scripts/prep_corpus.py`？要是把它们写进训练文件，哪一阶段的哪把尺子会消失？

## 本章用到的证据

| 量 | 取值 | 来源 |
|---|---|---|
| 总行数；四段范围 | {{num:splits.total.rows}}；{{num:splits.row.origin}}–{{num:splits.test.end}} / {{num:splits.reserved.start}}–{{num:splits.reserved.end}} / {{num:splits.val.start}}–{{num:splits.val.end}} / {{num:splits.train.start}}–{{num:splits.train.end}} | `reports/2026-03-21-splits.md`；`data/manifest.json` |
| 各切分故事数：测试 / 保留 / 验证 / 训练 | {{num:splits.test.stories}} / {{num:splits.reserved.stories}} / {{num:splits.val.stories}} / {{num:splits.train.stories}} | `reports/2026-03-21-splits.md` |
| 测试 / 验证字节数 | {{num:splits.test.bytes}} / {{num:splits.val.bytes}} | `reports/2026-03-21-splits.md` |
| 测试词元：tok512 / tok2048 | {{num:splits.test.tokens}} / {{num:test.c11m.tokens}} | `reports/2026-03-21-splits.md`；`reports/2026-11-07-test-once.md` |
| A-260K 测试损失、困惑度、bpb | {{num:test.a260k.loss}} / {{num:test.a260k.ppl}} / {{num:test.a260k.bpb}} | `reports/2026-11-07-test-once.md` |
| C-11M 测试损失、困惑度、bpb | {{num:test.c11m.loss}} / {{num:test.c11m.ppl}} / {{num:test.c11m.bpb}} | 同一报告 |
| 测试计分目标 / 窗口：A-260K / C-11M | {{num:test.a260k.scored_targets}} / {{num:test.a260k.windows}} 与 {{num:test.c11m.scored_targets}} / {{num:test.c11m.windows}} | 同一报告 |
| 验证 bpb：A-260K / C-11M | {{num:era_b.a260k_clean.val_bpb}} / {{num:era_b.c11m.val_bpb}} | `reports/2026-04-18-a260k-gpt4clean.md`；`reports/2026-04-25-c11m.md` |
| 验证到测试 bpb 差：A-260K / C-11M | {{num:test.a260k.bpb_delta}} / {{num:test.c11m.bpb_delta}} | `reports/2026-11-07-test-once.md` |
| 门槛 | {{num:era_a.gate.bpb_target}} bpb | `reports/2025-11-08-a260k-gb10.md`；`reports/gate-v0.1.md` |
| 删除的 Era A 泄漏验证故事 | {{num:notes.leak.dropped}} | `docs/data-notes.md` |
| 一次性规则与保留行 | `TEST_ROWS`、`RESERVED_ROWS`、`VAL_ROWS`、`TRAIN_START`；`--split` 可选 `val`/`test` | `scripts/prep_corpus.py`；`tinyllm/evaluate.py` |
| 从保留行得到的阶段二 held-out 对 | {{num:sft.data.heldout_pairs}} 对（{{num:sft.data.heldout_scored}} 个计分词元；丢掉 {{num:sft.data.heldout_dropped}} 行） | `experiments/E7_sft_contract.py`；`data/manifest.json` `sft.heldout` |
