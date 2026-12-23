<!--
status: draft
kind: demo
evidence: data/manifest.json; reports/2026-03-21-splits.md; LICENSE; LICENSE-BOOK.md
-->

# 附录 F · 数据与许可

## 问题

这本书里的模型到底读的是什么数据？数据各部分归谁所有？又有哪些行被留出来，任何测量都不许碰？

本附录是每一页背后的清单：语料文件和它的指纹、两个分词器文件和它们的指纹、把这一切钉在一起的清单文件、把整个文件铺满的四段行号范围，以及分别管着本仓库内容和隔壁检出目录的两套许可。这里没有新的测量，也不跑任何训练；数字都是第 12、13、27 章已经引用过的记录，动手环节里的命令全部只读。

## 先建立直觉

想象一间阅览室，架上放着一本借来的大部头儿童故事集。这本书里有 {{num:splits.total.rows}} 篇带编号的故事，都装在一个文件里。它不是你写的，也不归你所有：封面上贴着出借方的标签，复印它要遵守标签上的条件。书架旁边是一张卡片目录，每张卡片写着你复制出的一个副本——原始文件、三份切分文本、两个分词器、词元化后的数据流——再印上一枚指纹，好让第二位管理员在使用之前重新称一遍副本。书架最里面放着两件封好的东西：一箱标着「保留行」的 {{num:splits.reserved.stories}} 篇故事，和一本封好的、装着 {{num:splits.test.stories}} 篇故事的考卷。这箱故事在这门课里从不开封；考卷只在最后打开一次，成绩就来自那一次读数。

最后，房间本身挂着三张不同的标签，因为权利不是一件事。这本书的正文用一种许可，代码、脚本和实验用另一种许可，架上的故事则留在出借方自己的许可下，两种都不去碰它。阅览室的比喻讲的是把「所有权」和「能不能读」分开：卡片目录告诉你这些副本是同一批字节，标签告诉你能拿它们做什么，封好的东西则告诉你哪一种读数才有资格影响决定。

语料是 `karpathy/tinystories-gpt4-clean`，一个经过 GPT-4 清洗的 TinyStories parquet 文件。在 TinyLLM 检出目录里它躺在 `data/raw/tinystories_gpt4_clean.parquet`：{{num:data.corpus.bytes}} 字节，sha256 `8bacd849…548b`，revision `0397e271…`。来源仓库的许可行写着「Dataset: TinyStories family, CDLA-Sharing-1.0 (attribution required)」。这份许可不是本书的许可，也不会因为在某一章里被引用就变成本书的许可——CDLA-Sharing-1.0 要求署名。第 12 章讲这些故事长什么样，第 13 章讲行号范围为什么冻住，第 27 章讲还考虑过哪些 SFT 数据来源、各自允许什么。

署名不是一句客套。如果你在文章、产品或者另一份训练数据里用到这些故事，就需要写明来源与许可名称；本附录只引用数据集的名称、revision、大小与哈希，不复制任何故事正文，这是为了不在本书里再分发别人的数据。哈希对得上说明字节相同，署名写明才说明来源被承认；两件事都要做，而且写在不同的地方。

语料本身有一段值得写进清单的历史。2026-03-14 之前项目用的是 `roneneldan/TinyStories`（Era A），之后换成了 `karpathy/tinystories-gpt4-clean`（Era B），这次切换记在语料报告和 TinyLLM 的 `README.md` 里。两个时代是两批不同的数据，不是同一个数据集的两个拼法：Era A 的报告各自留在自己的验证集上，不和 Era B 的数字直接比，除非说明各自读的是哪份语料。把这件事钉住的就是清单——它在最上面写明数据集名和 revision，所以一份引用了清单的报告，也就写清了自己的数字来自哪个文件。

分词器也是清单的一部分。清单旁边坐着两个文件：`data/tok512.model` 和 `data/tok2048.model`，各自有哈希，也各自有自己的词表预算。项目并不是「只有一个分词器」：而是两个分词器、同一批三个切分的两份词元化副本，所以同样的字节会有两套词元数。这正是为什么跨模型比较要用每字节比特数，而不是原始词元损失（第 6 章）。

## 公式

切分是把行号划成四个左闭右开区间，既不留空隙也不重叠：

$$
[0, N) = T \sqcup R \sqcup V \sqcup U, \qquad
T=[0,5000),\quad R=[5000,10000),\quad V=[10000,20000),\quad U=[20000,N)
$$

其中 $N$ 是总行数 {{num:splits.total.rows}}。把算术做一遍：$T$ 有 {{num:splits.test.stories}} 行，$R$ 有 {{num:splits.reserved.stories}} 行，$V$ 有 {{num:splits.val.stories}} 行，$U$ 有 {{num:splits.train.stories}} 行。加起来，5,000 + 5,000 + 10,000 + 2,712,634 = 2,732,634，四段正好铺满整个文件。

| 切分 | 行号 | 故事数 | 字节数 | 谁能读 |
|---|---|---|---|---|
| 测试集 | {{num:splits.row.origin}}–{{num:splits.test.end}} | {{num:splits.test.stories}} | {{num:splits.test.bytes}} | 只在 2026-11-07 打开一次 |
| 保留行 | {{num:splits.reserved.start}}–{{num:splits.reserved.end}} | {{num:splits.reserved.stories}} | — | 第一阶段谁都不读；从不落盘 |
| 验证集 | {{num:splits.val.start}}–{{num:splits.val.end}} | {{num:splits.val.stories}} | {{num:splits.val.bytes}} | 每个检查点之后读一次 |
| 训练集 | {{num:splits.train.start}}–{{num:splits.train.end}} | {{num:splits.train.stories}} | {{num:splits.train.bytes}} | 训练随便读 |

最后一列的字节数是文本字节，不是 parquet 容器本身的大小。tok512 下的词元数是：训练 {{num:splits.train.tokens}}，验证 {{num:splits.val.tokens}}，测试 {{num:splits.test.tokens}}；对应的每字节词元数是 {{num:splits.train.tpb}}、{{num:splits.val.tpb}}、{{num:splits.test.tpb}}。清单用两个整数一组记录同样的区间，并记下 `reserved_rows_skipped` = {{num:splits.reserved.stories}}。

「保留行」是一个有名字的数据决定。第 5,000–9,999 行在 parquet 里被数到、被跳过，从不写进任何处理后的文件；`scripts/prep_corpus.py` 走到这些行时把计数器加一并 `continue`，旁边写着注释 `# Phase 2 reserve: never materialised in Phase 1`。它们既不是训练行，也不是验证行，更不是测试行，而是留给第二阶段：按计划用它们生成模板指令对，并在这些保留故事上评估微调后的模型（第 27 章）。一次性测试的规则是另一回事，落在测试集那块上：测试行的范围在训练之前就固定，两个模型在 2026-11-07 的报告里各被打分一次，此后不用于调参也不用于模型选择，模型选择只读验证集。训练期间偷看测试集，等于把它变成了第二个验证集（第 13 章）。

按行号切分有它的代价和好处。好处是每段范围都能用一句话说清——验证集就是「第 10,000 到 19,999 行」——而且任何人都能从清单里把四个区间复算出来，不需要重建随机种子。代价是语料作者的排列顺序必须被信任：如果排序里带着某种系统性偏差，切分也会跟着偏。清单把这份信任写成两个整数一组的数据，测试再把它和报告的表格逐项对上，于是「固定」不只是嘴上的承诺。

## 在 TinyLLM 里看哪里

下面这张表就是整份数据契约。清单是它的机器可读形式，报告是它的自然语言形式，许可文件负责回答「能不能用」。

| 路径 | 它钉住什么 |
|---|---|
| `data/raw/tinystories_gpt4_clean.parquet` | 语料文件：{{num:data.corpus.bytes}} 字节，sha256 `8bacd849…548b`，仓库 `karpathy/tinystories-gpt4-clean`，revision `0397e271…` |
| `data/manifest.json` | schema 1：数据集 revision 与哈希、`total_rows`、`row_splits`、`reserved_rows_skipped`、处理后的文本与 JSONL 哈希、分词器哈希、词元化流哈希，以及四个构建脚本的 `scripts_sha256` |
| `scripts/prep_corpus.py` | 四个切分常量（`TEST_ROWS`、`RESERVED_ROWS`、`VAL_ROWS`、`TRAIN_START`）和跳过保留行的分支 |
| `tinyllm/data.py` | `verify_manifest(path)`：把清单里点名的每个文件重新算一遍哈希，文件不见了或不匹配就失败 |
| `tests/test_dataset.py` | 断言四段区间、保留行数和验证集与测试集文本不相交；清单还没生成时整个测试跳过 |
| `data/tok512.model` | 分词器文件，sha256 `bfb02e0d…da5e`，词表 {{num:tokenizer.tok512.vocab}}，没有 byte fallback |
| `data/tok2048.model` | 分词器文件，sha256 `4ad6d9b8…9c7c`，词表 {{num:tokenizer.tok2048.vocab}}，{{num:era_b.tok2048.byte_pieces}} 个字节片段，带 byte fallback |
| `README.md`（TinyLLM） | 许可行：「MIT — see `LICENSE`. Dataset: TinyStories family, CDLA-Sharing-1.0 (attribution required).」 |

两个分词器对应两档词表预算：`tok512.model` 有 512 个片段，没有 byte fallback；`tok2048.model` 有 2048 个片段，其中 256 个是字节片段，所以任意文本都能往返。清单给两个模型文件都记了哈希，并且为每个分词器把三份词元化流（`train.bin`、`val.bin`、`test.bin`）和它们的偏移数组也算了哈希。所以换了分词器或重新处理了数据流都藏不住：清单里的哈希对不上，`verify_manifest` 会报出来。

清单的 `scripts_sha256` 又往前走了一步，钉住四个构建文件——`scripts/prep_corpus.py`、`scripts/make_tokenizer.py`、`tinyllm/data.py` 和 `tinyllm/tokenizer.py`——只要生产数据的代码变了，同一份清单就不再匹配。清单没法给自己算哈希，所以它自己的摘要记在引用它的报告里（第 15 章）；想追完整条链的人，就顺着「报告 → 清单哈希 → 清单 → 产物哈希」读下去。

每个分词器区块还带着建立它时跑过的检查：样本路径、一千篇验证故事和一千篇测试故事上零个未知 id、往返成功，以及这些样本上的每字节词元数。这些检查和哈希回答的是不同的问题。哈希说这个文件还是那个文件；检查说这个分词器在真实故事上的行为符合报告的说法。只有哈希没有检查的清单，只能证明一个坏词表还是同一个坏词表；只有检查没有哈希的清单，描述的则是一个从检查之后可能已经改过的文件。

处理后的切分文件同样被钉住：对训练、验证、测试，清单都记下故事数、字节数、文本文件的 sha256，验证和测试还各记一份 JSONL 副本的 sha256。2026-03-21 的报告和清单在三组行数与字节数上完全一致，`tests/test_dataset.py` 又拿同一份文件断言区间划分以及验证集与测试集文本不相交——这教的是第三种保护。清单证明文件符合记录；单元测试证明记录符合切分规则；许可文件说明底下这些故事归谁。三者谁也替代不了谁。

本仓库的许可分成三份，再加上隔壁检出目录这第四项。本书正文是 CC BY-NC-SA 4.0，写在 `LICENSE-BOOK.md` 里。本书的代码、脚本和实验是 Apache-2.0，写在 `LICENSE` 里。TinyLLM 自己的代码是 MIT，写在它的 `LICENSE` 里；它的数据集留在 CDLA-Sharing-1.0 下、要求署名，写在它的 `README.md` 里。本仓库没有把 TinyLLM 的任何文件收进来（vendoring）：它只是被当作隔壁检出目录来读，所以它的 MIT 许可原封未动，也不会有哪个来自它的文件莫名其妙地挂上 Apache-2.0。数据集同样没有在这里再分发；本仓库只引用它的名字、revision、大小和哈希。

同样的许可问题在第 27 章盘点 SFT 来源时又出现一次。LIMA（Zhou et al. 2023）用了 {{num:lit.lima.examples}} 条人工挑选的例子。HuggingFaceTB/smol-smoltalk 一共有 {{num:lit.smoltalk.rows}} 行，其中 {{num:lit.smoltalk.train}} 行在训练切分里，以 apache-2.0 发布。TinyLLM 的保留行是 CDLA-Sharing-1.0 下的 {{num:splits.reserved.stories}} 篇故事，留给第二阶段，第一阶段一次都没用过。这是三套不同的许可故事——人工挑选、合成、由同一份语料派生——规模并不能让它们互相替换。

## 动手环节

两条命令都在 TinyLLM 检出目录里跑。第一条把清单点名的每个产物重新算哈希；第二条用一行打印四个行号边界和保留行计数器。两条都不写文件，也不碰模型。

```bash
python3 -m tinyllm.data check
```

在检出目录上的输出：

```text
manifest OK: 22 files verified, schema 1
```

这个数就是 `verify_manifest` 检查的文件个数——原始 parquet、处理后的文件、分词器文件、带偏移的词元化流，以及构建脚本——在 2026-10-17 的门禁报告里记作 {{num:gate.clean_clone.manifest_files}}。如果原始 parquet 不在，检查会报文件缺失，而不是悄悄通过；在干净克隆里，数据产物测试要等清单生成之后才跑（第 15 章）。

```bash
python3 -c "import json; m=json.load(open('data/manifest.json')); s=m['row_splits']; print(s['test'][0], s['reserved'][0], s['val'][0], s['train'][0], m['total_rows'], m['reserved_rows_skipped'])"
```

它的输出：

```text
0 5000 10000 20000 2732634 5000
```

拿这六个数对着表读：测试集从 0 开始，保留行从 5000 开始，验证集从 10000 开始，训练集从 20000 开始，总数 {{num:splits.total.rows}}，跳过 {{num:splits.reserved.stories}}。清单里的整数不带千位分隔符，所以这一行印的是 `2732634`，而正文里的标记展开成带逗号的形式。把这两条命令在带清单的克隆里再跑一遍，会得到同样两行；真正把清单从一纸说明变成一项检查的，是那些哈希。

## 三条常见误解

**「本书的许可覆盖了它讲到的一切。」** 不对。标签是分开的：本书正文的 CC BY-NC-SA 4.0 在 `LICENSE-BOOK.md`，代码、脚本和实验的 Apache-2.0 在 `LICENSE`，TinyLLM 的 MIT 在它自己的检出目录里，语料的 CDLA-Sharing-1.0（要求署名）在来源仓库的 `README.md`。本仓库没有引入 TinyLLM 的任何文件，这些许可不会合并。一张讲语料的图属于本书正文；图底下引用的语料文本不属于本书正文。

**「保留行就是换了个名字的验证集。」** 保留行被数过就跳过，从不落盘：没有处理后的文件，清单里没有它的词元数，也没有模型读过它。验证集第 10,000–19,999 行是日常那把尺子，每个检查点之后读一次。测试集第 0–4,999 行是一次性那把尺子，只在 2026-11-07 的报告里打开一次。三个名字三件差事：一块留给第二阶段，一块在多次运行之间挑选，一块只读一遍。

**「哈希对上了，数据就归我们用。」** 哈希证明的是身份，不是许可。清单重新算了 {{num:gate.clean_clone.manifest_files}} 个文件的哈希，`verify_manifest` 能确认 parquet、分词器和词元化流与当时测量的是同一批字节；可它对许可一个字都没说。CDLA-Sharing-1.0 那一行写在来源仓库的 `README.md` 里，带着署名要求；本书正文的许可和数据集自己的许可是两种义务，而 `python3 -m tinyllm.data check` 检查的只是前一件事。

### 自测

1. 写出四个行号区间，并说明哪一块在第一阶段从不落盘。
2. 为什么测试集只读一次，而验证集每个检查点之后都要读？
3. 分别说出（a）本书正文、（b）本书脚本、（c）TinyLLM 检出目录、（d）TinyStories-gpt4-clean 数据集适用的许可。
4. `verify_manifest` 检查了什么？又没检查什么？
5. 同事把语料复制进另一个仓库，说「清单哈希对上了，没问题」。他漏掉了哪项义务？它写在哪里？

## 本篇用到的证据

| 数量 | 值 | 来源 |
|---|---|---|
| 语料文件字节数 | {{num:data.corpus.bytes}} | `data/manifest.json` |
| 语料总行数 | {{num:splits.total.rows}} | `reports/2026-03-21-splits.md`；`data/manifest.json` |
| 测试集 / 保留行 / 验证集 / 训练集故事数 | {{num:splits.test.stories}} / {{num:splits.reserved.stories}} / {{num:splits.val.stories}} / {{num:splits.train.stories}} | `reports/2026-03-21-splits.md` |
| 训练 / 验证 / 测试字节数 | {{num:splits.train.bytes}} / {{num:splits.val.bytes}} / {{num:splits.test.bytes}} | `reports/2026-03-21-splits.md` |
| tok512 / tok2048 词表大小 | {{num:tokenizer.tok512.vocab}} / {{num:tokenizer.tok2048.vocab}} | `docs/tokenizer.md`；`data/manifest.json` |
| 清单重新校验的文件数 | {{num:gate.clean_clone.manifest_files}} | `reports/2026-10-17-gate.md` |
| LIMA 的例子数 | {{num:lit.lima.examples}} | Zhou et al. 2023；第 27 章 |
| smol-smoltalk 总行数 / 训练行数 | {{num:lit.smoltalk.rows}} / {{num:lit.smoltalk.train}} | HuggingFaceTB/smol-smoltalk 数据集卡；第 27 章 |
