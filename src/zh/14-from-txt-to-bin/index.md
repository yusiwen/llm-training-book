<!--
status: draft
kind: demo
evidence: tinyllm/data.py; data/manifest.json; tests/test_dataset_shapes.py
-->

# 14 · 从 .txt 到 .bin

## 问题

第 9 章的训练循环每一步都要一批恰好 `block_size` 个词元 id 的输入和一份对应的标签张量。这些 id 从哪儿
来——而从一个文本文件到那一批之间隔着什么？

## 先建立直觉

图 14-1 就是本章的全部内容，写成一条从原始文本到批次的流水线：五个阶段。

<figure>
{{#include ../../../figures/14-1-txt-bin-window.zh.svg}}
</figure>

图 14-1 · 数据流水线的五个阶段：文本、带故事边界的分词 id、uint16 的流加偏移与哈希、按文档的窗口采样、
带填充标签掩码的批次

**第一阶段就是文本本身。** 第 12 章那些切分是语料的三段切片；验证那段比如就是 `val.txt`，
{{num:splits.val.stories}} 条故事、{{num:splits.val.bytes}} 字节，sha256 记在清单里。下游的一切都必须
能从这一个文件复现出来，不靠别的。

**第二阶段把每个故事变成 id。** `encode_story` 在故事两端加显式的 `BOS` 与 `EOS` 词元，其余交给 BPE
分词器编码——故事边界是在**流里**的，不是一张外部表。id 存成 **uint16**：512 片（或 2048 片）词表的每个
id 都装得进十六位，而每词元两字节，正是让一条七亿多词元的训练流在磁盘上安放得舒服的东西。

**第三阶段是那个让其余一切都便宜下来的存储格式**：每个切分一个扁平的 uint16 `.bin` 文件，外加每故事一个
`int64` 偏移数组。第 $j$ 个故事的第 $i$ 个词元就在流的 `offsets[j] : offsets[j+1]` 里。第 13 章讲过清单的
约定；这里要紧的是重量：训练流有 {{num:splits.train.tokens}} 个词元，磁盘上是
{{num:bin.train.bytes}} 字节；验证流 {{num:splits.val.tokens}} 个词元，{{num:bin.val.bytes}} 字节。偏移
给训练添上 {{num:off.train.bytes}} 字节（偏移比故事多一个，因为每段的两个端点都记），给验证添上
{{num:off.val.bytes}} 字节。两个文件都在清单里带着自己的 sha256，`verify_manifest` 会把它们逐个重算一遍。

不靠任何大文件也能看懂这个格式：拿测试里那个玩具切分——三个文档 `[1, 2, 3]`、`[4, 5]`、`[6]`。流是六个
id，偏移数组是 `[0, 3, 5, 6]`——四个数为三篇故事，因为第 $j$ 篇就是偏移 $j$ 到 $j+1$ 的区间。读第一篇是
`tokens[0:3]`，第二篇 `tokens[3:5]`，第三篇 `tokens[5:6]`；一个整数数组就描述了所有故事边界，流里没有
任何分隔符。测试正是这样搭它的夹具，所以这个格式的规格是可执行的。

**第四阶段是批次从哪儿来。** `DocumentSampler` 用内存映射读那条流，并**按文档**组批：每个 epoch 用
`seed = base_seed + epoch` 打乱文档顺序，抽 `batch_size` 篇文档，每篇取 `block_size` 个词元的窗口——比窗口
长的故事取一个随机的连续截断，比窗口短的故事整篇写下、尾部补齐。没有哪个窗口跨两篇故事，也没有哪篇故
事被切成两行。

**第五阶段是批次本身。** `x` 是 `batch_size` 乘 `block_size` 的 id 数组；`labels` 是同一个数组，只是每个
填充位置都掩成 −1，于是第 4 章的损失永远看不到填充的格子。第 2 章的 `PAD_TOKEN_ID` 是 0——分词器自己的
`pad_id` 不占那个 id——而掩码让这个选择对损失无害。（再加上第 16 章的因果掩码，尾部的填充永远不会被它前
面的真实位置注意到，所以输入侧也安全；真正要紧的是标签那一侧的掩码。）

为什么要把流写成内存映射的一块二进制，而不是每一步现读文本现分词？训练循环在乎的有两个理由。内存映射让
采样器只碰它抽到的那几个词元：操作系统把读到的页装进来，所以一条 {{num:bin.train.bytes}} 字节的流在某个
窗口需要那些页之前基本不花钱。而一份冻结的、带偏移的磁盘流是一份稳定的契约：验证切分可以被重读上百次，
拿到的 id 一模一样；一份报告可以引文件的哈希，而不是“当时的代码”。

为什么按文档采样也是要说的选择，因为另一条路就在旁边：扁平流采样器把每篇故事接成一条长序列，每
`block_size` 个词元切一刀，更简单、还省掉了填充——但它把一个窗口里混进了几篇故事，把这篇的结尾缝到那篇
的开头，让 BOS/EOS 边界变成不过又多两个 id。对一份短篇故事的语料，按文档采样让每个窗口就是一篇故事
（连它自己的 BOS 与 EOS），代价是那点尾巴填充、以及标签掩码要把它盖住。两条路都站得住；本书把选择写明，
是因为一个训练批次的形状本身也是模型学到的东西之一。

验证批次由同一个采样器、用固定的种子切出来，所以尺子不会在两次评估之间移动；第 15 章讲这件事的指标一
面，而第 0 章的基线报告过 Era A 那套窗口有多少个。这里值得留意的是那个耦合：改 `block_size` 或改填充
规则就改了批次形状，而批次形状一变，验证数的含义就变了——这就是为什么协议写在 `standards/metrics.md`
里，而不是写在某份报告的某一句话里。

说清 `labels` 与 `x` 的约定，因为它是这类代码里最常被误解的一处：`labels` 与 `idx` 形状相同、有效位置
上数值也相同（HF 约定），而“预测下一个”的错位发生在模型内部——`Llama.forward` 用
`cross_entropy(logits[:, :-1], labels[:, 1:])` 把第 $t$ 个位置的 logits 与第 $t+1$ 个位置的标签对上。于是
一批数据的标签就是它自己的 id，不需要预处理阶段去右移；真正把“输入”和“要预测的词”分开的那一步写在模型
里。理解了这一点，`labels == x` 的测试断言就不是“写错了”，而是“约定如此”。填充掩码同样交在这一层：填
充位置的标签是 −1，`F.cross_entropy` 默认把 −1 当前忽略索引。

为什么用内存映射而不是把整个流读进数组？训练流 {{num:bin.train.bytes}} 字节放到内存里不是放不下，但
每台机器的内存预算不一样，而采样每个批次只碰一百多篇故事里的几千个词元；内存映射把这个差别抹平——打开
文件是常数时间，代价落在真正读到的页上。检验也很直白：进程的内存占用不随语料大小增长，只随工作集增长。

## 公式

四行算术覆盖整个格式。一个切分的长度比它的偏移数组少一：

$$ |\text{split}| = |\text{offsets}| - 1 $$

第 $j$ 篇故事是 `tokens[offsets[j] : offsets[j+1]]`，两个磁盘上的大小是

$$ \text{bin 字节} = T \times 2, \qquad \text{偏移字节} = (\text{故事数} + 1) \times 8 $$

对训练，$T = {{num:splits.train.tokens}}$ 给出 {{num:bin.train.bytes}} 与 {{num:off.train.bytes}}；对验
证，是 {{num:bin.val.bytes}} 与 {{num:off.val.bytes}}。最后那行算术是训练循环的账本所依赖的：

$$ \text{每步词元数} = \text{批} \times \text{块} = 128 \times 512 = {{num:dev.tokens_per_iter}} $$

这个数每份报告都印作 `tokens/iter`，也是它把步数预算换算成第 21 章那三次跑里的 6,553,600,000 个词元。
还有一次除法值得心算：训练切分上的一个 epoch 并不是固定步数——采样器在一个 epoch 内不放回地抽文档，所以
{{num:splits.train.stories}} 篇文档按批 128 给出 {{num:sampler.steps_per_epoch}} 个整步，剩下 58 篇进
下一次洗牌。因此 epoch 是对一个置换的记账，不是写进计划里的固定计数；第 10 章的 `lr_at` 数的是步，不是
epoch。

## 在 TinyLLM 里看哪里

`tinyllm/data.py` 把整套东西放在几个小块里。填充 id 是一个模块常量，注释自己解释自己：

```python
PAD_TOKEN_ID = 0  # see tinyllm/tokenizer.py: pad_id is -1 in sentencepiece; input pad uses 0
```

`TokenizedSplit` 就是三行文件格式——一个流的内存映射、偏移数组、故事访问器：

```python
self.tokens = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
self.offsets = np.load(self.offsets_path)
...
start, end = int(self.offsets[index]), int(self.offsets[index + 1])
return np.asarray(self.tokens[start:end])
```

它的文档字符串一句话点出设计——“确定性的、按文档的窗口采样器”。`DocumentSampler.next_batch` 里是两处
关于填充的决定：

```python
x = np.full((self.batch_size, self.block_size), self.pad_id, dtype=np.int64)
labels = np.full((self.batch_size, self.block_size), -1, dtype=np.int64)
for row, di in enumerate(docs):
    doc = self.split.document(int(di))
    n = len(doc)
    if n > self.block_size:
        start = int(self._rng.integers(0, n - self.block_size + 1))
        chunk = doc[start : start + self.block_size]
    else:
        x[row, :n] = doc
        labels[row, :n] = doc
```

读这两个分支：长故事给一个随机截断（起点由带种子的生成器抽，所以同一种子复现同样的窗口），短故事写在
行首，尾巴在 `x` 里保持填充、在 `labels` 里保持 −1。

文件最上面的 `read_parquet_text` 是 `.bin` 之上的入口：它按 65,536 行一批从 parquet 里吐出故事文本、不把
整个文件物化——第 13 章那个预处理脚本用它写出要被分词的文本文件。生成 `.bin` 是一次性、被检查过的一步：
脚本把它写出的东西的哈希记进清单，`verify_manifest` 在运行前把这些哈希再验一遍，所以陈旧半写的流不会被
当成好流。

`verify_manifest` 会走遍清单能指到的每一条：数据集文件（若写明了）、`processed` 那些文本文件、每个分词器
模型，以及每个分词器每个切分的 `.bin` 与偏移文件——外加 `scripts_sha256` 那张表，于是产出这些文件的脚本
和文件一起被检查。它返回检查过的条数，坏了就每个文件印一行，这让它可以直接当一次运行前的闸门用（第 15
章就是它变成闸门的地方）。

`tests/test_dataset_shapes.py` 是这套行为的规格，建在一个四文档、块长六的小夹具上：断言批次两个数组都是
`(4, 6)`、每个有效位置 `labels == x`、填充在尾部且是 `PAD_TOKEN_ID` 与 `-1`、每一行的词元恰好来自四篇
文档之一、同一种子重跑得到同一批而下一个 epoch 的种子会换掉顺序。旁边的往返测试把三篇文档写进一个
`.bin`，检查 `document(i)` 把每篇原样取回。

还可以顺着种子看清采样器的确定性链：`DocumentSampler` 的基准种子交给它自己的随机数生成器，每个 epoch 用
`base_seed + epoch` 新建一个，排列与随机起点都出自它；模型的初始化与 dropout 用的是另一套（第 15 章会讲
到种子是怎么从配置一路传下来的）。所以同一份清单、同一个基准种子，给出同样的批次序列；换一个种子，批次的
顺序变而批次的内容仍然只来自这几篇故事——测试里的 `test_sampler_deterministic_and_epoch_seed` 检查的正是
这一点：相同种子的两次采样一致，epoch 推进时顺序改变。

## 动手

在 TinyLLM 的检出目录里，对着清单验证产物——它把清单点名的每个文件重新哈希，并印一行：

```
python -m tinyllm.data check data/manifest.json
```

成功那一行先印检查过的文件数，再印 schema（Era B 这套布局里清单的 `schema` 字段是 1）；有坏文件就为它印
`FAIL <path>: sha mismatch …`。在没有生成数据文件的新克隆里，它会报缺文件——这就是对一份新克隆诚实的答案：
文本和配方在仓库里，字节由预处理脚本从它们建出来。不依赖数据文件的单元测试照常能跑：

```
python -m pytest -q tests/test_dataset_shapes.py
```

不加路径参数时，检查默认看 `data/manifest.json`，所以在任何检出上短写也能用。

## 三条常见误解

**误解一——“填充 id 0 意味着位置 0 是一个真词元”。** 填充 id 是给短故事末端之后那些位置的填充值；那些位
置在标签里被掩掉，对损失毫无贡献，而在因果掩码下它们排在所有真实位置之后，永远不被注意到。读者检查一个
批次时该看的是标签的 −1 掩码，不是那个 id 的数值。

**误解二——“窗口是对词元流的随机截取”。** 它们是对**文档**的截取：采样器先抽故事，再在故事内截，所以
一个窗口里绝不会出现“这篇的结尾接上那篇的开头”。正是这一点让 BOS/EOS 边界词元有意义，也让第 24 章的记忆
探针在找逐字连续串时有东西可依。

**误解三——“uint16 只是个小类型优化而已”。** 它看着像微优化，其实是条不变式：流的 dtype 必须装得下分词
器最大的 id。分词器的 id 空间必须留在 $2^{16}$ 以内，清单的检查里就有一条“每条流里所有 id 都小于词表”。
词表更大的分词器需要更宽的流——那会动到文件格式、memmap 的 dtype 以及清单里每一个哈希，这就是为什么这个
格式被写下来，而不是留在某个脚本某处的 dtype 参数里。

### 自测

1. 用清单里的数字算验证 `.bin` 文件与它偏移文件的大小。
2. `next_batch` 的两个分支对“比 `block_size` 长的故事”与“更短的故事”各做了什么？
3. 为什么填充 id 虽然是一个词表里的合法 id，对注意力计算却是安全的？
4. `verify_manifest` 成功时印一个计数。按代码看，它都会哈希哪些条目？
5. 一篇故事 600 个词元、`block_size` 是 512。一个 epoch 里采样器从它做出几个窗口？剩下的词元去了哪里？

## 本章用到的证据

| 数字 | 取值 | 来源 |
|---|---|---|
| 验证的故事数与字节 | {{num:splits.val.stories}} / {{num:splits.val.bytes}} | `reports/2026-03-21-splits.md` |
| tok512 词元：训练 / 验证 / 测试 | {{num:splits.train.tokens}} / {{num:splits.val.tokens}} / {{num:splits.test.tokens}} | 同上报告 |
| `.bin` 字节：训练 / 验证 / 测试 | {{num:bin.train.bytes}} / {{num:bin.val.bytes}} / {{num:bin.test.bytes}} | 本章手算（词元 × 2） |
| 偏移字节：训练 / 验证 / 测试 | {{num:off.train.bytes}} / {{num:off.val.bytes}} / {{num:off.test.bytes}} | 本章手算（(故事数 + 1) × 8） |
| 每步词元数 | {{num:dev.tokens_per_iter}} | 第 21 章报告（批 × 块） |
| 一个 epoch 的步数 | {{num:sampler.steps_per_epoch}} | 本章手算（2,712,634 / 128 取整） |
| 代码与格式 | `PAD_TOKEN_ID`、`TokenizedSplit`、`DocumentSampler`、`verify_manifest` | `tinyllm/data.py` |
| 形状测试 | `test_split_roundtrip`、`test_sampler_shapes_and_padding`、`test_sampler_deterministic_and_epoch_seed` | `tests/test_dataset_shapes.py` |
| 清单 schema | `schema: 1` | `data/manifest.json` |
