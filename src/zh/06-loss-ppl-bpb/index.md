<!--
status: draft
kind: measured
evidence: reports/2026-05-06-compare.md; reports/2026-04-25-c11m.md; reports/2026-04-18-a260k-gpt4clean.md
-->

# 6 · 损失、困惑度与 bpb

## 问题

一次训练日志会为同一个模型印出三个数——`loss`、`ppl`、`bpb`。当两次运行用了不同的分词器时，这三个
里还有哪个是可以比的？

## 先建立直觉

它们是量同一段长度的三把尺子。损失是直接量出来的那个数，单位是训练循环恰好工作的单位：纳特每词元。困
惑度是同一个数塞进一个指数里——$e^{\text{loss}}$——于是它不再对“惊讶程度”线性，像是一把刻度被平方过
的尺子。而每字节比特是那把它把单位换了两次的尺子：从纳特换成比特（除以 $\ln 2$），从每词元换成每字节
原文（乘上词元每字节）。只有最后这把尺子能扛过分词器的更换，因为字节是文本自己的性质，而词元是分词器
的性质。

图 6-1 用本书的两个模型在同一个验证切分上把这件事讲明白了。A-260K 配 `tok512` 得到
{{num:era_b.a260k_clean.val_bpb}} 的 bpb；C-11M 配 `tok2048` 得到 {{num:era_b.c11m.val_bpb}}。两者都在
同一份 {{num:splits.val.bytes}} 字节上打分，所以这两根条可以对着看；项目定的那道门（bpb 0.70）就画在它们
之间，只有第二个模型过了门。每根条下面还印着词元每字节（{{num:splits.val.tpb}} 对
{{num:era_b.c11m.tokens_per_byte}}）和原始的每词元损失（{{num:cmp.a260k.val_loss}} 对
{{num:era_b.c11m.val_loss}} 纳特每词元），标着“不可比”——因为那两个数是用不同的尺子量出来的。

<figure>
{{#include ../../../figures/06-1-three-rulers-two-tokenizers.zh.svg}}
</figure>

图 6-1 · 同一验证切分、两个分词器、一个可比的数：A-260K 与 C-11M 在同一份验证字节上的 bpb 条，门线画在
两者之间

一个三词元的玩具能让第二把尺子变得具体。假设模型给三个正确词元的概率是 1/2、1/4、1/8。它们的惊讶之
和纳特分别是 $\ln 2$、$\ln 4$、$\ln 8$；平均损失是 $\tfrac{1}{3}(\ln 2 + \ln 4 + \ln 8) = \ln 4$，约
{{num:ppl_toy.loss_nats}} 纳特每词元。困惑度是 $e^{\ln 4}$ = {{num:ppl_toy.ppl}}——正好是三个逆概率的几
何平均数，$(2 \cdot 4 \cdot 8)^{1/3} = {{num:ppl_toy.geomean}}$。这就是“对数和取平均再取指数”干的事：
把“以纳特计的平均惊讶”变成“具有同样惊讶程度的等概率分支因子”。如果这三个词元里有一个的概率改成了
99/100，逆概率的算术平均会被那个小数拽得到处动，但几何平均——也就是困惑度——几乎不动。几何平均是乘积
的恰当平均，而一段序列的概率**就是**一个乘积。

为什么要把三个数都印出来？因为它们回答的是不同读者的问题。损失是训练信号本身——优化器求导的量，必须降
下来的数。困惑度是历史上的头条，是论文报、读者拿来跟“一个 5-gram 模型”比的那个数；它是损失的单调函
数，所以不承载额外信息，只是读起来不一样。每字节比特是算账用的数：它让语言模型可以跟 `gzip`、`PAQ` 这
种压缩器坐进同一张表，单位相同。一个知道这三个里哪个是哪个的重写的读者，不会被那种会失败的比较骗到。

读到日志里那一行时，实用读法是：先看损失在不在降——那是训练循环真正在优化的东西；拿困惑度去跟论文
说话时，先问对方用的是多大的词表；只有在换分词器、换语料或跟压缩器比较时，才动 bpb。三个数印在同一行
里不是因为都需要，而是因为它们是从同一个数出发的三次换算，谁都可能被你面前那张表用得上。若只记得一句
话：只有 bpb 在字节相同的时候跨得过分词器。

## 公式

对一个有 $T$ 个词元、$B$ 字节原文的验证切分，以及在被计分的那些位置上的平均交叉熵 $\mathcal{L}$（第 4
章的那个损失，单位纳特每词元）：

$$ \text{ppl} = e^{\mathcal{L}}, \qquad \text{bpb} = \frac{\mathcal{L}}{\ln 2} \cdot \frac{T}{B} $$

第一个要注意的是：中间那个式子根本不是新的测量，它只是损失换了一套单位。模型的评估真正算出来的唯一数
就是 $\mathcal{L}$；`ppl` 是它的一个函数，`bpb` 是它和清单里两个整数的函数。bpb 还有两个自然的端点：0
意味着一个在看见字节之前就已经知道每个字节的模型，而 8.0 是均匀地猜 256 个字节值会付的代价，所以 0.80
的 bpb 说的是这个模型比什么都不知道好大约六倍——这句话之所以有意义，只因为单位是字节。这带来一个实际的
后果：如果一份报告只给困惑度不给损失，你没法核对那个算术；如果它给了损失却没说是在哪组 $T$ 与 $B$ 上
换算的，你没法复现它的 bpb——这就是 `standards/metrics.md` 里的报告清单要求把损失、困惑度、bpb、
`tokens_in_val`、`bytes_in_val`、`tokens_per_byte`、被计分的词元数和窗口数一起写出来的原因。

公式里每个符号都是协议必须说清的一个选择。$T$ 与 $B$ 来自冻结的清单：对 gpt4-clean 的验证切分，
$T = {{num:splits.val.tokens}}$ 个词元、$B = {{num:splits.val.bytes}}$ 字节，于是
$T/B = {{num:splits.val.tpb}}$。$\mathcal{L}$ 是在**被计分的位置**上的平均——第一个词元之后的每个真实
词元，填充被掩掉——不是对整个张量每个格子取平均；报告也印出那个计数（A-260K 那次
{{num:cmp.a260k.targets}}，C-11M 那次 {{num:cmp.c11m.targets}}），这也正是两次窗口数不同
（{{num:cmp.a260k.windows}} 对 {{num:cmp.c11m.windows}}）的原因：不同分词器把同一批故事切成不同数量的
窗口。

三组手算数字，每把尺子一组，来自同样两份报告。A-260K 在 gpt4-clean 上：损失 {{num:cmp.a260k.val_loss}}
→ 取指数，$e^{\mathcal{L}}$ = {{num:cmp.a260k.val_ppl}} 的困惑度；同一个损失除以 $\ln 2$ 再乘
{{num:splits.val.tpb}} = {{num:era_b.a260k_clean.val_bpb}} 的 bpb。C-11M 那次：
{{num:era_b.c11m.val_loss}} → {{num:era_b.c11m.val_ppl}} 的困惑度，{{num:era_b.c11m.val_bpb}} 的 bpb。再
加上第 0 章 Era A 的基线做尺度参照：{{num:era_a.a260k.val_loss}} → {{num:era_a.a260k.val_ppl}} →
{{num:era_a.a260k.val_bpb.a2000}} bpb，词元每字节为 {{num:era_a.tok512.tokens_per_byte}}。有一条看起来
像 bug 其实不是的算术注记：用表格里那个四舍五入后的损失去重算 A-260K 的 bpb，得到
{{num:metrics.a260k.bpb_recomputed}}（C-11M 是 {{num:metrics.c11m.bpb_recomputed}}），与报告那个数差
末位的一个单位；报告是用未舍入的平均损失算 bpb 的，中间印出来的那个值只是为了显示才舍入过。同一个公式的
捷径写法把原因说得很白：$\mathcal{L} \cdot T/B$ 就是每字节的纳特数（A-260K 是
{{num:metrics.a260k.nats_per_byte}}，C-11M 是 {{num:metrics.c11m.nats_per_byte}}），再除以 $\ln 2$ 就是
bpb。既然 {{num:era_a.tok512.tokens_per_byte}} / $\ln 2$ = {{num:metrics.a260k.per_nat}}，那么 `tok512`
上任何一个每词元损失，乘一次就变成 bpb。

这张图把同一趟评估画成一个三角：左边是唯一测出来的数，右边是两把派生出来的尺子，每条箭头都标着把前者变成后者的运算。

<figure>
{{#include ../../../figures/06-2-loss-to-ppl-to-bpb.zh.svg}}
</figure>

图 6-2 · 损失 → 困惑度 → 每字节比特数——一个模型，三把尺子：{{num:cmp.a260k.val_loss}}
纳特每词元、困惑度 {{num:cmp.a260k.val_ppl}}、每字节比特数 {{num:era_b.a260k_clean.val_bpb}}，
箭头上带着分词器的因子 {{num:splits.val.tpb}} 词元每字节

为什么是平均而不是求和？因为求和的损失会随被计分词元数增长：换一个更长的验证切分，求和立刻变大，而平均
保持同样的尺度——“一个词元的平均惊讶”是可以跨切分、跨模型、跨语料对话的量。代价是：平均把你所有位置一
视同仁，前面“容易”的位置与后面“困难”的位置混在一起；位置分箱正是把这件事摊开来看的地方。另一个容易被
忽略的细节是哪些位置**不**参与平均：填充目标被掩成 −1 后被跳过，而 BOS 与 EOS 本身是目标；这个选择不同
的两次评估，即使模型一样，损失与 bpb 也会差出一截——所以协议必须写明。

## 在 TinyLLM 里看哪里

这三个数是在 `tinyllm/evaluate.py` 里产出的，它的模块文档字符串用一段话把协议说定：“Loss is the mean CE
over all non-pad target positions (BOS/EOS counted). `tokens_in_val` and `bytes_in_val` come from the
manifest; bpb = loss/ln2 * tokens/bytes.” 算术就是一个函数：

```python
def add_bpb(metrics: dict, tokens_in_val: int, bytes_in_val: int) -> dict:
    metrics = dict(metrics)
    metrics["tokens_in_val"] = tokens_in_val
    metrics["bytes_in_val"] = bytes_in_val
    metrics["tokens_per_byte"] = tokens_in_val / bytes_in_val
    metrics["ppl"] = math.exp(min(metrics["loss"], 50.0))
    metrics["bpb"] = metrics["loss"] / math.log(2) * tokens_in_val / bytes_in_val
    return metrics
```

请读那里面两个护栏。`math.exp(min(loss, 50.0))` 把指数夹住，让一个溢出过的损失印成一个巨大的困惑度而
不是 `inf`；而输入是清单的 `tokens` 与 `bytes` 条目（`split_meta_from_manifest`），从来不是在报告里重
打一遍的数字。`evaluate_tokens` 返回平均与位置分箱——报告把它们印成三行（窗口内位置 1–64、65–256、
257–512）。对 A-260K 在 gpt4-clean 的那次，三行读作 {{num:cmp.a260k.bin1}}、{{num:cmp.a260k.bin2}} 与
{{num:cmp.a260k.bin3}}——损失随位置上升，而基线那一个总平均 {{num:era_a.a260k.val_loss}} 把“前六十四
个槽位是容易的”这件事盖住了。第 16、17 章论证模型在用它的上下文时，用的正是这张表。`iter_doc_windows`
是第 14 章那套固定窗口协议；`write_report_md` 印出你一直在读的那张表——`val loss (nats/token)`、
`val ppl`、`val bpb`、`tokens / bytes` 与被计分的词元数。本书自己钉下的定义是
`standards/metrics.md`，写它是为了不让某一章和某份报告对 `bpb` 的含义各说各话。

同一个字典还会走进这次运行自己的记录里：训练循环里一次验证评估会填上 `row["val_loss"]`，当评估返回了
bpb 时还会填 `row["val_bpb"]`；而 `train.py` 在运行结束时打印 `VAL ` 加上最后一次评估的 JSON。这就是
为什么一个 `runs/` 目录能回答“第 18,000 步的 bpb 是多少”而不用重跑任何东西——那个数被 `add_bpb` 算过
一次，此后只是被抄写。

那三行分箱也是代码算的，不是后处理凑的：`evaluate_tokens` 在每次前算里用
`torch.arange(1, t_len + 1)` 给每个位置编号，再按 `(1, 64)`、`(65, 256)`、`(257, 512)` 三段掩码累加，于
是同一批 logits 既给出总平均，也给出三段的平均与计数。读这套代码时值得留意 `flush()` 这个内部函数：
它攒够 `batch_size` 个窗口才前算一次，在结束时再前算剩下的；损失、目标数、窗口数、分箱合计都在那里一
次性加上去。这样一来，报告里每一行都来自同一个前算，而不是几次不同设置的评估拼起来的。

## 动手

用报告自己的数字重算这次比较的 bpb，再看捷径给出什么：

```
python -c "import math; L=1.574107; t=0.356228; print(f'ppl {math.exp(L):.6f} bpb {L/math.log(2)*t:.6f}'); print(f'nats/byte {L*t:.6f}')"
```

它印出 `ppl 4.826430 bpb 0.808978` 与 `nats/byte 0.560741`——与公式那一节的三个数
{{num:cmp.a260k.val_ppl}}、{{num:era_b.a260k_clean.val_bpb}}、{{num:metrics.a260k.nats_per_byte}} 在最后
一位之内一致。然后去读报告自己的那一行，公开的数字住在那里：

```
grep -n "A-260K\|C-11M" reports/2026-05-06-compare.md
```

它印出的两行带着上面那张表——同样的损失、同样的词元每字节、同样的 bpb。再做第二道核对：把已发表的 bpb 反
算回每词元损失——对 `tok512` 除以 {{num:metrics.a260k.per_nat}}，对 `tok2048` 除以
{{num:metrics.c11m.per_nat}}——应该落回报告的损失。还是同一个算术，倒过来读；两个方向都能走的人，不会把
一个分词器的 bpb 跟另一个分词器的损失并排引用。如果你的重算和报告差的不止最后一位，两个输入里有一个不是
你以为的东西：核对一下你用的损失是不是在被计分目标上的平均，`tokens/byte` 是不是来自清单而不是数出来
的字符。

## 三条常见误解

**误解一——“损失更低就是更好的模型，不管是谁的日志”。** 损失是纳特每词元，而一个词元是什么由分词器决
定。`tok2048` 每词元覆盖 {{num:era_b.c11m.tokens_per_byte}} 字节，`tok512` 覆盖
{{num:splits.val.tpb}}；所以在同样的文本上，`tok2048` 给出更少、更长的预测，同样质量下每词元损失反而
**更高**——跟朴素读法预期的方向相反。跨分词器的比较必须用每字节比特、在同一份原文节上做；这正是 bpb 存
在的全部理由。哪怕在同一个分词器内，一个 bpb 也属于一对东西——模型和字节集合：第 12 章就见过同样的形状
在旧语料上是 {{num:era_a.a260k.val_bpb.a2000}}、在 gpt4-clean 上是
{{num:era_b.a260k_clean.val_bpb}}。

**误解二——“困惑度是模型在几个答案之间选择”。** `ppl` 是 $e^{\mathcal{L}}$，逆概率的几何平均，不是分
支因子。一个在 $V$ 个词上均匀的模型，困惑度正好是 $V$——所以 512 词表的模型困惑度不可能超过 512，而
{{num:era_a.a260k.val_ppl}} 在 512 词表上意味着模型的平均惊讶大约相当于 5.38 个等概率词元的纳特。它不
说明有多少个续写是合语法的；它只是损失的总结，仅此而已（而且它是损失的单调函数，所以两个都引只是客
气，不是信息）。

**误解三——“bpb 是一个可以拿去跟任何东西比的通用分数”。** bpb 只有在**字节**相同时才可比：同一份
`val.txt`、同样的切分边界、同样的填充与 BOS/EOS 目标协议。这些里换一个，分子或分母就动了——第 12 章展示
过一次这样的改变（gpt4-clean 对旧语料），它让同一个模型的 bpb 动得比换模型还多。bpb 也不说明速度、显存
或切分之外的诚实性；一个模型可以在某个验证切分上赢、在测试切分上输，这正是第 13 章把测试切分关在一次
性那扇门后的原因。

### 自测

1. 一次运行报出损失 {{num:era_b.c11m.val_loss}}、词元每字节 {{num:era_b.c11m.tokens_per_byte}}。不看报告
   的表，算出困惑度与 bpb。
2. 同一段文本改用一个词元每字节为 0.25 的分词器打分（原来是 {{num:splits.val.tpb}}）。你预期它的每词元
   损失更高还是更低？为了得到同样的 bpb，大约差多少倍？
3. 困惑度既然是对任何无理损失都无理的数，为什么还能印六位小数？该引用几位才合理？
4. 同一验证切分上的两次运行 bpb 相差 {{num:cmp.delta_bpb}}；把它写成倍数（{{num:cmp.factor}}×）和百分
   比。
5. 三个数里你会把哪一个放进跟压缩器的每字节比特并排的表里？为什么不是另外两个？

## 本章用到的证据

| 数字 | 取值 | 来源 |
|---|---|---|
| A-260K 在 gpt4-clean：损失、困惑度、bpb | {{num:cmp.a260k.val_loss}} / {{num:cmp.a260k.val_ppl}} / {{num:era_b.a260k_clean.val_bpb}} | `reports/2026-05-06-compare.md`；`reports/2026-04-18-a260k-gpt4clean.md` |
| C-11M 在 gpt4-clean：损失、困惑度、bpb | {{num:era_b.c11m.val_loss}} / {{num:era_b.c11m.val_ppl}} / {{num:era_b.c11m.val_bpb}} | `reports/2026-05-06-compare.md`；`reports/2026-04-25-c11m.md` |
| 两个分词器的词元每字节 | {{num:splits.val.tpb}} / {{num:era_b.c11m.tokens_per_byte}} | `facts/numbers.toml`（清单；比较报告） |
| 验证字节、验证词元（tok512） | {{num:splits.val.bytes}} / {{num:splits.val.tokens}} | `data/manifest.json` |
| 窗口数与被计分目标 | {{num:cmp.a260k.windows}} / {{num:cmp.a260k.targets}}；{{num:cmp.c11m.windows}} / {{num:cmp.c11m.targets}} | `reports/2026-05-06-compare.md`；两份单模型报告 |
| bpb 差值与其倍数 | {{num:cmp.delta_bpb}} / {{num:cmp.factor}}× | 同一比较报告 |
| Era A 基线：损失、困惑度、bpb | {{num:era_a.a260k.val_loss}} / {{num:era_a.a260k.val_ppl}} / {{num:era_a.a260k.val_bpb.a2000}} | `reports/2024-05-25-a260k-baseline.md` |
| 门的 bpb | {{num:era_a.gate.bpb_target}} | `reports/2026-04-25-c11m.md` |
| 公式与协议 | `add_bpb`；`standards/metrics.md` | `tinyllm/evaluate.py`；本书标准页 |
| A-260K 位置分箱 | {{num:cmp.a260k.bin1}} / {{num:cmp.a260k.bin2}} / {{num:cmp.a260k.bin3}} | `reports/2026-04-18-a260k-gpt4clean.md` |
