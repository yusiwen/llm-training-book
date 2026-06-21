<!--
status: draft
kind: measured
evidence: reports/2026-06-13-probe.md; reports/2024-06-08-samples.md; tinyllm/sample.py
-->

# 24 · 记忆还是泛化

## 问题

模型写出干净的小故事，验证损失也低。它是学会了写故事——还是学会了这些故事？

## 先建立直觉

有一个办法可以用算术而不是形容词来问这件事：让模型生成，然后去找生成文本里**逐字**出现在训练
流中的最长词元连续段。这就是记忆探测（memorization probe），图 24-1 给出本书两个模型的答案。每个点
是一个 128 词元的贪心样本（每个模型 6 个）；虚线是匹配阈值（8 词元）；竖线是该次探测的均值。

<figure>
{{#include ../../../figures/24-1-memorisation-measured.zh.svg}}
</figure>

图 24-1 · 实测的记忆：每个探测的六个样本对训练流的逐字最长连续段，含 8 词元阈值与各自的均值

C-11M 的六个样本全部命中（{{num:probe.c11m.matched}} / {{num:probe.c11m.samples}}），最长连续段
{{num:probe.c11m.max}} 词元，均值 {{num:probe.c11m.mean}}——占这个 {{num:probe.c11m.max_new}} 词元样本的
五分之一强（{{num:probe.c11m.match_share}}%）。Era A 的 A-260K 在 2024 年那套分词器上做同样的探测，也是
{{num:probe.a260k.matched}} / {{num:probe.a260k.samples}}，最长 {{num:probe.a260k.max}}、均值
{{num:probe.a260k.mean}} 词元（{{num:probe.a260k.match_share}}%）。拿逐样本列表自己算一遍，均值能与报告
对上——动手那一节就是这件事。这些连续段不是随机的：它们落在故事开头那些模板上，也就是第 12 章说的
“Once upon a time, there was a little girl named …”。

读一个 C-11M 的样本就能看出它的形状。提示 `Once upon a time`，贪心续写是 “Once upon a time, there
was a little girl named Lily. She loved to play with her toys and eat yummy food. One day, Lily found a big,
red apple in her yard.” 在一个人人都以“有个叫 Lily 的小女孩”开头的语料里，这些句子每一句都是最可能的续
写；在某个训练故事里按同样词序连续出现 28 个词元，是语料自己的高频句串在一起，不是查表——但也绝不是无
中生有。Era A 的样本在它自己的提示上也做同样的事：“One day, a little girl named Lily went to the park
with her mom”“There was a small cat named Mittens”——名字与句式一样，因为语料的模板一样。

为什么低的验证损失不能把这件事说清？因为验证切分是从同一种模板分布里取出来的：一个学会了在 “a little
girl” 后面说 “named Lily” 的模型，在验证故事上也会得到低损失，而这并不需要它写出任何新东西。探测对同一个
模型问的是另一个问题——不是“留出文本让你多惊讶”，而是“能不能在你的输出里找到你读过的文本”——这就是为
什么一章要两个数：损失（第 6 章）管预测，探测管来历。

你也许以为记忆会表现为整篇故事被背诵，而数字比那要小——而且不用做实验，模型的大小就先告诉你为什么。A-
260K 有 260,032 个参数，每个两字节（bf16）是 {{num:probe.a260k.weight_mb}} MB 的权重。它的训练语料是
Era A 的训练切分，698,220,094 词元；按冻结的 {{num:era_a.tok512.tokens_per_byte}} 词元每字节算是
{{num:probe.a260k.corpus_gb}} GB 文本。文本是模型的 {{num:probe.a260k.corpus_ratio}} 倍大。就算训练想存
点什么，它也存不下：没有那个空间。这种大小的模型能做的是压缩——统计模板、名字、连接词（“One day,”、
“she said”）的频率，然后复现一个模板**最可能的续写**；在模板化的语料里，这个续写恰好就是某句训练原文。

另一个重要的数是模型把这个语料看了几遍。基线在 698,220,094 词元的切分上训了 {{num:era_a.a260k.train_tokens}}
个词元：约 {{num:probe.a260k.epochs}} 个 epoch。C-11M 在 592,119,157 词元上训了 999,424,000 个词元：约
{{num:probe.c11m.epochs}} 个 epoch。所以探测的答案是（模型，数据）这一对的属性：一份模板化的语料被看了九
遍，教一个小模型背下它的开头；更大的模型看了一遍七，依然会背，只是略顺一些。

还可以问：32 个词元的匹配会不会纯属运气？不可能。一个 8 词元的 n-gram 是 512 个词上的 8 元组，所以 Era A
有 512^8 = 4.72 × 10²¹ 种可能的 8 元组，而训练流里只有 6.98 × 10⁸ 个位置；每个位置上偶然命中的概率是
{{num:probe.chance8}}。连续 20 个词元不是运气，而是模型以前产出过的句子——而且连续段越长越确定：每多一个
词元，偶然命中的机会就再除以一个词表大小。

还有一个读者会问的细节：为什么报告同时给最大值与均值，而不是一个“记忆分数”？因为两者回答不同问题。最
大值说的是“一个提示最多能把它带到多远”，是能力的上界；均值说的是“典型的命中是多长”，反映的是模型在常规
提示上的习惯。只报均值会掩盖那一个 34 词元的异常；只报最大值会让人以为每个样本都那么长。逐样本列表是两者
的原料，也是你自己做检验的入口。

## 公式

探测是一个不等式加一次搜索。对一个含 $m$ 个词元的样本 $s$ 与含 $N$ 个词元的训练流 $T$，在阈值 $n$ 下
的最长逐字匹配长度是

$$ \ell(s) = \max \{ k \ge n : \exists j,\ s_{i \ldots i+k-1} = T_{j \ldots j+k-1} \} $$

报告再把它在计划好的样本数 $b$ 上汇总：$\ell(s) \ge n$ 的样本数、最大值、命中样本上的均值。有两个协议
决定是公式的一部分，因为它们会改变 $\ell$：先把特殊 id 从样本里去掉（BOS 与 EOS 会匹配到任何一个边界，
把 9 词元的匹配变成 11 词元），以及把 $n$ 固定为 {{num:probe.c11m.n}} 词元——即“不是常见短语”的最短连续
段。

关于 $T$ 还要说一句：探测搜索的流是**训练**切分，不是整个语料。对 C-11M 它是 `tok2048` 的训练流，592,119,157
词元；对 Era A 是 `tok512` 流，698,220,094 词元。所以把两次探测放在一起比较，也是在比较两个分词器眼里的
“逐字”：一个 `tok2048` 的 28 词元匹配，比同样词元数的 `tok512` 匹配覆盖更长的英文，因为每个词元带着更多
字节。在同一个分词器内部，探测是诚实的；跨分词器，它给的是方向而不是距离。

本章算术的最后一行，对读论文最重要：样本里被抄下来的占比。这里样本是 {{num:probe.c11m.max_new}} 词元，
C-11M 的均值匹配是 {{num:probe.c11m.mean}}，所以输出的 {{num:probe.c11m.match_share}}% 是训练文本——大约
五分之一。其余的是生成出来的，这正是这些故事不会彼此塌成一团的原因：模型背出开头，再从它学到的分布续
写。

## 在 TinyLLM 里看哪里

探测在 `tinyllm/sample.py` 里，写它是为了能在比内存还大的流上跑：用 n-gram 指纹扫描，而不是后缀数组。指纹
是样本每个 $n$-gram 的滚动多项式哈希：

```python
def _ngram_hashes(tokens: np.ndarray, n: int) -> np.ndarray:
    """Rolling polynomial hash (uint64 wrapping) of every n-gram: shape [len(tokens)-n+1]."""
```

`longest_train_match` 先把样本的 8-gram 哈希一遍，然后以 8,000,000 词元一块走过训练流，找那些哈希；命中
时再逐词元精确核对（哈希不是证明），并向左右延伸找到完整长度。它的文档字符串写明了本章引用的那条协议：
“Special ids (<= EOS, i.e. BOS/EOS) are dropped from the sample first so document-boundary tokens cannot
create trivial matches.” `memorization_probe` 返回报告印出的那个字典——`n`、`samples`、`matches_ge_n`、
`max_match`、`mean_match_ge_n`、`per_sample`——命令行只在给了 `--probe-train-bin` 时才打开它，`--probe-n`
默认 8、`--probe-samples` 默认 6。探测是采样命令的一个备忘：`--max-new-tokens 128 --probe-train-bin
data/tokenized/tok2048/train.bin`，运行时把 `out.json` 写在 `samples.md` 旁边。

这个探测还有一处设计值得在公式之前说清，因为它解释了代码里的 `8,000,000`。训练流是 5.92 亿个 16 位 id
的数组——1.18 GB，比很多机器的余量内存都大——所以搜索以 800 万词元为窗口走：把窗口的 n-gram 哈希、与样本
的哈希求交、核对命中、继续。探测跑在主机 CPU 上，只要几分钟（Era A 那次在一颗 i7 上花了五分四十秒），这
正是合适的量级：记忆探测是生成了样本之后做的诊断，不是每一步的训练指标。

哈希扫描这一步值得再说一句为什么安全：滚动多项式哈希是 64 位、模 2^64 环绕的，样本的 8-gram 数与窗口里的
位置数都在百万量级，两个不相等的 n-gram 撞出同一个哈希的概率在这点规模上很低，但代码仍然在每次命中后做逐
词元比较（`np.array_equal`），并在哈希碰撞时继续找——所以结果不依赖哈希的运气。这也解释了为什么扫描可以按
块做：块之间只差一个 $n-1$ 词元的重叠（代码里读 `chunk + n - 1`），所以跨块边界的匹配不会丢。

`docs/data-notes.md` 记下了这个探测在**数据**层面抓到的另一件事：原始验证文件里有 6,601 篇故事逐字出现在原
始训练文件里，迁移时从训练侧把它们删掉了（第 12 章的故事）。那是把同一个探测反过来用——不问模型是否在背
训练文本，而问两个切分文件是否共享故事；验证切分里有 0.2% 是共享的，这是数据污染的 bug，不是语言的性质。

“均值为什么是随样本变的？”——因为它是在命中样本上取的均值，与最大值一样，都是这个小样本量（六个）估
计出来的。要拿它做结论时，逐样本的列表比均值更有信息：C-11M 的六个值从 22 到 34，跨度说明的是“开头模板
有多长”，不是“模型多诚实”。如果要做统计意义上的比较，至少要多提示、多温度、多样化提示类型，这也是为
什么这个探测被放在证据表里而不是被当成判决书。

## 动手

用报告印出的六个逐样本数，重算两个均值，以及 128 词元样本里逐字占比：

```
python3 -c "c=[32,33,25,23,22,34]; a=[35,22,22,15,16,12]; print(round(sum(c)/6,2), round(sum(a)/6,2)); print(round(sum(c)/6/128*100,1))"
```

它印出 `28.17 20.33` 与 `22.0`——C-11M 的均值、Era A 的均值（{{num:probe.a260k.mean_recomputed}}），
以及直接从训练语料里来的一小半。然后读报告自己的判词行：

```
grep -n "samples with match\|max match\|mean match" reports/2026-06-13-probe.md
```

它带着同样的数，加上你刚用过的逐样本列表（{{num:probe.c11m.p1}}、{{num:probe.c11m.p2}}、
{{num:probe.c11m.p3}}、{{num:probe.c11m.p4}}、{{num:probe.c11m.p5}}、{{num:probe.c11m.p6}}）。想亲眼看一次
命中，就打开 `runs/2026-06-13-probe/samples.md`，把样本 1 的开头与训练文件对一下。

最后，这个数与“泄漏”的关系值得一句：语料里 0.2% 的验证故事逐字出现在训练侧（6,601 篇），说明验证集并
不总是干净的；把这点当成模型记忆的证据是错的，把它当成数据卫生的问题才是对的。第 12 章处理它，本章的探
测则给出“记忆”这个概念的测量方式：不是印象，而是一段可复算、可换阈值、可换提示的长度分布，数字都在下面的证据表里。

## 三条常见误解

**误解一——“探测匹配到 28 个词元，所以模型把故事背下来了”。** 匹配的是**最长**那一段，是 128 词元样本
的 22%；剩下的一百词元是生成的，而匹配段落在语料重复了上百万遍的模板上。这里的记忆是语料的短语模式——这
是一个 260K 模型付得起的（它的权重 {{num:probe.a260k.weight_mb}} MB 对 {{num:probe.a260k.corpus_gb}} GB
文本），也是低验证损失所鼓励的。对这个数的正确读法是“这个开头最可能的续写是一句训练原文”，而不是“这个故
事被存下来了”。

**误解二——“记忆和泛化是两个盒子，模型落在其中一个”。** 它是阈值上量出来的一个谱：改 $n$ 计数就变；改
提示（从模板开头改成随机词）匹配就塌掉。探测之所以报出一个分布（逐样本长度、最大值、命中样本均值），正是
因为一句“记没记住”的判断会把它真正要害的东西藏起来——记住多少、在哪儿。

**误解三——“留出数据上 bpb 好看就说明模型没记”。** 两件事可以同时成立：模型既泛化了模板统计又背出了开
头，而留出切分只能告诉你它没有背**这个**切分的故事（这就是第 12 章必须先删掉 6,601 篇泄漏故事，切分才有意
义的原因）。记忆是关于训练语料与模型这对东西的问题，bpb 是关于它在某份字节上的预测的问题；本章这个探测回
答的才是第一个问题。

### 自测

1. C-11M 的六个匹配是 {{num:probe.c11m.p1}}、{{num:probe.c11m.p2}}、{{num:probe.c11m.p3}}、
   {{num:probe.c11m.p4}}、{{num:probe.c11m.p5}}、{{num:probe.c11m.p6}}：算均值并与
   {{num:probe.c11m.mean}} 对一下。
2. 为什么探测要从样本里去掉 BOS/EOS？不去掉会改变什么？
3. 一个模型有 260,032 个 bf16 参数。算出它的权重有多少 MB，并与 Era A 训练文本的
   {{num:probe.a260k.corpus_gb}} GB 比较。
4. A-260K 在切分上训了 {{num:probe.a260k.epochs}} 个 epoch，C-11M 训了 {{num:probe.c11m.epochs}}。匹配
   长度差 {{num:probe.gain_tokens}} 词元（{{num:probe.ratio}} 倍）能只用 epoch 解释吗？还有什么不同？
5. Era A 上偶然命中一个 8 词元匹配的机会是 {{num:probe.chance8}}。把同样的比值对 `tok2048` 写一遍，说明
   它让 C-11M 的证据更强还是更弱。

## 本章用到的证据

| 量 | 取值 | 来源 |
|---|---|---|
| C-11M 探测：样本数、命中数、最大值、均值 | {{num:probe.c11m.samples}} / {{num:probe.c11m.matched}} / {{num:probe.c11m.max}} / {{num:probe.c11m.mean}} | `reports/2026-06-13-probe.md` |
| C-11M 逐样本匹配 | {{num:probe.c11m.p1}}、{{num:probe.c11m.p2}}、{{num:probe.c11m.p3}}、{{num:probe.c11m.p4}}、{{num:probe.c11m.p5}}、{{num:probe.c11m.p6}} | 同一报告 |
| Era A 探测：样本数、命中数、最大、最小、均值 | {{num:probe.a260k.samples}} / {{num:probe.a260k.matched}} / {{num:probe.a260k.max}} / {{num:probe.a260k.min}} / {{num:probe.a260k.mean}} | `reports/2024-06-08-samples.md` |
| 训练流：tok2048 / tok512 | {{num:probe.c11m.train_tokens}} / {{num:probe.a260k.train_tokens}} 词元 | 两份报告 |
| 切分上的 epoch | {{num:probe.a260k.epochs}} / {{num:probe.c11m.epochs}} | 手算 |
| 权重对文本 | {{num:probe.a260k.weight_mb}} MB / {{num:probe.a260k.corpus_gb}} GB（{{num:probe.a260k.corpus_ratio}}×） | 手算 |
| 阈值 n | {{num:probe.c11m.n}} 词元 | 报告；`tinyllm/sample.py` |
| 删除的泄漏验证故事 | {{num:notes.leak.dropped}} | `docs/data-notes.md` |
| 探测的代码 | `longest_train_match`、`memorization_probe` | `tinyllm/sample.py` |
