<!--
status: draft
kind: demo
evidence: configs/a260k.yaml; tests/test_model.py
-->

# 7 · 260K 个参数是什么

## 问题

模型卡上写着 260,032 个参数。它们都在哪里？为什么恰好是这个数？

## 先建立直觉

这个模型里每个参数都是某个权重矩阵里的一个数，矩阵的种类只有几种（图 7-1）。从账本顶部往下读。

**嵌入**是一张每个词表条目一行的表：{{num:era_a.tok512.vocab}} 行、宽度 64，也就是
{{num:a260k.params.emb}} 个数。它把一个词元 id 变成一个向量，也是整个模型里唯一知道“词表存在”
的部分。然后上来**五个一模一样的块**。每个块以一次 RMSNorm 开头，它的参数只有一条增益向量，宽度
有多少就多少个数，一个范数 64 个数；接着是一次**注意力**，四个矩阵——查询和输出是全宽的，键和值
窄一些，因为模型用了分组查询注意力，键值头只有四个而不是八个——一共
{{num:a260k.params.attn_layer}} 个数；然后是第二次 RMSNorm；最后是一个 SwiGLU 类型的 **MLP**，
三个形状为 64 × {{num:a260k.params.hidden_dim}} 的矩阵，于是每个矩阵
{{num:a260k.params.mlp_matrix}} 个数，三个合起来 {{num:a260k.params.mlp_layer}}。一个块有
{{num:a260k.params.per_layer}} 个参数，五个块 {{num:a260k.params.blocks}} 个。模型尾部还有一次
RMSNorm 的增益，{{num:a260k.params.head}} 个数，以及把宽度 64 的向量变成每个词表条目一个分数的
输出头——它和嵌入表是**共享**的：还是那 {{num:a260k.params.emb}} 个数，倒过来读，不是第二份副本。
加起来：{{num:a260k.params.emb}} + {{num:a260k.params.blocks}} + {{num:a260k.params.head}} =
{{num:a260k.params.total}}。

<figure>
{{#include ../../../figures/07-1-parameter-ledger.zh.svg}}
</figure>

图 7-1 · 260K 个参数分布在哪里：大头是 MLP，嵌入只算一次

占比才是要记住的部分。MLP 拿走 {{num:a260k.params.mlp_total}} 个参数——模型的
{{num:a260k.params.share_mlp}}%；注意力拿走 {{num:a260k.params.attn_total}} 个——
{{num:a260k.params.share_attn}}%；共享的嵌入是 {{num:a260k.params.share_emb}}%，整个模型的范数增益
加起来只有 {{num:a260k.params.share_norm}}%。用一句话说：这主要是一摞小 MLP，每层挂一个注意力，
不是反过来。

每个矩阵干什么，值得各说一句，因为形状只有和它们做的事对上，计数才有意思。一个块里面：第一次
范数把送进来的宽度 64 向量重新缩放；`wq` 和 `wk` 把它变成查询和键，`wv` 变成值，`wo` 把注意力的
结果映回宽度 64；第二次范数在 MLP 之前做同样的事，而 MLP 的两个上场矩阵（`gate`、`up`）把 64 拓宽到
{{num:a260k.params.hidden_dim}}，一个下场矩阵再收回 64。注意力在每个块里读、写宽度 64 各四次；MLP
则是通过一个更宽的中间层，读、写各三次。模型里每个参数都在这些映射里，没有参数住在别处。

有个数字值得记在心里：按 float32 每个数四个字节算，一份权重大约一兆字节——260,032 个数并不是
大文件，半精度再减半。正因为如此，后面几章可以请你随意打开检查点看看，整个模型只占一张照片的
空间。它也意味着“更大的模型”永远是一个关于形状的说法，而账本公式会告诉你到底是哪个形状变大了。

配置的名字 `a260k` 就是对这个标题的取整：{{num:a260k.params.total}} 个参数，保留三位有效数字
就是“260K”。这种命名习惯——名字把账本取整后重复一遍——让报告的页眉一眼可读：某一章说这次跑的是
A-260K，读者就知道该翻哪本账。它也带一个小陷阱：按规模起名的两个模型可能落在取整边界的两侧，
要比就得比精确的和，不要比名字。

有两个设计选择在训练发生之前就能在算术里看见。MLP 的隐藏宽度是 {{num:a260k.params.hidden_dim}}，
不是凑整的 64 或 128：代码里的规则是 $8d/3$ 取整到 4 的倍数，宽度 64 算出来就落在
{{num:a260k.params.hidden_dim}}；三个 SwiGLU 矩阵共用这个宽度。键和值矩阵只有查询和输出的一半
（{{num:a260k.params.kv}} 对 {{num:a260k.params.qo}}），因为四个宽 {{num:a260k.params.head_dim}} 的
键值头拼出来是宽 {{num:a260k.params.kv_dim}} 的投影，而不是宽 64 的——第 16 章讲这个决定，这里它
只显成一个数。

整个模型没有任何偏置向量：每个线性层都是 `bias=False` 建的，RMSNorm 只有增益、没有偏置。所以账本
里几乎没有“看不见”的参数——图 7-1 的每一行就是整个模型，检查点占的空间基本上就是这个数乘以每个
数占的字节。

既然代码一行就能打出参数个数，为什么还要账本？因为只有知道它由什么组成，打出来的数才可检查。
“260,032 个参数”这句话有一百种方式出错——漏了共享、多了一个偏置、隐藏宽度差了四——发现的办法就是
把和摊在眼前，像图 7-1 这样逐项摆开。模型卡上只写“260,032”而没有账本的，是口号；把各项摆出来的，
才是一次测量。

还有一句话说清“五个块”是什么意思：这五个块形状完全一样、彼此独立，各自带着自己的权重，只是结构
相同。所以账本可以把一个块的数乘五，而不必一块块列；也因为结构相同，一个块里犯的错（比如漏掉一个
范数增益）会在总和里放大五倍——账本正是靠这一点让错误显形的。若哪天五个块不一样，乘五这一步就会
先失效，本章的整个算术也会跟着失效，这也算一种免费的检查。

最后提醒一句账本管不着的事：它只说明模型有多大，不说明它学得多好。{{num:a260k.params.total}} 这个
数会出现在报告的页眉里，和损失、每字节比特数并排出现，但它不是成绩，是体积。把两者放在一起看才是
对的读法：同样大小的两个模型可以差很多，同样损失的两个模型也可以差很多——第 10 章与第 21 章都在
做这种同一行报告里两个数对照的阅读训练。账本负责把“大”这个字变成可以算的数，别的数负责别的。

**2026-04-26 的更新——到了三个更大尺寸，这本账的形状没变。** 仓库现在还带 `b1m`
（{{num:b1m.params.total}}）、`c11m`（{{num:c11m.params.total}}）与 `d26m`
（{{num:d26m.params.total}}）三个配置；第 19 章把四本账并排放着。本章在 260K 画出的图案在放大
后依然成立：MLP 在每个尺寸上都占约三分之二；词表在这一章是 512 个词，后三个配置是 2048（所以嵌入的占比
先在 B-1M 处上升，随后被深度压下去）；中间宽度按 `multiple_of` 取整——这里是 4，那里是 64，这就是 B-1M
的中间宽度是 320 而不是 384 的原因。

## 公式

账本有一个比表格更短的闭式：

$$ N = L\left(2d^2 + 2\\,d\\,d_{kv} + 3\\,d\\,h + 2d\right) + d + V\\,d $$

其中 $d$ 是宽度（64），$L$ 是块数（5），$d_{kv}$ 是键值总宽度（{{num:a260k.params.kv_dim}}），
$h$ 是 MLP 隐藏宽度（{{num:a260k.params.hidden_dim}}），$V$ 是词表大小（{{num:era_a.tok512.vocab}}），
最后两项是收尾范数的增益（$d$）和共享的嵌入（$V d$）。每个权重矩阵对应一项：$2d^2$ 是查询和输出，
$2 d d_{kv}$ 是键和值，$3 d h$ 是 gate、up、down，$2d$ 是块里两个范数的增益。把配置代进去：

$$ 5 \times ({{num:a260k.params.qo}} + {{num:a260k.params.kv}} + {{num:a260k.params.mlp_layer}} + {{num:a260k.params.norm_layer}}) + {{num:a260k.params.head}} + {{num:a260k.params.emb}} = {{num:a260k.params.total}} $$

把 `tie_embedding` 设成 false，最后一项就翻倍——下面表里那个不共享的数
{{num:a260k.params.untied}} 就是这么来的。

这张图把两次计数放在同一把尺子上：上面是那张表只算一次的共享版本，下面是同一张表算两次的不共享版本，差出来的正好是一张表——{{num:a260k.params.emb}} 个数，占共享模型的 {{num:a260k.params.share_emb}}%。

<figure>
{{#include ../../../figures/07-2-tied-vs-untied-embedding.zh.svg}}
</figure>

图 7-2 · 共享与不共享嵌入——同一个 260K 模型：一张 {{num:a260k.params.emb}} 个数的表读两遍
就是 {{num:a260k.params.total}} 个参数；再加一张表则是 {{num:a260k.params.untied}}

把每一项具体乘出来，手算就是四步：$2d^2 = 2 \times 64 \times 64 = {{num:a260k.params.qo}}$；
$2 d d_{kv} = 2 \times 64 \times {{num:a260k.params.kv_dim}} = {{num:a260k.params.kv}}$；
$3 d h = 3 \times 64 \times {{num:a260k.params.hidden_dim}} = {{num:a260k.params.mlp_layer}}$；
$2d = {{num:a260k.params.norm_layer}}$。四项相加是 {{num:a260k.params.per_layer}}，乘五是
{{num:a260k.params.blocks}}。再加上收尾范数的 {{num:a260k.params.head}} 和嵌入的
{{num:a260k.params.emb}}，恰好是 {{num:a260k.params.total}}。这四步你应该能闭着眼做出来——第 19 章
会把同一套算术套到另外三个配置上，那时唯一变的就是这四个式子里代进去的数。

这个公式不是事后写的总结：它是代码里的一个函数，而且有测试断言它对每个随项目发布的配置都和实例化
出来的模型一致。正是这条断言让本章成立——图 7-1 的手算和代码自己的计数是两次独立的计算，必须
对得上。

它也说清了在这个规模下占比为什么长这样。由 $h \approx 8d/3$，MLP 项 $3dh$ 大约是 $8d^2$；注意力
项在 $d_{kv} = d/2$ 时是 $2d^2 + d^2 = 3d^2$。所以无论在哪个宽度，MLP 都是大项；而随词表增长的项
是嵌入——512 词表时是 {{num:a260k.params.share_emb}}%，如果同样的宽度配上一个大词表，它就会变成
最大项。换词表动一项；换宽度动所有项。两个动作都能在跑之前算完：给一份配置，账本不训练任何东西
就能给出它的大小，计划正是这样给候选规模排顺序的，不必先为每个规模花掉一个 GPU 小时。

## 在 TinyLLM 里看哪里

`configs/a260k.yaml` 里，决定整个计数的六个数就在最前面几行：`d_model: 64`、`n_layer: 5`、
`n_head: 8`、`n_kv_heads: 4`、`vocab_size: 512`、`multiple_of: 4`、`tie_embedding: true`。
`tinyllm/config.py` 里，闭式就在一个函数里：

```python
def count_parameters_formula(cfg: Config) -> int:
    """Closed-form parameter count of the Llama model (see PLAN section 4.1)."""
    m = cfg.model
    d = m.d_model
    per_layer = (
        2 * d * d  # q, o
        + 2 * (d * m.n_kv_heads * m.head_dim)  # k, v
        + 3 * d * m.hidden_dim  # gate, up, down
        + 2 * d  # two RMSNorm gains
    )
    head = d + (m.vocab_size * d if m.tie_embedding else 2 * m.vocab_size * d)
    return m.n_layer * per_layer + head
```

矩阵本身在 `tinyllm/model.py` 里声明：`RMSNorm` 只有 `self.weight`，别无他物；
`CausalSelfAttention` 用 `bias=False` 建 `wq`、`wk`、`wv`、`wo`；`SwiGLU` 建 `gate`、`up`、`down`；
`Block` 按 `norm1`、`attn`、`norm2`、`mlp` 的顺序摆好。共享输出头时，最后一次线性映射是
`F.linear(x, self.tok_emb.weight)`——嵌入矩阵被复用，所以只算一次。

让这一切保持诚实的断言在 `tests/test_model.py` 里：

```python
def test_param_count_matches_formula_tiny():
    cfg = _cfg(64, 2, 8, 4, 128, 4, True)
    model = Llama(cfg)
    assert sum(p.numel() for p in model.parameters()) == count_parameters_formula(cfg)
    assert count_parameters_formula(cfg) == 2 * 45_440 + 64 + 128 * 64
```

第二条断言是对一个玩具模型的手算检查：两块 `45_440`、收尾范数 `64`、128 词的嵌入。它就是本章的
算术，只是跑在一个小到能在测试里建出来的模型上。

同一个模块里还有两个读配置时值得知道的辅助：`ModelConfig` 暴露 `head_dim`（宽度除以头数）和
`hidden_dim`（$8d/3$ 取整到 `multiple_of`），于是公式不必重复这两条规则，配置算一次，模型和计数
都去读它；`validate()` 会拒绝形状对不上的配置，比如头数必须整除宽度、词表大小和层数必须为正等等。
于是一个参数计数是一个已经被代码确认过“建得出来”的配置的性质。

## 动手

在 TinyLLM 的检出目录里，一条命令把闭式和实例化出来的模型打在一起：

```
python -c "from tinyllm.config import load_config, count_parameters_formula as f; from tinyllm.model import Llama; c = load_config('configs/a260k.yaml'); m = Llama(c); print(f(c), sum(p.numel() for p in m.parameters()))"
```

它打印 `{{num:a260k.params.total}} {{num:a260k.params.total}}`：公式与张量求和一致。两个数一旦
不一样就停下来——其中必有一个不是你以为是的那副模型。然后跑 `pytest tests/test_model.py -q`，
不共享的变体和别的配置在那里也会被检查。如果你把 `p.shape` 加进循环，测试打印出的每个形状都该是
公式里的某一项，出现对不上的形状就是 bug。最后用铅笔做一遍账本：写出一个块的四项，加起来得到
{{num:a260k.params.per_layer}}，乘五得到 {{num:a260k.params.blocks}}，再加
{{num:a260k.params.head}} 与 {{num:a260k.params.emb}}，和本章标题对一下。如果你的和少了
{{num:a260k.params.norm_layer}} 或少了 {{num:a260k.params.head}}，那是把范数增益忘了——最常见的
漏项，因为它们是图里最小的两行。最后把结果取到三位有效数字，你就得到模型的名字 260K。要是你并没有真把这四步算一遍、只是照着上面
的答案抄，那就等于什么也没做——账本的价值恰恰在于它要求你自己把每一项乘出来。

## 三条常见误解

**误解一——“模型主要是它的词表”。** 这个模型里嵌入占 {{num:a260k.params.share_emb}}%，五个块
是剩下的（准确地说，注意力、MLP 和范数合计 {{num:a260k.params.share_attn}}%、{{num:a260k.params.share_mlp}}%
和 {{num:a260k.params.share_norm}}%）。随 $V$ 增长的是词表那一项，所以 512 词表下它并不大——而如果同样的宽度配上大词表，它
会接管整个模型。按“词表乘宽度”猜参数量，在这里差了八倍。

**误解二——“注意力才是贵的部分，所以 Transformer 才大”。** 在这个规模下注意力占参数的
{{num:a260k.params.share_attn}}%，MLP 占 {{num:a260k.params.share_mlp}}%。注意力是混合**位置**的
那部分，也是开销随序列长度增长的那部分；而本模型的参数主要是 MLP 的三个矩阵。两句话都对，只是
在说不同的预算——第 22 章量的是时间那一侧，那里的平衡又是另一个样子。要保持的习惯是：说清一个
说法谈的是哪个预算——参数个数、缓存的内存，还是每步的毫秒数。它们给各组件的排名并不一样，也没有
哪个排名等于“这个模型”。

**误解三——“tie_embedding 是个取整级别的小事”。** 不共享的话模型就有
{{num:a260k.params.untied}} 个参数而不是 {{num:a260k.params.total}}：多出一个“词表大小乘宽度”的
矩阵，输入时读一次、输出时再读一次。词表小时这是 {{num:a260k.params.share_emb}}%；换成大词表，
同样的选择就是整个模型里最大的一笔节省。它还意味着检查点里少一个矩阵要存——这正是本章能让你在
加载检查点之前就预测它大小的原因。从检查点的角度还能推出一步：权重文件的大小就是这个参数量乘上
每个数的字节数，再加几行元数据。哪天你拿到一个跟这个名字差得离谱的检查点，先回去查 `tie_embedding`
和 `vocab_size` 这两个字段，再查别的地方。

### 自测

1. 按公式算一个块：哪四项加起来等于 {{num:a260k.params.per_layer}}？
2. 键和值矩阵为什么比查询和输出小，小几倍？
3. 把 `tie_embedding` 设为 false，A-260K 会有多少参数？
4. 公式里有一项不随宽度变化。是哪一项？它的占比在 512 词表和 32K 词表之间怎么变？

## 本章用到的证据

| 数字 | 取值 | 来源 |
|---|---|---|
| 参数总数 | {{num:a260k.params.total}} | `configs/a260k.yaml`（`count_parameters_formula`） |
| 嵌入（共享） | {{num:a260k.params.emb}} | `configs/a260k.yaml`；`tests/test_model.py` |
| 每块的注意力、MLP、范数 | {{num:a260k.params.attn_layer}} / {{num:a260k.params.mlp_layer}} / {{num:a260k.params.norm_layer}} | `configs/a260k.yaml` |
| 一个块、五个块 | {{num:a260k.params.per_layer}} / {{num:a260k.params.blocks}} | `configs/a260k.yaml` |
| 一个 MLP 矩阵 | {{num:a260k.params.mlp_matrix}} | `configs/a260k.yaml` |
| MLP 隐藏宽度、键值宽度、头宽度 | {{num:a260k.params.hidden_dim}} / {{num:a260k.params.kv_dim}} / {{num:a260k.params.head_dim}} | `configs/a260k.yaml`；`tinyllm/config.py` |
| 占比：MLP / 注意力 / 嵌入 / 范数 | {{num:a260k.params.share_mlp}}% / {{num:a260k.params.share_attn}}% / {{num:a260k.params.share_emb}}% / {{num:a260k.params.share_norm}}% | 本章手算 |
| 不共享时的总数 | {{num:a260k.params.untied}} | `tests/test_model.py` |
| 报告中该模型的数 | {{num:era_a.a260k.params}} | `reports/2024-05-25-a260k-baseline.md` |
