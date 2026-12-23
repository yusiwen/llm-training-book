<!--
status: draft
kind: demo
evidence: tests/test_rope.py; tinyllm/model.py
-->

# 17 · RoPE：相对位置

## 问题

注意力用点积比较一个查询和一个键。这次比较怎么知道两个位置相隔多远、为什么答案又只取决于
距离？

## 先建立直觉

第 16 章的注意力有个洞：点积并不在乎顺序。同一堆向量换任何顺序喂进去，每个分数都一样，于是
“狗咬了人”和“人咬了狗”，对一个完全没有位置信息的模型来说，是两行一模一样的表。必须在比较
之前把位置放进查询和键里。

把一个具体的后果摊开看：句子“狗咬了人”与“人咬了狗”用的是同一批词元、只是顺序不同。如果没有位置
信息，模型在第一个位置看见的“狗”和在第三个位置看见的“狗”拿到的向量完全一样，注意力分数也一样，
于是两个句子对模型来说就是同一个输入。位置项必须改变点什么，而且必须改得让“谁在前面”能被比较
出来，旋转要解决的问题正是这个：不改变词元的内容，只改变它在比较时被摆成的角度。

本项目选的是 **RoPE**（旋转位置嵌入），它做的动作尽可能小：不往输入上加位置向量，而是把每个
查询和键的通道两两配对，**旋转**它们，角度随位置增长。宽为 $d$ 的头里，第 $i$ 对由 $m\theta_i$
旋转，$m$ 是位置，$\theta = {{num:era_a.a260k.rope_theta}}$ 是底数，频率
$\theta_i = \theta^{-2i/d}$。以本项目头宽 {{num:a260k.params.head_dim}} 算，就是四对，频率分别为
{{num:rope.freq0}}、{{num:rope.freq1}}、{{num:rope.freq2}}、{{num:rope.freq3}}：一对转得快，三对
越转越慢。

可以这样想象：一个头的八个通道是四个独立的旋钮，每到一个位置，每个旋钮按自己的角度转一下。位置
五的查询与位置三的键被转过的角度之差，在每个旋钮上恰好是两步的量；它们给出的分数只看这个差。

两个推论都看得见图 17-1。第一，旋转保持长度：旋转后的查询与原来的查询有相同的范数，于是 RoPE
没有给 softmax 增加需要吸收的尺度。第二点，也是整个设计的意义所在：位置 $m$ 的旋转查询与位置 $n$ 的
旋转键的点积只取决于差值 $m - n$。下面先给结论，再给手算，最后给代码，这个顺序便于你在任何时候回来核对。

<figure>
{{#include ../../../figures/17-1-rope-depends-only-on-m-minus-n.zh.svg}}
</figure>

图 17-1 · RoPE 按位置旋转查询与键；两者夹角是 (m − n)·θ，所以点积只取决于距离

从另一边看，RoPE 正是第 16 章那次带掩码的平均变成语言模型所需要的条件：softmax 那一行是对值的
加权平均，只要没有位置项，把同样的词元作任何排列都会产出同样的行。往嵌入上加一个学出来的位置
向量同样能解决排列问题，那也是更早的做法；选旋转，是因为它把位置放进**分数**而不是放进内容，
而模型本来就正是在分数里比较两个位置。顺带的好处是：没有位置参数要训练；角度就是一个公式，
除了被窗口长度卡住之外没有别的问题。

图 17-1 右边那张表是任何人都能验的手算：拿一个查询和一个键，都等于模式 $(1,1,1,1,0,0,0,0)$
（每一对的前半是 1、后半是 0），然后都旋转。每一对变成一个角度为 $m\theta_i$ 与 $n\theta_i$ 的单位
向量；第 $i$ 对对点积的贡献是 $\cos((m-n)\theta_i)$，整条点积就是四个余弦之和：距离为零时
{{num:rope.dot_d0}}，相差一 {{num:rope.dot_d1}}，相差二 {{num:rope.dot_d2}}。在 $(m, n) = (1, 0)$
算、在 $(2, 1)$ 算、在 $(5, 4)$ 算，答案每次都是同一个 {{num:rope.dot_d1}}；这是相对性，不是数值
巧合。

把上面那项手算逐步写一遍，这样它就不是一句断言：模式 $(1,1,1,1,0,0,0,0)$ 的每一对都是 (1, 0)，
旋转 $m	heta_i$ 之后变成 $(\cos m	heta_i,\\ \sin m	heta_i)$；键在 $n$ 处旋转后是
$(\cos n	heta_i,\\ \sin n	heta_i)$。这一对的点积是 $\cos m	heta_i \cos n	heta_i + \sin m	heta_i
\sin n	heta_i$，用两角差的余弦公式一眼就等于 $\cos((m-n)	heta_i)$。这正是“只取决于距离”的最直
观证明。四对的余弦分别是 $\cos 1$、$\cos$ {{num:rope.freq1}}、$\cos$ {{num:rope.freq2}}、$\cos$ {{num:rope.freq3}}（弧度）：前两项大约是零点五四和零点九九五，后两项几乎等于 1：角度太小了，加起来是这个 {{num:rope.dot_d1}}。快的那两对把距离分辨开，慢的那两对几乎不动、只负责把“数得清的大距离”记下
来，粗细两种尺度合起来才既分得开又记得住。

四个频率是一条几何阶梯：每一个大约是前一个的十分之一
（{{num:rope.freq0}} → {{num:rope.freq1}} → {{num:rope.freq2}} → {{num:rope.freq3}}），也正是
$\theta = 10000$、$d = 8$ 时 $\theta^{-2i/d}$ 给出的东西：指数 0、四分之一、二分之一、四分之三。
对相对性来说只有比值要紧；底数 $\theta$ 决定阶梯的尺度，是架构的超参数，之所以每份配置都记着它，
就是因为改了它，“附近”的含义就变了。

慢的和快的要放在一起：快的那个（$\theta_i = {{num:rope.freq0}}$，每步一弧度）在
{{num:era_a.a260k.block_size}} 个词元的窗口里转很多圈，因此能分辨彼此靠近的位置；慢的那个
（$\theta_i = {{num:rope.freq3}}$）在整个窗口里只转一小弧度，因此编码“我们已经走了多远”这种粗
尺度。多把尺子同时用，点积就同时拿到一把细的和一把粗的尺子，和用几个数位写一个数字是同一个
意思。

## 公式

对位置 $m$ 上一个通道对 $(x, y)$，旋转就是二维旋转矩阵作用在这一对上：

$$ \begin{pmatrix} x' \\\\ y' \end{pmatrix} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\\\ \sin m\theta_i & \cos m\theta_i \end{pmatrix} \begin{pmatrix} x \\\\ y \end{pmatrix} $$

旋转可以复合：先给查询乘 $R_m$、再给键乘 $R_n$ 然后取点积，等于让查询不动、把键乘 $R_{n-m}$：

$$ \left\langle R_m q,\\ R_n k \right\rangle = \left\langle q,\\ R_{n-m} k \right\rangle $$

这就是“分数只取决于 $n - m$”的一行证明。按对写出来：设 $q = (a, b)$、$k = (c, d)$，点积是
$(ac + bd)\cos((n-m)\theta_i) + (ad - bc)\sin((n-m)\theta_i)$，仍然只是差值之差的函数。全程不
增加任何参数：$\theta$ 是常数，余弦与正弦的表由位置索引一次算出，第 7 章那个参数量一点没变。

顺带说清为什么“保范数”要单独一个测试：旋转矩阵是正交的，所以 $R_m$ 不改变任何向量的长度，
也就不会把查询和键的点积整体放大或缩小。对一个下游马上要进 softmax 的分数来说，这是很实在的性
质：位置信息通过夹角进来，而不是通过幅度进来，softmax 的温度因此不必为“位置越远分数越大”去
做任何补偿。

公式旁边有两条限定得说。第一，RoPE 只施加在查询和键上，从不施加在值上：旋转值会把输出向量本身
也转掉，没人要这个。第二，本项目的代码把余弦、正弦表建到 `max_seq_len`（这里是 512）：旋转公式
本身没有“终点”，但表有，超出了是索引错误，不是优雅的外推。第 21 章讨论更长窗口时就要从这个表
开始。

## 在 TinyLLM 里看哪里

`tinyllm/model.py` 把整套机制放在两个小函数里。`precompute_rope` 在模型构造之后建表：

```python
exponent = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim
inv_freq = 1.0 / (theta**exponent)
positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
freqs = torch.outer(positions, inv_freq)
return freqs.cos().to(dtype), freqs.sin().to(dtype)
```

四行：指数 $2i/d$ 取成一个序列、逆频率、位置与频率的外积（角度表）、以及它的余弦与正弦。位置
$m$ 与第 $i$ 对的角度就是一个乘积：没有可学的参数，没有东西要训。`apply_rope` 随后旋转一个头
的张量，把通道向量的前半与后半配对：

```python
half = x.shape[-1] // 2
x1, x2 = x[..., :half], x[..., half:]
c = cos[None, None, :, :].to(dtype=x.dtype)
s = sin[None, None, :, :].to(dtype=x.dtype)
return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
```

它和公式那一节里的旋转矩阵是同一个东西，只是写成了一次对整个批、所有头的版本。第 16 章的 `forward` 在
`scaled_dot_product_attention` 之前对 `q` 和 `k` 调用它：顺序就是整个机制。

表每个设备只建一次并在模型上缓存，前向时再切片：

```python
    def _rope(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if device not in self._rope_cache:
            self._rope_cache[device] = precompute_rope(
                self.cfg.max_seq_len, self.cfg.head_dim, self.cfg.rope_theta, device=device
            )
        return self._rope_cache[device]
```

然后 `cos = cos_full[past_len : past_len + t]`，`sin` 同样，其中 `past_len` 是缓存里已有的位置数。
这个切片正是带缓存生成能成立的原因：第 $k$ 步生成时进来的那个词元，拿到的是位置 $k$ 的旋转，
不是位置零的。就在它前面，`forward` 会用 `ValueError` 拒绝 `past_len + t > max_seq_len`：窗口
限制写在代码里，不是写在散文里。

把表缓存起来而不是每步重算，是个小但实际的工程决定：表只依赖 `max_seq_len`、`head_dim` 与
`rope_theta`，这三样在训练期间都不变，所以每个设备算一次就够；而缓存以设备为键，是因为表要和输入
张量在同一块设备上，换卡（比如先在 CPU 上冒烟再上 GPU）就得各自留一份。`forward` 里那句
`past_len + t > max_seq_len` 的检查把“长度超窗”从一种隐隐约约的隐患变成一个当场
报错的断言，而这条断言正是后面讨论窗口扩展时有底线的依据。

`tests/test_rope.py` 就是这套东西的规格说明，三个测试：位置 0 是恒等旋转，且表的值留在 [−1, 1]
内；相对性成立（把两条序列同时平移四个位置，被平移子块的 logits 与原来一致）；以及每个向量的
范数不变。中间那条是这里要紧的：它把相对性表达成两块矩阵的比较，容差 $10^{-5}$。它的写法是：
并不是检查某一个点积，而是把整条序列平移四个位置、再把平移后的那段 logits 与未平移的比较。
检查一块输出的不变量，比检查一条公式更不容易被糊弄。

读那份测试时还可以看它的“松紧”：容差写的是 $10^{-5}$ 而不是“大概差不多”，并且它比较的是平移
后的整块 logits，而不是单独一条点积；范数测试对每个向量、每个位置都查。测试写得越像一个不变量，
它能守住的就越宽；这比多写十个例子值钱。

## 动手环节

在 TinyLLM 的检出目录里，先跑测试：

```
python -m pytest -q tests/test_rope.py
```

再一行算出图 17-1 的数：

```
python -c "import torch; from tinyllm.model import precompute_rope, apply_rope; cos, sin = precompute_rope(8, 8); pat = torch.tensor([1.,1.,1.,1.,0.,0.,0.,0.]); q = pat.expand(1,1,8,8).clone(); qr = apply_rope(q, cos, sin); print([round(float((qr[0,0,m]*qr[0,0,n]).sum()), 3) for m,n in ((1,0),(2,1),(5,4),(3,3))])"
```

它打印 `[3.535, 3.535, 3.535, 4.0]`：每一对相差一的位置都是同一个 {{num:rope.dot_d1}}，两个位置
相同时是 {{num:rope.dot_d0}}。把 `theta` 换成别的底数，这些数会动；只改位置、不改距离，它们不动。不妨把底数改成 100 再算一遍：四对频率都变，相差一位置的点积也会离开 {{num:rope.dot_d1}}，配置文件里因此必须写 `rope_theta`，它不是个装饰。
有一个锚点要记住：距离为零时两次旋转相消，点积必须等于没旋转的点积，对上面那个模式就是它的
平方范数 {{num:rope.dot_d0}}。哪天有人改代码改到“同一位置”这个值不再是它，那么还没开始训练，表
就已经是错的。

## 三条常见误解

**误解一：“RoPE 是往嵌入上加一个位置向量”。** 那是更早的做法（学出来的或正弦的绝对位置嵌入，
加在输入上）；RoPE 什么都不加、什么都不学。它用由位置算出来的角度，把查询和键的通道成对地旋转。
证据在参数量里：RoPE 的存在不改变第 7 章的算术，`precompute_rope` 里也看不到任何
`nn.Parameter`。

**误解二：“相差一时点积相同，是因为向量相同”。** 相同是因为旋转可以复合：旋转后的查询与旋转
后的键之间的**夹角**只取决于位置之差，与绝对位置无关。所以同一段代码在位置 0→1 和位置 4→5 给出
同样的分数：在旋转下留下来的是范数和相对夹角，位置本身从不直接进入点积。

**误解三：“RoPE 去掉了上下文窗口的限制”。** 公式里确实没有上限，实现里有：`precompute_rope`
是带着 `max_seq_len` 调的，表就只有那么多行；这个模型的表覆盖 {{num:era_a.a260k.block_size}} 个
词元的窗口，再往前跑就是索引错误（或者在那些把表延长的项目里，成为一个需要自己单独测量的外推
问题）。而相对性恰恰是这个外推问题值得一问的原因。记住这一点：一个公式是否优雅，和一份实现能跑多长是两回事；本书凡说“窗口”，说的都是实现里的那个数。

### 自测

1. 四对频率、底数 {{num:era_a.a260k.rope_theta}}，哪一对转得最快、哪一对最慢？
2. 为什么旋转后的查询与键的点积只是 $m - n$ 的函数？给出那一行理由。
3. 给查询向量施加 RoPE 之后，它的范数怎么变？项目里的测试为什么要检查这一点？
4. 代码把表建到 `max_seq_len`。要支持更长的窗口，需要做什么？
5. 带缓存生成时，`forward` 为什么在 `past_len` 处切余弦表，而不是从零切？

## 本章用到的证据

| 数字 | 取值 | 来源 |
|---|---|---|
| 底数 θ | {{num:era_a.a260k.rope_theta}} | `configs/a260k.yaml` |
| 头宽 | {{num:a260k.params.head_dim}} | `configs/a260k.yaml` |
| 四对的频率 | {{num:rope.freq0}}、{{num:rope.freq1}}、{{num:rope.freq2}}、{{num:rope.freq3}} | `tinyllm/model.py`（`precompute_rope`） |
| 手算点积：同位置、相差一、相差二 | {{num:rope.dot_d0}} / {{num:rope.dot_d1}} / {{num:rope.dot_d2}} | 本章手算 |
| 相对性测试、范数测试 | `test_rope_relative_property`、`test_rope_preserves_norm` | `tests/test_rope.py` |
| 建表覆盖的窗口 | {{num:era_a.a260k.block_size}} | `configs/a260k.yaml` |
