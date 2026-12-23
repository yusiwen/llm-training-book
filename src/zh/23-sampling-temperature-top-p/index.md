<!--
status: draft
kind: demo
evidence: tinyllm/model.py; tinyllm/sample.py; tests/test_sample.py; reports/2024-06-08-samples.md
-->

# 23 · 采样：温度与 top-p

## 问题

模型交回来的是一行概率，不是一句话。一个词元是怎么从这一行里被选出来的，而温度和 top-p 这两个
旋钮，究竟改了这一行的什么？

先看清手里这一行有多大：它覆盖的是整个词表。512 词的词表（第 7 章的嵌入）也好，32,000 词的也好，一行里
常有一个明显的领头羊加一条长长的、接近零的尾巴，而“那些接近零的数能不能被挑中”正是 top-p 与 top-k 要
决定的事。贪心把整行读成一个整数下标；采样把整行读成一个分布。

## 先建立直觉

这一章里的一切都发生在网络**之外**。到第 1 章那个循环的这一步，模型已经产出了一行覆盖整个词表的
概率；解码器负责把这一行变成一个词元 id。图 23-1 把第 3 章那张玩具表（`upon` {{num:toy4.p_upon}}、
`a` {{num:toy4.p_true}}、`time` {{num:toy4.p_time}}、`once` {{num:toy4.p_once}}）并排送进三个解码器。

<figure>
{{#include ../../../figures/23-1-same-logits-three-decoders.zh.svg}}
</figure>

图 23-1 · 同一行概率，三个解码器：贪心塌成一根柱，温度 1.0 下采样原样不动，top-p 0.9 砍掉尾巴再归一化

从左往右读四栏。**贪心**就是 `argmax`：留下最高的那根柱，其余丢掉（{{num:toy4.p_upon}} → 1.00）。
**温度 1.0 下采样**就是这一行本身加上一次抽取。**top-p 0.9** 是一刀切，不是重新塑形：先排序，往下累加，
一直到累计和碰到阈值，把后面的全丢，再把留下的归一化。前三项加起来是 {{num:toy4.top_p_cum}}，已经
过了 0.9，所以值为 {{num:toy4.p_once}} 的 `once` 被丢掉，其余变成 {{num:toy4.top_p_upon}}、
{{num:toy4.top_p_a}}、{{num:toy4.top_p_time}}。

**温度**则是把整行重新塑形。在 softmax 之前把 logits 除以 $T$——因为这一行本来就出自 softmax，这等价于
把每个概率取 $1/T$ 次幂再归一化。$T = 0.5$ 时玩具表变尖：`upon` 从 {{num:toy4.p_upon}} 到
{{num:toy4.temp05_upon}}，尾巴从 {{num:toy4.p_once}} 到 {{num:toy4.temp05_once}}；$T = 2.0$ 时变平：
`upon` 是 {{num:toy4.temp20_upon}}，`once` 是 {{num:toy4.temp20_once}}。$T = 1.0$ 是恒等。所以两个旋钮
作用不同：温度是在柱子之间搬质量，top-p 和 top-k 改的是“有几根柱子能赢”。

贪心便宜且可复现，也会卡住。2024-06-08 那份采样报告用同一批检查点、同一批提示词各跑了一遍两个解码器，
把结果并排写下来，名字叫 `greedy` 与 `sample_T1.0_topp0.9`；在提示词 `One day, a little girl` 上，
贪心那段开始重复自己（`… It's not a toy. It's not a toy. It's not a toy. …`），采样那段则一路往下走，
虽然不总讲得通（`a cold rose`、`a fine journey`）。在另一个提示词 `Once upon a time` 上反过来：贪心那段
把故事撑住了，采样那段漂走了（`a special dishwasher`）。两个解码器都不是“模型的答案”：它们读的是
同一行，只是用了不同的规则。

实践里报告默认的那一对很说明问题：要可复现就引贪心；想知道这行分布里有哪些可能，就引
`sample_T1.0_topp0.9`。名字里温度明写着 1.0，没有塑形，所以它和贪心的唯一区别是谁撑过了那次抽取；
种子又让采样同样可复现：解码器里的随机并不等于不可复现，它只是多依赖了一个输入。

贪心为什么会自己兜圈子？因为一旦某段文字反复出现，那么在同样结尾之后的下一行分布里，那个“继续重复”的
词元往往又是最高的那根柱；贪心每步都取峰顶，于是一步一步走回同一句话。采样偶尔会走岔，于是得以离开这个
圈；代价是有时离开得太远。这段机制在 2024-06-08 那份报告的两段文本里都看得见，读者不妨对着那段 `It's
not a toy.` 的重复自己想一遍：如果当时不取峰顶，会怎样。

**top-k** 是更简单的一刀：留下最大的 $k$ 个概率，归一化，采样。它的弱点是 $k$ 固定：这一行很尖的时候，
`k = 10` 里会有九根几乎为零的柱子；top-p 约束的是留下的总质量——行很尖时它的集合就一个词元，行很平
时它的集合就很多，从不把数目写死。拿玩具表算一下 top-k 2，就是左边两栏那笔账：留下 `upon` 和 `a`，除以
0.80 归一化，得 {{num:toy4.topk2_upon}} 与 {{num:toy4.topk2_a}}，比原来更尖，因为被丢掉那两项的质量
总得有个去处。

还有一件事图里画不出来：解码器在**每一步**都跑。选一个词元、接到提示词后面、再跑一遍模型、得到新的一
行、再解一次：这就是第 1 章的循环里放了一个解码器。所以第一步的选择会改变第二步的行，一个偶尔挑中
中等词元的解码器，可能把整段生成带到贪心完全不会去的地方。这种复合效应就是为什么一种温度设置是一则
故事而不是一个统计量，也是为什么诚实比较两种设置要很多提示词加固定种子（第 24 章的采样报告印的是
整段生成，不是每一步的行）。

永远用贪心并不够：它只取峰顶，遇到模型不确定的地方也不会说“我不知道”，只会在几个差不多的
选项里硬选一个；而分布本身携带的信息（并列的可能、犹豫的程度）被丢掉了。反过来，采样也不是免费的：
温度开高，生成会飘离事实；top-p 开小，等于把“多样性”关掉。这一章的三个旋钮，说到底是在“稳”与“散”之
间选一个位置，而选哪个位置取决于你要这批输出做什么。

最后一块是**抽取本身**。`sample_token` 的最后一行是 `torch.multinomial(probs, …, generator=generator)`；
不给 generator 就不可复现，给了带种子的就复现。测试把它变成了契约：种子 7 跑两遍采样结果相同，换一个
种子采样文本会变而贪心文本不变，提示词的 token id 原封不动地出现在输出开头。

温度还有一种更口语的读法：把它当作“自信程度的旋钮”。$T$ 小于一，模型显得更笃定，行越来越尖，长尾几乎
归零；$T$ 大于一，模型显得更爱冒险，行被摊平，原本几乎不可能的选项也有了机会。它改的并不是模型本身：
网络一次也没变，只是同一行被取了不同的幂。“今天想让这个模型保守一点”并不需要重新训练任何东西。

## 公式

模型给出一行概率 $p$，三个解码器就是三条作用在它上面的规则。温度：

$$ p_i(T) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)} = \frac{p_i^{1/T}}{\sum_j p_j^{1/T}} $$

贪心是 $i^{*} = \arg\max_i p_i$；$T \to 0$ 时温度的 softmax 把全部质量压到 argmax 上，但代码并不去算
这个极限：它在 `temperature <= 0` 时分支，直接调 `argmax`。top-p 留下排序后**最小的**那个集合 $A$，
使累计概率达到 $p_{\text{thr}}$：

$$ A = \text{最小前缀，其 } \sum\_{i \in A} p\_i \ge p\_{\text{thr}}, \qquad p'\_i = \frac{p\_i}{\sum\_{j \in A} p\_j}\\ (i \in A),\\ \text{否则 } 0 $$

top-k 则是同样的式子，只是 $|A| = k$ 按名次而不是按质量定。代码施加的顺序是：先温度，再 top-k，再
top-p，最后抽取。这个顺序要写下来，因为三者不可交换：先改温度再切，切到的行形状和先切再改温度
不一样。拿玩具表算个具体的例子：先取 $T = 0.5$ 把行变尖（{{num:toy4.temp05_upon}}、{{num:toy4.temp05_a}}、
{{num:toy4.temp05_time}}、{{num:toy4.temp05_once}}），此时两项的累计就已经是 {{num:toy4.temp05_cum2}}，过了
0.9，于是 top-p 只留两个词元，归一化后是 {{num:toy4.temp05_topp_upon}} 与 {{num:toy4.temp05_topp_a}}，而
先切再改温度的那条路上，留下的集合是三个。同一组超参数，两种顺序，留下的词元集合不同。

## 在 TinyLLM 里看哪里

`tinyllm/model.py` 里的 `sample_token` 是一个二十行的函数，第一个分支就回答了“温度为零”那个问题：

```python
if temperature <= 0.0:
    return logits.argmax(dim=-1, keepdim=True)
scores = logits.float() / temperature
```

除之前转 float32，和 RMSNorm 里那份小心是同一个：这一行是个分布，而它是在更宽的格式里做除法的。
top-k 在 softmax 之前按分数把落选者设成 $-\infty$（`vals[:, -1:]` 之外）；top-p 在 softmax 之后的概率上
动手：

```python
sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
cum = torch.cumsum(sorted_probs, dim=-1)
drop = cum - sorted_probs > top_p
sorted_probs = sorted_probs.masked_fill(drop, 0.0)
```

第三行要细看，因为整个 top-p 规则就在一个布尔式里：`cum - sorted_probs` 是这个词元**之前**的累计概率，
当前缀已经超过阈值时，这个词元就被丢掉。对玩具表：`time` 之前累计和是 0.80（留下），`once` 之前是
{{num:toy4.top_p_cum}}（丢掉），正是图 23-1 那张图。剩下的概率被 scatter 回词表顺序、归一化，最后那
句 `torch.multinomial(probs, num_samples=1, generator=generator)` 就是那次抽取。

`tinyllm/sample.py` 把它包成报告：`SAMPLE_DECODERS` 是那一对（`greedy` = 温度 0，`sample_T1.0_topp0.9` =
温度 1.0 加 top-p 0.9），`generate_samples` 对每个提示词用同一个种子把所有解码器跑一遍，`write_samples_md`
带上报告页眉写出结果。上面引的 2024-06-08 那份文件带着 `config_hash`、`ckpt_sha256`、设备、dtype
（`fp32 sampling from bf16-trained weights`）和 torch 版本，所以一段引用的样本能追回到检查点与解码器。

`sample.py` 里还有两个不太显眼但很重要的函数：`longest_train_match` 在训练语料里找一段样本出现过的最长
连续串（按 n-gram 长度计数），`memorization_probe` 则用它去问“这段输出是记住了还是编出来的”。它们与
解码的关系是：越是贪心、越是低温，输出越容易贴回训练语料；越放开，越容易产出没见过的组合。第 24 章用
这两个函数把这个问题变成可以数的东西，所以这一章的采样旋钮和下一章的记忆探针是同一枚硬币的两面。

外层循环在 `Llama.generate` 里：它收 `max_new_tokens`、`temperature`、`top_k`、`top_p`、一个 `seed`，还有
两个要留意的参数：`use_cache`（第 18 章那条分岔）与 `eos_id`，后者让循环在模型吐出结束标记时提前停下。
`generate_samples` 对每个提示词固定种子，让每个解码器的抽取从同一处出发，并对每一个（解码器、提示词）组合
调一次 `generate`；它的文档字符串把这一对写出来：六个提示词乘两个解码器，每个提示词固定种子。

## 动手环节

在 TinyLLM 的检出目录里：

```
python -m pytest -q tests/test_sample.py
```

然后从同一个目录，用固定种子从一张固定的行里挑词元：

```
python -c "import torch; from tinyllm.model import sample_token; z=torch.log(torch.tensor([[0.50,0.30,0.15,0.05]])); print(sample_token(z,0.0).item()); g=torch.Generator().manual_seed(7); print([sample_token(z,1.0,top_p=0.9,generator=g).item() for _ in range(12)])"
```

它打印贪心的选择（下标 0），再打印温度 1.0、top-p 0.9 下的十二次抽取。把同一条命令里的温度改成 0.5，
抽取就挤到最前面那个词元身上；换种子，整串都换；把 `top_p=0.9` 去掉，下标 3 又会冒出来。注意这里用这一
行的 `torch.log` 当 logits，这样 softmax 能原样恢复玩具表；想在没有模型的情况下测解码器，这是个顺手的
技巧，也不需要任何检查点。

## 常见误解

**误解一：“温度 0 就是确定性采样”。** 温度为零的采样并非代码会做的事：它提前返回 `argmax`。$T \to 0$
的 softmax 极限确实是 argmax，但写成“确定性采样”把这个分支藏起来了——而且它要紧：温度 0 和 top-p 放在
一起时表现不同，因为那个提前返回根本不看 top-p 与 top-k。报告里解码器的名字把设置明写出来，也是同一个
理由：关于一个解码器的任何事，都不该靠语境去猜。同样，`temperature=1.0` 也不等于“什么也没做”：它只是把塑形变成恒等，`top_p` 那一刀照样会切。
代码的顺序是先按温度重排、再 top-k、再 top-p，写在公式那一节；两个旋钮各管一处。

**误解二：“top-p 是丢掉概率低于零点九的尾巴”。** top-p 约束的是留下的**累计**质量，不是任何单个词元：
玩具表里它留下了 {{num:toy4.p_time}} 的 `time`，远低于阈值，却丢掉了 {{num:toy4.p_once}} 的 `once`，
那才是一刀下去必须剪掉的尾巴。规则要读成“最小能凑够质量的集合”，而不是“概率超过某个数的词元”。顺带说，这也意味着 top-p 会自动适应
这一行的形状：模型很确定时它几乎等于贪心，模型很犹豫时它又近似于原样采样，这也是它比固定 $k$ 更常用的
原因。一个只有读代码才会注意到的细节：`top_p` 设成 1.0 等于把这一刀整个关掉。`cum - sorted_probs` 是
某根柱子之前的前缀和，总小于 1，越不过阈值；想留全部词元，把 `top_p` 留在 1.0 就好，温度不用动。
这也是扫参时两个旋钮得分开动的原因：温度一变，top-p 留下的集合就变（公式那一节的 $T = 0.5$
就把留下的集合从三个词元压到两个），两者不是独立的两次测量。

### 自测

1. 用玩具表，top-p 0.9 会留下哪些词元？它们的新概率各是多少？
2. 用 $p^{1/T}$ 的形式算出玩具表在温度 0.5 下的概率，并把最大的一项与 {{num:toy4.temp05_upon}} 核对。
3. 为什么 `temperature <= 0` 会在看 top-p 之前就返回？如果它不这样，图里哪一栏会变？
4. 在代码的 top-p 表达式里，`cum - sorted_probs` 是什么意思？它在玩具表里丢掉了哪个词元？
5. 2024-06-08 那份报告对每个提示词写了两个输出。页眉里的哪几样东西能让你把引用的输出钉到产生它的
   检查点上？

## 本章用到的证据

| 数字 | 取值 | 来源 |
|---|---|---|
| 玩具表那一行 | {{num:toy4.p_upon}} / {{num:toy4.p_true}} / {{num:toy4.p_time}} / {{num:toy4.p_once}} | 第 3 章的表（`facts/handcalc.toml`） |
| top-p 切点：累计与归一化 | {{num:toy4.top_p_cum}} → {{num:toy4.top_p_upon}} / {{num:toy4.top_p_a}} / {{num:toy4.top_p_time}} | 本章手算 |
| top-k 2 归一化 | {{num:toy4.topk2_upon}} / {{num:toy4.topk2_a}} | 本章手算 |
| T = 0.5：四个概率 | {{num:toy4.temp05_upon}} / {{num:toy4.temp05_a}} / {{num:toy4.temp05_time}} / {{num:toy4.temp05_once}} | 本章手算 |
| T = 2.0：四个概率 | {{num:toy4.temp20_upon}} / {{num:toy4.temp20_a}} / {{num:toy4.temp20_time}} / {{num:toy4.temp20_once}} | 本章手算 |
| 报告里的两个解码器 | `greedy`、`sample_T1.0_topp0.9` | `reports/2024-06-08-samples.md` |
| 采样的测试 | `test_generate_samples_deterministic_and_prefix` | `tests/test_sample.py` |
| 代码 | `sample_token`、`SAMPLE_DECODERS` | `tinyllm/model.py`、`tinyllm/sample.py` |
