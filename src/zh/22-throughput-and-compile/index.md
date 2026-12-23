<!--
status: draft
kind: measured
evidence: reports/2026-05-24-compile.md; reports/2025-07-15-throughput-2080ti.md; reports/2026-12-24-d26m-1b.md; reports/2026-12-24-d26m-2b.md; tinyllm/train.py
-->

# 22 · 吞吐与编译

## 问题

同配置、同数据、同 GPU 的两次运行，墙钟时间能差出几个小时。解释这个差距的是哪些数，`torch.compile` 又到底什么时候真的省时间？

## 先建立直觉

吞吐就是一句算术：每步的词元数除以每步的秒数。A-260K 上一步吃 `batch × block` = {{num:dev.tokens_per_iter}} 个词元，循环会报这一步花了多久：eager 模式 {{num:compile.a260k.eager_ms}} 毫秒，开 `--compile` 是 {{num:compile.a260k.compiled_ms}} 毫秒。两个一除就是词元每秒，报告把两行都印出来。

图 22-1 把仓库的四个配置放在同一块 GB10 上比较，eager 对 compile。从左到右读每一对柱子：compiled 对 eager 的加速分别是 {{num:compile.a260k.speedup}}×、{{num:compile.b1m.speedup}}×、 {{num:compile.c11m.speedup}}×、{{num:compile.d26m.speedup}}×；它们真实、可复现，而且模型越大越明显。也读一读高度：最小的模型参数比 C-11M 小 44 倍（{{num:launch.ratio_params}}×），每步却要 {{num:compile.a260k.eager_ms}} 毫秒对 C-11M 的 {{num:compile.c11m.eager_ms}} 毫秒，只快 2.96 倍。它每步的词元数还是两倍，所以按词元算是 {{num:launch.a260k.us_per_token}} 微秒对 {{num:launch.c11m.us_per_token}} 微秒：每词元的代价涨了 {{num:launch.ratio_us}} 倍，而参数涨了 44 倍。

<figure>
{{#include ../../../figures/22-1-throughput-and-compile.zh.svg}}
</figure>

图 22-1 · 吞吐与编译：四个配置在 GB10 上每个优化器步的毫秒数，eager 对 `torch.compile`，图上还印着词元每秒与运行协议

这个不匹配就是本章的第一课：**GPU 上的小模型受发射限制（launch-bound），不受算力限制。** 一个 transformer 步是几百次小的核函数发射——每个矩阵乘、每个范数、每次注意力调用各一次，每次都是几微秒的 CPU 派发加几微秒的 GPU 工作。矩阵只有 64 或 128 宽时，发射时间就是这一步的大头；384 或 512 宽时，同样几次发射扛着重得多的算术，GPU 才真正忙起来。这就是为什么小配置换不来与体积成比例的速度，也是为什么一个不说清配置（`batch × block`、dtype、设备、torch 版本）的测量根本不算吞吐测量。公平的比较先在名字前说出步长、dtype、设备和 torch 版本，再谈加速，而柱子下面那行协议是图的一部分，不是可以丢掉的脚注。

还有一点词要交待。GPU 不会把一步当成一条指令跑；框架提交的是一串**核函数发射**，每个都是 CPU 发出、由 GPU 异步执行的小函数调用。对 64 宽的隐藏状态，一次矩阵乘只是很小的网格：CPU 还没把后面的发射排完，GPU 已经把前面那个跑完了，于是这一步的长短就等于发射队列的深度。“发射受限”的实际含义就在这里；解法要么是把矩阵变大（更大的配置），要么把发射变少（把它们融合，`torch.compile` 干的就是这件事）。

第二课关于 compile 那一栏。`torch.compile` 把 Python 前向追踪成图、融合逐元素运算、减少发射次数，然后跑编译好的图，代价是先付一笔追踪与编译的预热时间。200 步合成数据的总时长告诉你预热有没有回本：A-260K eager {{num:compile.a260k.total_eager_s}} 秒对 compiled {{num:compile.a260k.total_compiled_s}} 秒，短跑上 compiled 反而**更慢**。C-11M 讲的是另一个故事：{{num:compile.c11m.total_eager_s}} 秒对 {{num:compile.c11m.total_compiled_s}} 秒，所以这张表在没读协议之前什么都说明不了：稳态那一栏取的是两百步里的最后五十步（第 150–199 步），不含预热；总时长那一栏含预热。

吞吐数离了协议就没有意义，这也是图 22-1 把协议印在图上的原因。要交代四件事。词元是什么：合成 id（从词表里随机抽的批，只量循环本身，不量数据加载），还是第 14 章那种真实的采样窗口。一步有多大：`batch × block`，以及计时里有没有夹着验证跑。排掉了多少预热：这里稳态取的是周期性日志行的最后两行，也就是第 150–199 步，所以追踪时间不在速率里。还有机器：设备、dtype、torch 版本。2024 年 A-260K 的基线在 A2000 上跑了 {{num:era_a.a260k.iters}} 步、墙钟 {{num:era_a.a260k.wall}}、{{num:era_a.a260k.ms_per_iter}} 毫秒每步，那是夹着验证的真实运行；同一份配置的 200 步合成数据在 GB10 上印 {{num:compile.a260k.eager_ms}} 毫秒每步：两个都说得通的数，拿来当“谁更快”比就毫无意义。2080 Ti 的报告把这个差距量化了：它的 500 步合成速率（{{num:tput2080.tok_s}} tok/s）比真实的端到端运行（{{num:dev.2080ti.tok_s}} tok/s）快约百分之三，后者还要加载数据、跑周期性验证评估并打印那些 `VAL` 行。

同一套协议纪律也适用于显存，而 compile 也动它。把一串逐元素运算融掉意味着它们的中间张量不再各占一块，峰值因此下降：A-260K 从 {{num:compile.a260k.peak_eager_gb}} 降到 {{num:compile.a260k.peak_compiled_gb}} GB，C-11M 从 {{num:compile.c11m.peak_eager_gb}} 降到 {{num:compile.c11m.peak_compiled_gb}} GB。那是副产品而不是目标，但在 GB10 这种 GPU 与主机共享同一池统一内存的机器上，更低的峰值就该写进报告，理由和吞吐数一样：它决定这台机器上还能放什么。

而大家之所以在乎 ms/iter，是因为要拿它投影到你马上要开的那次运行上：步数乘 ms/iter。A-260K 的 10 万步按 eager 速率是 {{num:compile.a260k.hours_eager}} 小时，按 compiled 是 {{num:compile.a260k.hours_compiled}} 小时；C-11M 的 30,500 步是 {{num:compile.c11m.hours_eager}} 小时对 {{num:compile.c11m.hours_compiled}} 小时。那句投影是对墙钟的承诺，而和所有承诺一样，它的可信度就等于每步那个数背后的协议。

换算成直觉：eager 的 {{num:compile.a260k.eager_ms}} 毫秒每步意味着每秒十步多一点；一步就是 {{num:dev.tokens_per_iter}} 个词元，所以每秒三十多万个词元，一天下来能过几十亿个词元。而最小配置和最大配置之间的差距并没有按参数比例走：参数少四十四倍，每步只省三倍时间，这是发射受限的指纹。把这两点放在一起，就能理解为什么“预算多少小时”这种问题在写代码之前就该用 ms/iter 算清楚：第 10 章那套学习率日程是按步数写的，而步数折成小时要用这里的数。

还有一个读者常问的问题：为什么第 0 步的日志不算进稳态？因为第一次迭代要建立 autocast 状态、初始化优化器状态，还可能触发第一次编译；把它算进去得到的“每步时间”不反映后面那九万九千九百九十九步。报告只取最后两行日志，就是用最稳的那一段代表整次运行。

## 公式

报告用三行算术就能讲清。词元每秒：

$$ \text{tok/s} = \frac{\text{batch} \times \text{block}}{t_{\text{step}} / 1000} $$

以及报告还会印的有效 TFLOPs，按每个词元 $6ND$ 的常规算法：

$$ \text{TFLOPs} = \frac{6 \\, N \cdot \text{tok/s}}{10^{12}} $$

那个 6 有个来历：一个词元经过模型，前向大约 $2N$ 次乘加（每个参数一次乘一次加），反向大约是前向的两倍（对激活和对权重的梯度各要一次乘）。于是一次前向加反向约 $6N$。这只是数量级上的账，不含注意力里随序列长度平方的那部分，所以小序列下它跟实测吻合得很好，长序列下会偏低，这也是各报告把它叫“有效（effective）”TFLOPs 的原因。

对 A-260K 在 {{num:compile.a260k.eager_tok_s}} tok/s 是 {{num:flops.a260k.eager}} TFLOPs（compiled： {{num:compile.a260k.compiled_tok_s}} tok/s、{{num:flops.a260k.compiled}} TFLOPs）；C-11M 是 {{num:flops.c11m.eager}} 对 {{num:flops.c11m.compiled}}。把它们放在各设备自己的峰值旁边读：同样的算术在 2080 Ti 的 {{num:tput2080.tok_s}} tok/s 上给出 {{num:tput2080.tflops}} TFLOPs，正是那份报告印的数：每行一个数，永远不要一个没有分母的“加速”。

第三个是回本问题，是一次减法：短跑的总时长里含 compile 的预热，于是 compiled 追平 eager 的步数是

$$ n^{*} = \frac{T_{\text{compiled}} - N \\, t_{\text{compiled}}}{t_{\text{eager}} - t_{\text{compiled}}} $$

时间以秒计，$N$ = 200 是这次运行的步数。代入 A-260K：（{{num:compile.a260k.total_compiled_s}} 秒 − 200 × {{num:compile.a260k.compiled_ms}} 毫秒）除以两种步时之差（{{num:compile.a260k.eager_ms}} − {{num:compile.a260k.compiled_ms}} 毫秒）≈ {{num:compile.a260k.crossover_steps}} 步；C-11M： {{num:compile.c11m.crossover_steps}} 步；D-26M：{{num:compile.d26m.crossover_steps}} 步。模型越大，compile 越早回本，所以报告的建议是“长跑和大配置再用 compile”，而不是一句“用 compile”。两次完整长度的 D-26M 运行后来在整段日程上证实了稳态速率，不只是一次 200 步的基准：1B 词元（{{num:d26m_1b.steps}} 步）在 {{num:d26m_1b.wall_s}} 秒里平均 {{num:d26m_1b.tok_s}} tok/s，2B 词元（{{num:d26m_2b.steps}} 步）在 {{num:d26m_2b.wall_s}} 秒里平均 {{num:d26m_2b.tok_s}} tok/s——都开着 `--compile`，预热与验证都算在同一段墙钟里（`reports/2026-12-24-d26m-1b.md`、`reports/2026-12-24-d26m-2b.md`）。

## 在 TinyLLM 里看哪里

`tinyllm/train.py` 把这个开关写得刻意地小：

```python
def wrap_model_for_compile(model: torch.nn.Module, enabled: bool) -> torch.nn.Module:
    """Optionally wrap the model with torch.compile; eager execution stays the default."""
    if not enabled:
        return model
    return torch.compile(model)
```

周围三个细节就是设计。第一，编译后的包装对象从不持有权重：`base_model = Llama(cfg)`，优化器建在 `base_model` 上，只有前向与反向走包装对象（`model = wrap_model_for_compile(base_model, args.compile)`），所以检查点与评估仍然用同一个 `base_model` 工作。第二，`configure_device_fallbacks` 在 GB10 上把 SDPA 核钉成 `mem_efficient`（flash 与 cuDNN 在那上面不可用），它的文档字符串还写着默认保持 eager。第三，计时来自循环自己：每个日志间隔都写 `row["tok_per_s"] = tok_total / elapsed`，所以报告的那几栏是从日志末尾读出来的，不是另外拿秒表重测的。`tests/test_compile.py` 用两条断言守住这个开关：false 是恒等函数，true 对给它的模型调用 `torch.compile`。

报告的吞吐栏就是循环自己的行字段，每个日志间隔写一次：

```python
row["tok_per_s"] = tok_total / elapsed
row["tflops"] = 6.0 * n_params * tok_total / elapsed / 1e12
row["peak_mem_gb"] = ...
row["elapsed_s"] = elapsed
```

编译报告里的“稳态”列就是日志最后两行 `STEP` 行，“总时长”列就是这次运行最后的 `elapsed_s`：没有另一只秒表，没有重打一遍。`scripts/verify.sh` 的 20 步 CPU 确定性冒烟用的也是同一个循环，所以即使一台没有 GPU 的机器也在走产生这些数的同一条代码路径。

数字从哪儿来和代码一样重要。`docs/hardware.md` 记着设备顺序的坑（host45 上 torch 把 2080 Ti 看成 `cuda:0`、A2000 看成 `cuda:1`，与 `nvidia-smi` 相反）以及精度规则（`autocast_for_capability`：sm_80 及以上用 bf16，以下用 fp16 加 GradScaler）。2025-07-15 那份报告是同一份配置在 2080 Ti 上 fp16 跑的： {{num:tput2080.tok_s}} tok/s、{{num:tput2080.ms_iter}} 毫秒每步（500 步合成），并交叉核对了真实的端到端运行 {{num:dev.2080ti.tok_s}} tok/s，大约慢百分之三，因为它要读数据也要做验证。第 21 章那些 GB10 数字出自同一个循环、同一种日志，所以能与这些并排放。

合成数据那条路径还有一个开关：`--synthetic` 时循环不碰磁盘，批由 `synthetic_batch(batch_size, block_size, vocab_size, seed, step)` 现算，它的随机数生成器按 `seed * 100_003 + step * 7 + 1` 播种，所以同一份配置两次跑出同一批词元。编译报告可以安心只跑 200 步，原因就在这里：它量的是循环，不含数据加载，而且每一步的输入都可复现。真实数据时把 `--synthetic` 去掉、给上 `--data-dir`，走的是第 14 章的 `DocumentSampler`，两条路径共用同一个 `train_steps` 与同一套计数字段。

## 动手环节

用编译报告自己的两栏，重算它的两个头条数：每步词元数除以每步毫秒数，以及随之而来的有效 TFLOPs。

```
python3 -c "print(round(65536/0.09294), round(65536/0.05278)); print(round(6*260032*(65536/0.05278)/1e12, 3))"
```

它印出 eager 与 compiled 的速率（取整到最接近的词元，对应表里的 {{num:compile.a260k.eager_tok_s}} 与 {{num:compile.a260k.compiled_tok_s}}，差别只在印出 ms/iter 的舍入），以及 compiled 那趟的有效 TFLOPs： {{num:flops.a260k.compiled}}。然后用公式算回本步数：

```
python3 -c "print((25.67-200*0.05278)/(0.09294-0.05278))"
```

{{num:compile.a260k.crossover_steps}}，与本章手算的数一致。

compile 对更大的模型增益更高，可以这样想：融合减少的是每步里“发射的个数”。小配置里发射本来就占了大半，融合能省的绝对时间有限（A-260K 每步省四十来毫秒，约 {{num:compile.a260k.speedup}}×）；大配置里每个发射已经背着更重的算术，融合掉的中间张量、省下的显存读写占比更大，所以 C-11M 得到 {{num:compile.c11m.speedup}}×。这也解释了为什么同一份代码在不同尺寸上的加速比是 1.7 到 2.4 这一条带，而不是一个常数。

## 常见误解

**误解一：“小模型更快，所以训得更快”。** 按步是快，按 FLOP 不是：小模型的一步被固定的发射开销占满，所以它既不会快 44 倍，也不会按比例缩下去。而且一个配置的墙钟不代表另一个：只有在同样的 `batch × block`、dtype、设备和 torch 版本下才能比 ms/iter，而且要写出来（本书的规矩：协议印在图上，见图 22-1）。

**误解二：“compile 让所有东西都变快一点五倍”。** 这里增益是**稳态**下 {{num:compile.a260k.speedup}}× 到 {{num:compile.c11m.speedup}}×；200 步短跑的总时长对最小的配置反而比 eager 差（{{num:compile.a260k.total_compiled_s}} 秒对 {{num:compile.a260k.total_eager_s}} 秒），因为追踪与编译吃掉了这次运行的大约十五秒。compile 是一笔交易：你先付一笔固定的预热，再买一个更小的每步代价；回本点对 A-260K 在 {{num:compile.a260k.crossover_steps}} 步，对 C-11M 在 {{num:compile.c11m.crossover_steps}} 步。

**误解三：“有效 TFLOPs 就是 GPU 挣到的性能”。** 那是 $6ND/t$（每词元每参数六个 FLOP 乘模型大小乘词元速率），算的是前向加反向**本该**做的算术，不是硬件正忙着做的算术。在发射受限的小配置上墙钟大半是派发，所以 TFLOPs 在一颗峰值高几个数量级的芯片上读出来只有 {{num:flops.a260k.eager}}；这个数只对用同一种方法量出来的配置与设备之间的比较有用：它是比较指标，绝不是硬件利用率。

### 自测

1. 一步在 32,768 个词元上花 {{num:compile.c11m.compiled_ms}} 毫秒。它的 tok/s 是多少？与报告的 {{num:compile.c11m.compiled_tok_s}} 对一下。
2. 为什么 A-260K 的一步只比 C-11M 快三倍左右，而它的参数少了 {{num:launch.ratio_params}} 倍？
3. 按公式，B-1.4M 要多少步 compile 才回本？（预热 {{num:compile.b1m.warm_s}} 秒，每步省 {{num:compile.b1m.eager_ms}} − {{num:compile.b1m.compiled_ms}} 毫秒。）
4. “稳态”那一栏量的究竟是什么，为什么它和“总时长”那一栏不是同一回事？
5. 2080 Ti 的 500 步合成跑出 {{num:tput2080.tok_s}} tok/s，真实 10 万步运行是 {{num:dev.2080ti.tok_s}} tok/s。那百分之三去哪了？

## 本章用到的证据

| 量 | 取值 | 来源 |
|---|---|---|
| GB10 的 compile 加速（A / B / C / D） | {{num:compile.a260k.speedup}}× / {{num:compile.b1m.speedup}}× / {{num:compile.c11m.speedup}}× / {{num:compile.d26m.speedup}}× | `reports/2026-05-24-compile.md` |
| eager ms/iter（A / B / C / D） | {{num:compile.a260k.eager_ms}} / {{num:compile.b1m.eager_ms}} / {{num:compile.c11m.eager_ms}} / {{num:compile.d26m.eager_ms}} | 同一报告 |
| compiled ms/iter（A / B / C / D） | {{num:compile.a260k.compiled_ms}} / {{num:compile.b1m.compiled_ms}} / {{num:compile.c11m.compiled_ms}} / {{num:compile.d26m.compiled_ms}} | 同一报告 |
| 词元每秒 eager / compiled（A-260K） | {{num:compile.a260k.eager_tok_s}} / {{num:compile.a260k.compiled_tok_s}} | 同一报告 |
| 200 步总时长，A-260K | {{num:compile.a260k.total_eager_s}} 秒 / {{num:compile.a260k.total_compiled_s}} 秒 | 同一报告 |
| 峰值显存 eager / compiled（C-11M） | {{num:compile.c11m.peak_eager_gb}} / {{num:compile.c11m.peak_compiled_gb}} GB | 同一报告 |
| 2080 Ti A-260K 合成 500 步 | {{num:tput2080.ms_iter}} 毫秒每步、{{num:tput2080.tok_s}} tok/s、{{num:tput2080.tflops}} TFLOPs | `reports/2025-07-15-throughput-2080ti.md` |
| 2080 Ti 真实 10 万步 | {{num:dev.2080ti.tok_s}} tok/s | `reports/2024-07-20-a260k-2080ti.md` |
| 每词元时间 | {{num:launch.a260k.us_per_token}} / {{num:launch.c11m.us_per_token}} 微秒 | 手算（`facts/handcalc.toml`） |
| 回本步数（A / C / D） | {{num:compile.a260k.crossover_steps}} / {{num:compile.c11m.crossover_steps}} / {{num:compile.d26m.crossover_steps}} | 手算；同一报告 |
| 开关 | `wrap_model_for_compile`、`--compile` | `tinyllm/train.py`；`tests/test_compile.py` |
| D-26M 完整长度的编译运行 | 1B：{{num:d26m_1b.tok_s}} tok/s、{{num:d26m_1b.wall_s}} 秒；2B：{{num:d26m_2b.tok_s}} tok/s、{{num:d26m_2b.wall_s}} 秒 | `reports/2026-12-24-d26m-1b.md`；`reports/2026-12-24-d26m-2b.md` |
