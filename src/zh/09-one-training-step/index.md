<!--
status: draft
kind: measured
evidence: reports/2024-05-25-a260k-baseline.md; configs/a260k.yaml; tinyllm/train.py
-->

# 9 · 一次训练步

## 问题

第 100 步跑完了，第 101 步还没开始。这中间到底发生了什么？答案是六个方框和一行日志。

## 先建立直觉

第 8 章在四个 logit 上做了一次梯度下降。一次训练步做的是同一件事，只是同时作用在模型的每个
参数上，并且装在跑 {{num:era_a.a260k.iters}} 次的循环里。图 9-1 的六个方框就是这一步；下面的
两个方框是它留下的产出。

<figure>
{{#include ../../../figures/09-1-one-training-step.zh.svg}}
</figure>

图 9-1 · 一次训练步：取批、前向、损失、反向、裁剪、更新——以及它留下的日志行和报告

把真实运行的数字读进这些方框里。**批**是 {{num:era_a.a260k.batch_size}} 个长
{{num:era_a.a260k.block_size}} 的词元窗口：一步吃掉 {{num:a260k.tokens_per_step}} 个词元，
{{num:era_a.a260k.iters}} 步吃掉 {{num:era_a.a260k.train_tokens}} 个，正是基线报告里印的那个数。
**前向**在 GPU 上开着 bf16 自动混合精度跑这个批，损失本身在 fp32 里算。**损失**是所有这些窗口
的每个被预测位置上的平均意外——一个标量，公式与第 3 章相同，只是对成千上万个位置取了平均。
**反向**把第 8 章那些逐位置的梯度取平均，填进 {{num:era_a.a260k.params}} 个参数各自的
`.grad`。**裁剪**在梯度范数超过 {{num:era_a.a260k.grad_clip}} 时把整个梯度向量等比缩回。
**更新**用这一步的学习率施加 AdamW 更新——满值是 {{num:era_a.a260k.lr}}，经过
{{num:era_a.a260k.warmup_iters}} 步线性预热达到，之后再朝着这个值的
{{num:era_a.a260k.min_lr_ratio}} 衰减。

这六个方框里没有新的数学；整章讲的都是记账。可它仍然要紧，因为关于一次训练运行的争论多半就是
记账的争论：哪个批、哪个损失、哪个梯度、谁的平均、什么时候被缩放过、跑在哪块设备上。基线报告
的页眉就是把记账摊在明面上：每次迭代 {{num:era_a.a260k.ms_per_iter}} 毫秒、每秒
{{num:era_a.a260k.tok_per_s}} 个词元、墙钟 {{num:era_a.a260k.wall}}——也就是每次迭代那么多毫秒
乘以 {{num:era_a.a260k.iters}} 步，再加上保存与评估的开销。如果你自己跑出来的数和它对不上，六个
方框会告诉你该去哪里找。

有两个方框更多是关于硬件而不是数学，各值得一句。前向在一个批上算出的 logits 形状是
（批、块长、词表）——{{num:era_a.a260k.batch_size}} 乘 {{num:era_a.a260k.block_size}} 行、
每行 {{num:era_a.tok512.vocab}} 个分数，同一时刻有数千万个浮点数活着；损失把它们压成一个数。
所谓*自动混合精度*，是说前向里的矩阵乘法用 bf16，而损失及其反向的算术留在 fp32：bf16 用尾数
精度换速度与显存，而损失正是那些微小差异被加起来的地方，所以它守住更宽的格式。报告页眉记录
dtype，原因就在这里。

方框的顺序和内容一样要紧，而且绝大多数 bug 出在顺序上。梯度是累加的：`zero_grad` 必须在
`backward` 之前，否则这一步会把昨天的梯度加上今天的。裁剪必须在 `backward` 之后（之前没有东西可
裁）、在更新之前（先更新再裁剪，方向就错了）。日志在更新之后写，于是和步骤 $s$ 印在一起的那行
损失，是产生步骤 $s$ 的那个损失，而不是步骤 $s$ 将产生的下一个。

至于这套循环为什么叫“训练”，文献里多半把它压成一条损失曲线；曲线就是 `log.jsonl` 的摘要，
每个记录点一个数。后面章节的图里出现损失曲线时，读者可以假定每个点都出自图 9-1 这张结构——某个
记录步上的批损失——而同图上的验证曲线出自评估间隔。一篇论文如果不说曲线是其中哪一种，它就还没
告诉你这张图是什么意思。

两个计数上的区分能让后面全书都好读。**步**（也叫迭代）是跨整个批的一次优化器更新——上面那
{{num:a260k.tokens_per_step}} 个词元。**轮**（epoch）是遍历训练集一遍，完全是另一个单位，项目的
配置里根本没有它：项目数步数和词元数，报告里印词元；本书凡说“步”，指的都是优化器更新，除非明说是“记录下来的那一行”。以及**第 101 步记录的那行损失**，是那一步
窗口的批损失，不是验证损失：验证损失只在评估间隔上量，在训练永远看不见的那份划分上量（第 13、
14 章讲怎么把这份划分守诚实）。

## 公式

最后一个方框是唯一自带更新规则的。项目用的 AdamW 维护两条与参数同长的滑动数组——动量估计 $m$ 与
梯度平方估计 $v$——并对每个参数做

$$ m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 $$

$$ \theta_t = \theta_{t-1} - \eta_t\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\\,\theta_{t-1}\right) $$

其中 $g_t$ 是第 8 章的批梯度（$p - y$ 在批上的平均），$\hat m$、$\hat v$ 是 $m$、$v$ 的偏差校正
版本（各自除以 $1-\beta^t$），$\eta_t$ 是这一步的学习率，$\lambda$ 是权重衰减。代进项目的数：
$\beta_1 = {{num:era_a.a260k.beta1}}$、$\beta_2 = {{num:era_a.a260k.beta2}}$、
$\lambda = {{num:era_a.a260k.weight_decay}}$。动量平均最近若干个梯度，二阶矩平均它们的平方，
再除以 $\sqrt{\hat v}$ 就把更新变成“逐参数缩放”——梯度一直很大的参数挪得少，几乎不动的参数
分到更大的一份。

学习率不是常数，而且这份日程长在循环里而不是套在循环外面：`lr_at(step, ...)` 在前
{{num:era_a.a260k.warmup_iters}} 步返回线性上升的速率，之后按余弦衰减降到底值的
{{num:era_a.a260k.min_lr_ratio}}。预热是对“早期梯度很吵、AdamW 的二阶矩估计还没有意义”这一现实
的实用回答；余弦尾巴是标准的收尾，让步子小到能落定。偏差校正也值得说一句：$m$、$v$ 从零开始，
第 0 步的 $m$ 只有真实梯度的大约 $1-\beta_1$ 那么重，除以 $1-\beta^t$ 正好把这个初始归零的
偏置补回来，于是头几步的步长不会小得离谱——这就是为什么前几步看着就有效，而不是越走越哑。第 10 章会把日程与学习率拆开，并且扫一遍。

## 在 TinyLLM 里看哪里

`tinyllm/train.py` 的 `train_steps` 就是那个循环，它的开头几行是日程与梯度清零：

```python
for step in range(steps):
    lr = lr_at(step, t.lr, t.warmup_iters, t.iters, t.min_lr_ratio)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
```

然后，在同一次迭代里，前向在 `torch.autocast` 下跑——在合适的设备上是 bf16——返回的损失被缩放
后反向传播；CUDA 路径上由 `GradScaler` 处理 fp16 的情形，普通路径直接调 `scaled.backward()`。
反向之后是裁剪与优化器更新：`torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)`
返回它量到的范数（就是日志里的 `grad_norm` 字段），`optimizer.step()` 施加 AdamW 更新。
`build_optimizer` 是把配置里的 beta、权重衰减和初始学习率交给 `torch.optim.AdamW` 的地方。

**2026-04-04 的更新——梯度累积与显式的评估节奏。** `train_steps` 现在每个优化器步消耗
`train.grad_accum` 个微批。默认是 1，所以本书里之前每一次运行都不受影响；大于 1 时，内层循环跑
`for micro in range(t.grad_accum)`，每个微批的损失在反向传播前先乘 `loss / t.grad_accum`，最后才让优化
器迈一步——于是累积出来的梯度就是大小为 `batch_size × grad_accum` 的有效批上的平均。每步词元数也从一个
乘积变成三个因子相乘：

$$ \text{每步词元数} = \text{批} \times \text{块} \times \text{grad\\_accum} $$

循环的文档字符串把同一件事写全，还补上了评估规则：“每个优化器步消耗 `train.grad_accum` 个微批，反向之前
每个微批损失除以 `grad_accum`；`tokens` 计的是每一个微批的词元。`eval_fn(step)` 会在
`train.eval_interval` 上以及最后一步被调用。”随这次改动新增的 `tests/test_grad_accum.py` 就是规格：批 2、
块 8、`grad_accum` 为 3 的五步运行报出的 `tokens` 等于 `5 * 2 * 8 * 3`，评估回调记录在 `[1, 3, 4]` 三个
步上——每 `eval_interval` 为 2 步一次、加上最后一步——而日志末行带着完整的词元总数。读这份改动前后两种
报告的人，应当从配置里那三个因子算 `tokens/iter`，而不是默认它就是 `batch × block`。

`tinyllm/lr.py` 小到可以整份读完，日程就是这几行：

```python
    if warmup_iters > 0 and step < warmup_iters:
        return base_lr * (step + 1) / warmup_iters
    decay_steps = max(1, total_iters - warmup_iters)
    progress = min(1.0, max(0.0, (step - warmup_iters) / decay_steps))
    min_lr = base_lr * min_lr_ratio
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
```

那里有两个细节值得一提，因为它们在报告里出现时并不带解释：预热返回
`base_lr * (step + 1) / warmup_iters`，所以第 0 步用的就已经不是零；衰减到底停在 `min_lr`
而不是零，所以最后几步还在动。`configs/a260k.yaml` 里的种子（{{num:era_a.a260k.seed}}）被
`seed_everything` 用在合成批和打乱顺序上，这正是门禁的冒烟测试敢要求两次运行吻合到百万分之一的
原因。

读 `train_steps` 的时候可以拿一张纸，把日志字段按出现顺序抄一遍：`step`、`tokens`、`lr`、
`loss`、`grad_norm`，评估步再加 `val_loss` 与 `val_bpb`，记录步再加 `tok_per_s`、`tflops`、
`peak_mem_gb`、`elapsed_s`。这张纸就是一份“读完这章能回答什么”的清单：每个字段都对应图 9-1 里的
一个方框或一次评估。凡是字段里有的，后面章节的图就能画；字段里没有的（比如某个参数此刻的大小），
要么是另存检查点，要么就得自己回去跑。

## 动手

门禁的冒烟测试就是一次完整的内嵌小训练——CPU 上二十步——也是看一步训练留下产出最省事的办法。
跑 `scripts/verify.sh` 里那两条命令：

```
python -m tinyllm.train --config runs/_smoke/smoke.yaml --synthetic --device cpu --out_dir runs/_smoke/run1 > runs/_smoke/run1.txt
python -m tinyllm.train --config runs/_smoke/smoke.yaml --synthetic --device cpu --out_dir runs/_smoke/run2 > runs/_smoke/run2.txt
```

（`smoke.yaml` 是 `verify.sh` 自己写出来的；直接跑 `bash scripts/verify.sh` 会做这两次并打印
比较。）每次运行都以 `FINAL_LOSS` {{num:era_a.gate.smoke_loss}} 结束，门禁断言两次吻合到 `1e-6`；
整个门禁——风格、{{num:era_a.gate.tests}} 个测试和两次冒烟——在纯 CPU 机器上花了
{{num:era_a.gate.wall_seconds}} 秒。之后打开 `runs/_smoke/run1/report.md` 和
`runs/_smoke/run1/log.jsonl`：它们就是图 9-1 的产出缩版——一行评估、几行日志、一个最终损失。
把 JSON 行从上往下读，逐字段对到六个方框上：更新之后的批损失、这一步用的学习率（开头两行能看
到预热）、裁剪之前量到的梯度范数、到目前为止累计的词元数。

再验一次账：日志里那个 `tflops` 字段并不是测出来的硬件峰值，而是 6 × 参数个数 × 累计词元数
除以耗时算出来的。把基线报告的数代进去——6 × {{num:era_a.a260k.params}} 个参数、
{{num:era_a.a260k.train_tokens}} 个词元、{{num:era_a.a260k.wall}}——大约是每秒
{{num:a260k.tflops_est}} TFLOP 的“已用算力”。这个数可以用来对硬件做常识判断：它远低于一块
较新显卡的峰值算力，说明 260K 这个规模上瓶颈在别处（第 22 章会量它），而不是在浮点运算。

然后改一处：复制那份冒烟配置，把 `iters` 调大，看 `FINAL_LOSS` 怎么动，同时两次运行仍然吻合。
这就是全书数字所依赖的契约：一步是确定性的，日志是一串步，报告是一份日志的摘要。

## 三条常见误解

**误解一——“学习率是按词元（或按样本）施加的”。** 每次优化器更新发生在步上，而损失已经在整个
批的 {{num:a260k.tokens_per_step}} 个词元上取过平均。用的是平均后的梯度，所以批大小并不改变
这一步目标的大小，只改变估计有多吵。把“词元”和“步”混为一谈，是读论文里学习率表最常见的误读。
它也解释了为什么改了批大小却保持学习率不变、并不等于保持学习率等价——平均是在更多词元上做的，
每个词元的票被稀释了；学习率表必须和它当初被调时所配的批一起读（第 10 章做这个对照）。

**误解二——“日志里印的损失是验证损失”。** `log.jsonl` 在每个记录步上的是那一步窗口的批损失
——模型正在拟合的训练数据。验证损失只出现在评估步（这里每 {{num:era_a.a260k.eval_interval}} 步
一次）和报告里。批损失在降而验证损失走平，就是过拟合的画像（第 11 章）；批损失在升而验证损失
在降，说明哪里出了问题。

**误解三——“AdamW 不过是起了个花名的梯度下降”。** 与第 8 章的朴素一步相比有三处不同，而且每处
都能在报告里看见：步长被滑动二阶矩逐参数缩放，于是梯度又吵又大的参数比梯度小而稳的参数挪得少；
动量把方向在步与步之间抹平；权重衰减直接加在参数上而不是加在梯度上，这正是 AdamW 里“解耦”的
含义。学习率再给这一切做一个整体缩放，它不是原始步长。三者叠起来的结果是：这条更新规则既比朴素下降
稳，又比朴素下降贵——每个参数要额外存两个浮点数（$m$ 与 $v$），显存里这笔账是参数量的两倍，
第 22 章算吞吐时会再遇到它。

一句话收尾：把一次训练步写成图，最大的好处不是拿它去讲给别人，而是拿它去审自己——当你看到一条
损失曲线或一个“训练了十万步”的说法时，脑子里能自动展开成这六个方框和两条产出，你就已经能问出
对的问题了。比如“十万步用了多长时间”要问每迭代毫秒和墙钟；“损失降到多少”要问是批损失还是验证
损失、在哪个记录步；“学习率多少”要问是哪一个时刻的、当时那段日程走到了哪。

### 自测

1. 260K 那次运行的一步吃掉多少词元？这个数在基线报告里以什么形式出现？
2. 每个记录步都记了什么？哪些东西只出现在评估间隔上？
3. 为什么预热返回的是 `base_lr * (step + 1) / warmup_iters`，而不是 `base_lr * step / ...`？
4. 在 AdamW 里，除以 $\sqrt{\hat v_t}$ 会怎样对待一个梯度一直很大的参数？
5. 日志里 `grad_norm` 在裁剪之前量到的数比阈值大，说明这一步实际走出的步长被动了什么？
6. 如果篡改一步的顺序，把 `zero_grad` 移到 `backward` 之后，先在纸面上推演会发生什么？

## 本章用到的证据

| 数字 | 取值 | 来源 |
|---|---|---|
| 批、块长、每步词元数 | {{num:era_a.a260k.batch_size}} × {{num:era_a.a260k.block_size}} = {{num:a260k.tokens_per_step}} | `configs/a260k.yaml`；`facts/handcalc.toml` |
| 步数、训练词元数 | {{num:era_a.a260k.iters}} / {{num:era_a.a260k.train_tokens}} | `reports/2024-05-25-a260k-baseline.md` |
| 学习率、预热步数、最小学习率比例 | {{num:era_a.a260k.lr}} / {{num:era_a.a260k.warmup_iters}} / {{num:era_a.a260k.min_lr_ratio}} | `configs/a260k.yaml` |
| 两个 beta、权重衰减、裁剪阈值 | {{num:era_a.a260k.beta1}} / {{num:era_a.a260k.beta2}} / {{num:era_a.a260k.weight_decay}} / {{num:era_a.a260k.grad_clip}} | `configs/a260k.yaml` |
| 日志间隔、评估间隔、种子 | {{num:era_a.a260k.log_interval}} / {{num:era_a.a260k.eval_interval}} / {{num:era_a.a260k.seed}} | `configs/a260k.yaml` |
| 每迭代毫秒、每秒词元、墙钟 | {{num:era_a.a260k.ms_per_iter}} / {{num:era_a.a260k.tok_per_s}} / {{num:era_a.a260k.wall}} | `reports/2024-05-25-a260k-baseline.md` |
| 冒烟最终损失、门禁耗时、测试数 | {{num:era_a.gate.smoke_loss}} / {{num:era_a.gate.wall_seconds}} s / {{num:era_a.gate.tests}} | `reports/2024-06-22-gate.md` |
| 那次运行的验证损失 | {{num:era_a.a260k.val_loss}} | `reports/2024-05-25-a260k-baseline.md` |
| 梯度累积与评估节奏的测试 | `test_grad_accum_tokens_and_eval_cadence` | `tests/test_grad_accum.py` |
