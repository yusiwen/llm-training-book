<!--
status: draft
kind: demo
evidence: reports/2024-07-20-a260k-2080ti.md; reports/2025-11-08-a260k-gb10.md; tinyllm/train.py
-->

# 21 · 同一实验，三块 GPU

## 问题

同一份配置、同一份数据、同一个种子，跑在三块不同的 GPU 上。什么必须一样、什么允许不同——而哪些差别
只是噪声，不是发现？

## 先建立直觉

实验就是 A-260K 的十万步运行（第 0 章那次的基线），在三台机器上重复：同一份 `configs/a260k.yaml`
——三份报告的配置哈希都是 `e5f43981…`——同一份 Era A 的 `tok512` 清单与分词器、同一份冻结的验证
划分、同一个种子、每个迭代 {{num:dev.tokens_per_iter}} 个词元（128 乘 512），跑 100,000 步，合计
{{num:era_a.a260k.train_tokens}} 个词元。图 21-1 同时给出这次比较的两件结果：左边是验证指标，右边是
速度。

<figure>
{{#include ../../../figures/21-1-the-same-experiment-on-three-gpus.zh.svg}}
</figure>

图 21-1 · 三台机器上的同一个实验：验证 bpb 一致到小数点后第三位；吞吐则是机器自己的属性

三次运行的差别全部落在读者能预料的地方，别处没有：

- **RTX A2000 12GB**，bf16 自动混合精度，torch 2.3.0+cu121：验证损失
  {{num:era_a.a260k.val_loss}}，**bpb {{num:era_a.a260k.val_bpb.a2000}}**，每次迭代
  {{num:dev.a2000.ms_iter}} 毫秒，{{num:era_a.a260k.tok_per_s}} 词元/秒，墙钟
  {{num:dev.a2000.wall_s}} 秒。
- **RTX 2080 Ti 22GB**（Turing，sm_75），fp16 自动混合精度**外加一个 GradScaler** 与 fp32 主权重，
  torch 2.3.0+cu121：验证损失 {{num:dev.2080ti.val_loss}}，**bpb
  {{num:era_a.a260k.val_bpb.2080ti}}**，每次迭代 {{num:dev.2080ti.ms_iter}} 毫秒，
  {{num:dev.2080ti.tok_s}} 词元/秒，墙钟 {{num:dev.2080ti.wall_s}} 秒。
- **DGX Spark GB10**（sm_121，128GB 统一内存），bf16，torch 2.9.0+cu130，SDPA 钉在 mem-efficiency
  内核上：验证损失 {{num:dev.gb10.val_loss}}，**bpb {{num:dev.gb10.val_bpb}}**，每次迭代
  {{num:dev.gb10.ms_iter}} 毫秒，{{num:dev.gb10.tok_s}} 词元/秒，墙钟 {{num:dev.gb10.wall_s}} 秒
  （循环内 {{num:dev.gb10.wall_inloop_s}} 秒），峰值内存 {{num:dev.gb10.peak_gb}} GB。

先读左栏：三个点，读者一根手指就能盖住。A2000 与 2080 Ti 相差 {{num:dev.delta.bpb_2080}} bpb——相对
{{num:dev.rel_2080_pct}}%；GB10 比 A2000 高 {{num:dev.delta.bpb_gb10}} bpb，报告把它四舍五入说成“相对
{{num:dev.rel_gb10_pct}}%”。这些是这个指标的第三位小数，而第三位小数读者自己就看得见；报告很小心地把它
称为一次**可复现性检查，不是过闸**：A-260K 的 bpb 远远高于 {{num:era_a.gate.bpb_target}} 这个闸门目标，
原因是容量有限，和任何一张卡都无关。三次运行确实证明了的是：它们之间的那几处差异——bf16 对 fp16、有
scaler 对没 scaler、torch 2.3 对 2.9、CUDA 12.1 对 13.0、一种 SDPA 内核对另一种——把这个数挪动大约千
分之一，不是更多。

“与……相符”（consistent with）是 GB10 报告给它那点差距用的说法：归约顺序，以及 sm_121 上的 mem-efficient
SDPA 内核。这是一个分寸正确的断言——差距小到可以落在“换一种算术顺序”能解释的范围里，报告也没有假装
已经把它归因到两者中的具体哪一个。如果差距大十倍，有用的做法会是在同一台机器上用两种 SDPA 内核各跑
一遍，直接看出差多少。

先读左栏是为了模型，读右栏是为了机器。读右栏时先读单位：2080 Ti 的 {{num:dev.2080ti.tok_s}} 词元/秒
对 A2000 的 {{num:era_a.a260k.tok_per_s}}，是 {{num:dev.factor.2080_vs_a2000}} 倍；GB10 比 A2000 快
{{num:dev.factor.gb10_vs_a2000}} 倍，在这个循环里却仍比 2080 Ti 慢 {{num:dev.factor.gb10_vs_2080ti}} 倍。
最后这一句值得多想一会儿：一台当代的统一内存机器，在一个 260K 参数的模型上并不自动快过六年前的游戏卡，
因为这个模型是**内核受限**的——每次迭代是一长串很小的矩阵乘，代价由启动开销主导，而不是算术或带宽。
在这样的模型上，吞吐既测主机也测框架。这就是为什么标准（第 10 章那一行 `std`）说吞吐永不在机器之间搬
家：它是某个数与它的机器、dtype、配置这一整套配对的性质。

在两次十万步运行之前，还各有一次冒烟：2025-10-18 的 GB10 冒烟跑了一个极小配置二十步，打印的最终损失是
{{num:dev.gb10.smoke_loss}}，与 CPU 闸门冒烟的 {{num:era_a.gate.smoke_loss}} 吻合到八万分之一。这就是一
次稳妥移植的形状：先在一段答案已知到五位小数的玩具运行上证明内核路径，再去花那几小时的 GPU 时间。冒烟
报告自己也是这么说的——“真正的吞吐数字来自 A-260K 的基准”——并指向 2025-11-08 那份跨设备报告。

三次运行还共享一样东西值得点名：同一个**验证协议**。每份报告都在冻结划分上评估，{{num:era_a.val.windows}}
个窗口、{{num:era_a.val.targets}} 个被打分的目标——同样的数出现在相隔一年半写下的三份文件里。若某份报告
改了协议（窗口重叠、把 pad 也当目标），它的 bpb 会偏离不止第三位小数，那比较的就是两把不同的尺子。
`standards/metrics.md` 里“不要混用协议”说的就是这个：尺子一样，数才能比。

为什么值得把同一个实验在三块卡上各跑一遍？因为它一次检查了三条本来各不相同的路径：数据装载与顺序是
否在任何设备上都一致；自动混合精度的两条分支（bf16 与 fp16+scaler）是否给出同一个模型；以及换一代
torch/CUDA 与换一种 SDPA 内核之后，数值是否还在同一条线上。这三样平时是没人盯的默认值，只有拿一个
已经知道答案的实验去跑，它们的偏差才会暴露出来——这也是为什么先行的那次冒烟要在玩具配置上对出五位
小数，而不是直接上十万步。

说一说 2080 Ti 那条路为什么要 GradScaler。fp16 的指数范围比 bf16 小得多，梯度里那些很小的值相乘以后
会下溢成零；GradScaler 的办法是把损失乘一个大因子，让梯度先变大、浮得起来，再用同一因子把参数更新
除回去，并在发现溢出时跳过这一步；同时主权重保存在 fp32 中，更新不被半步精度截断。这一整套是 fp16 时
代的常规动作，在 bf16 上因为范围足够大而被省掉。三次运行里唯一 dtype 不同的那一次，恰好就是这套动作
最起劲的一次，而它的 bpb 与 bf16 的基线一致到小数点后第六位——这就是这条路径值得一读的地方。

GB10 那边的情况则是另一类差异：sm_121 是新的架构，2025 年 10 月才有可用的 torch 2.9 + CUDA 13 栈，而
flash 与 cuDNN 的 SDPA 内核在这块卡上还不能用。所以项目做了两件事：把 torch 升到 2.9，以及在 sm_121 上
把 SDPA 钉到 mem-efficient 内核（并让 `torch.compile` 保持关闭）。这两件事都在跨设备表里留下了印子：
torch 那一列是 2.9.0+cu130，而报告解释差距时把“mem-efficient 内核”点了出来。

## 公式

标准里的两行，套在三行数据上。每字节比特数：

$$ \text{bpb} = \frac{\text{val loss}}{\ln 2} \cdot \frac{T}{B} $$

其中 $T = {{num:era_a.val.tokens}}$ 词元、$B = {{num:era_a.val.bytes}}$ 字节——每次运行的
{{num:era_a.tok512.tokens_per_byte}} 词元/字节都相同，所以三个 bpb 就是三个验证损失乘以同一个常数。
吞吐：

$$ \text{词元/秒} = \frac{\text{步数} \times \text{批} \times \text{块}}{\text{墙钟秒数}} = \frac{100{,}000 \times {{num:dev.tokens_per_iter}}}{{num:dev.a2000.wall_s}} \approx {{num:era_a.a260k.tok_per_s}} $$

——A2000 那个数正是这样从墙钟时间还原出来的。算术里有一处要小心：报告的词元/秒用的是**循环内**计时器
（GB10 是 {{num:dev.gb10.wall_inloop_s}} 秒），而墙钟那一栏含启动时间；两者差几秒，所以读者拿墙钟去重算
{{num:dev.gb10.tok_s}} 会得到接近但不相等的数。表格把两个都给出时，先读脚注，再去“纠正”表格。

把这句话再说细一点：$T/B$ 是冻结划分上的常数，所以 bpb 与 val loss 之间只差一个固定倍率，比较 bpb 与
比较 loss 的顺序完全一致——用哪个都不会改变谁高谁低，改变的只是读者脑中的尺度。tokenizer 不同的模型之间
不能比 loss 与 ppl，因为它们的分词方式不同；但同一份 `val.txt` 的字节数不变，所以 bpb 可以跨分词器比。
这两个规则合起来，正是换设备、换 dtype、换分词器时“该比什么”的答案。

## 在 TinyLLM 里看哪里

一次运行在硬件上走的路径，由 `tinyllm/train.py` 里一个小函数决定：

```python
def autocast_for_capability(major: int, minor: int) -> tuple[str | None, bool]:
    """Autocast dtype name and GradScaler flag for a CUDA compute capability.

    sm_80+ (Ampere, Hopper, Blackwell / GB10) -> bf16, no scaler;
    sm_75 and older (Turing 2080 Ti) -> fp16 + GradScaler (no bf16 support).
    """
    if major >= 8:
        return "bfloat16", False
    return "float16", True
```

`tests/test_amp.py` 把这张表钉住：sm_75 与 sm_70 映射到 fp16 加 scaler，sm_86、sm_80、sm_121 映射到
bf16 不加 scaler，CPU 则完全不做自动混合精度。这就是图 21-1 中间那一行把设备差异写得明明白白的地方：
2080 Ti 没有 bf16，所以它跑 fp16、需要 scaler 那套损失缩放的把戏来防止梯度下溢——作为交换，它把 bf16
基线的 bpb 复现到小数点后第六位。

同一个文件里还有另一处 GB10 专属决定：

```python
def configure_device_fallbacks(device: torch.device) -> str:
    """sm_121 (GB10) fallbacks: force the mem-efficient SDPA kernel; torch.compile stays off."""
```

在 sm_121 上 flash 与 cuDNN 的 SDPA 内核不可用，于是其余 SDPA 后端全部关掉、钉住 mem-efficient 那个；
在其他设备上函数直接返回、默认值不动。想追究 GB10 那点差距的读者现在知道去哪儿看：这个函数是 GB10
算术路径被刻意写不同的唯一的地方。

三份报告是上面一切的证据，而且都遵循 `standards/metrics.md` 的清单：配置哈希、清单与分词器哈希、
dtype、设备、torch/CUDA 版本、墙钟、每次迭代毫秒、词元/秒、检查点哈希，以及冻结的验证协议
（{{num:era_a.val.windows}} 个窗口、{{num:era_a.val.targets}} 个目标、{{num:era_a.val.tokens}} 词元、
{{num:era_a.val.bytes}} 字节）。GB10 报告里那张跨设备表就是图 21-1 数字的来源；2024-07-20 那份报告里有
2080 Ti 对 A2000 的同款表。两份报告都没有把两台机器混进同一行计时里。

读报告页眉时还会注意到命令里的小差别：`CUDA_VISIBLE_DEVICES=0` 出现在 A2000 与 2080 Ti 的命令里，因为
它们所在的主机可能有多块卡；而在单 GPU 的 Spark 上不需要它，torch 的 `cuda:0` 就是 GB10。这类细节不
影响数值，但读报告的人要知道它们为什么不同：设备映射是机器的性质，不是实验的性质。

## 动手

在 TinyLLM 的检出目录里，用墙钟和词元数把 A2000 的吞吐重建出来：

```
python -c "tok=128*512*100000; print(tok, round(tok/10654), round(tok/9463.52))"
```

它打印总词元数 {{num:era_a.a260k.train_tokens}}，然后是 A2000 的约 {{num:era_a.a260k.tok_per_s}}，以及
GB10 用它循环内时间算出的 {{num:dev.gb10.tok_s}}——后者与报告完全对上，因为 GB10 报告把两个计时器都印了。
把 2080 Ti 的 {{num:dev.2080ti.wall_s}} 秒代进去，结果落在 {{num:dev.2080ti.tok_s}}。然后把两份报告的
dtype/设备/torch 行与验证行并排读一遍，核对那些必须一致的哈希（配置、清单、分词器）确实跨报告一致。
要是你的打印和某份报告对不上，先查你除的是哪个计时器。

## 三条常见误解

**误解一——“不同的 GPU 给出不同的模型”。** 在这个实验里，模型是同一批张量、同样的数据顺序、同一个
种子；只有算术顺序与软件栈在变。这个对照就是设计来把那一点单独隔出来的，所以那点小小的散布，测出来的
是“换一台设备会改变多少”。三个运行到 bpb 的第三位小数是同一个模型：{{num:dev.delta.bpb_2080}} 与
{{num:dev.delta.bpb_gb10}} bpb 的差别，而它与闸门目标之间的距离大过十分之一。真正会挪动这个指标的是数据、
配置与协议（第 12、14 章），不是那张卡。

**误解二——“fp16 和 bf16 都是十六位，一样”。** 两者都是十六位浮点，但指数位与尾数位的分法不同；bf16
用尾数换范围，所以它不需要损失缩放；而 Turing（sm_75）没有 bf16 单元，于是退回 fp16 加 GradScaler 与
fp32 主权重。这两条路径在 bpb 上落在千分之一之内，是这套测试展示出的结果，不是可以假设的性质——
第 12 章里那些 dtype 控件（在有的地方）正是为了让两条路径保持诚实。

**误解三——“最新的卡最快”。** 对这个模型，六岁的 2080 Ti 比 A2000 快 {{num:dev.factor.2080_vs_a2000}} 倍，
在墙钟上比 GB10 快 {{num:dev.factor.gb10_vs_2080ti}} 倍。260K 参数的模型是启动受限的——内核很小、串得很长——
所以吞吐既测主机开销也测硅片。永远不要把 tokens/s 从一个机器带到另一个：带指标（bpb）和形状，速度到
你所在的那台机器上再测一次；想给卡排名，先用你自己的配置跑，再信别人的排名。

读数时有个顺序值得养成：先找那些必须一致的哈希与协议（配置、清单、分词器、窗口数），再找那些随设备
而异的行（dtype、内核、毫秒、词元/秒），两边各自看清了，最后才读 bpb 那几列的小数点后第三位。顺序反过来
读，人很容易被第三位小数吸走注意力，而忘了先问“这三次跑的到底是不是同一件事”。

### 自测

1. 用公式算出 A2000 与 2080 Ti 之间的相对 bpb 差距，并说出它动的是哪一位小数。
2. GB10 的 bpb 比 A2000 高 {{num:dev.delta.bpb_gb10}}。报告点名了哪两个原因？它为什么只说“与……相符”？
3. 为什么 2080 Ti 那条路要 GradScaler 而 A2000 不用？请指着那个函数和能力编号说。
4. 用 GB10 的墙钟和循环内时间分别重算它的词元/秒。两个数为什么不相等？报告印的是哪一个？
5. 同事说“GB10 更慢，所以模型在那里一定更差”。图的两个面板里，哪一个反驳了这句话的后半句？

## 本章用到的证据

| 数字 | 取值 | 来源 |
|---|---|---|
| 验证 bpb：A2000 / 2080 Ti / GB10 | {{num:era_a.a260k.val_bpb.a2000}} / {{num:era_a.a260k.val_bpb.2080ti}} / {{num:dev.gb10.val_bpb}} | `reports/2024-05-25-a260k-baseline.md`；`reports/2024-07-20-a260k-2080ti.md`；`reports/2025-11-08-a260k-gb10.md` |
| 验证损失：A2000 / 2080 Ti / GB10 | {{num:era_a.a260k.val_loss}} / {{num:dev.2080ti.val_loss}} / {{num:dev.gb10.val_loss}} | 同上三份报告 |
| 验证困惑度：A2000 / 2080 Ti / GB10 | {{num:era_a.a260k.val_ppl}} / {{num:dev.2080ti.val_ppl}} / {{num:dev.gb10.val_ppl}} | 同上三份报告 |
| 相对 A2000 的 bpb 差 | {{num:dev.delta.bpb_2080}}（2080 Ti）/ {{num:dev.delta.bpb_gb10}}（GB10） | 2080 Ti 与 GB10 报告 |
| 相对差 | {{num:dev.rel_2080_pct}}% / {{num:dev.rel_gb10_pct}}% | 报告 |
| 每次迭代毫秒 | {{num:dev.a2000.ms_iter}} / {{num:dev.2080ti.ms_iter}} / {{num:dev.gb10.ms_iter}} | 报告 |
| 每秒词元数 | {{num:era_a.a260k.tok_per_s}} / {{num:dev.2080ti.tok_s}} / {{num:dev.gb10.tok_s}} | 报告 |
| 墙钟秒数 | {{num:dev.a2000.wall_s}} / {{num:dev.2080ti.wall_s}} / {{num:dev.gb10.wall_s}}（GB10 循环内 {{num:dev.gb10.wall_inloop_s}}） | 报告 |
| 速度倍数 | {{num:dev.factor.2080_vs_a2000}}×（2080 Ti 对 A2000）、{{num:dev.factor.gb10_vs_a2000}}× / {{num:dev.factor.gb10_vs_2080ti}}×（GB10） | 报告 |
| 每次迭代词元数、总词元数 | {{num:dev.tokens_per_iter}} / {{num:era_a.a260k.train_tokens}} | 报告 |
| 峰值内存、检查点 | {{num:dev.gb10.peak_gb}} GB / {{num:dev.gb10.ckpt_mb}} MB | `reports/2025-11-08-a260k-gb10.md` |
| GB10 冒烟损失 对 CPU 冒烟 | {{num:dev.gb10.smoke_loss}} 对 {{num:era_a.gate.smoke_loss}} | `reports/2025-10-18-gb10-smoke.md`；`reports/2024-06-22-gate.md` |
| bpb 闸门目标 | {{num:era_a.gate.bpb_target}} | 第 0 章 |
| 自动精度策略与 GB10 回退 | `autocast_for_capability`、`configure_device_fallbacks` | `tinyllm/train.py`；`tests/test_amp.py` |
