<!--
status: draft
kind: measured
evidence: reports/2026-06-20-d26m.md; reports/2026-12-24-d26m-1b.md; reports/2026-12-24-d26m-2b.md; reports/2026-05-06-compare.md; configs/d26m.yaml; configs/d26m-2b.yaml; experiments/E8_d26m_ladder.py
-->

# 20 · 越大就越好吗？

## 问题

同一份数据、同一个验证切分，把模型做大。验证数就一定变好吗？

## 先建立直觉

让一个模型好起来的有两件事：它有多少参数，以及它在多少词元上训过。宣传里这两件事常被绑在一起，比如“26M 的模型”，但在固定的步数预算下，它们互相换，这个换法可以量：**每参数的词元数**（tokens per parameter）。

这个领域对它有一条经验法则，来自计算最优的缩放研究（Chinchilla，Hoffmann 等 2022）：给定计算预算，把它花在让模型每个参数看到约 {{num:lit.chinchilla.tpp}} 个训练词元上。图 20-1 画出这条线，并把本书三份有验证结果的配置放上去。横轴是每参数的训练词元数，对数刻度；纵轴是在同一份 gpt4-clean 字节上的验证 bpb。

<figure>
{{#include ../../../figures/20-1-bigger-does-not-always-win.zh.svg}}
</figure>

图 20-1 · 更大并不总是更好：三份有验证跑的配置的验证 bpb 对每参数训练词元数，虚线是每参数二十词元的经验法则

读左边两个点：C-11M 在每参数 {{num:tpp.c11m}} 词元上得 {{num:era_b.c11m.val_bpb}}，D-26M 在 {{num:tpp.d26m}} 上得 {{num:d26m.val_bpb}}。D-26M 的参数是它的 {{num:compute.params.d26m_over_c11m}} 倍（{{num:d26m.params}} 对 {{num:era_b.c11m.params}}），词元只有一半（{{num:d26m.tokens}} 对 999,424,000），所以每参数词元数少四倍半（{{num:compute.tpp.c11m_over_d26m}}×）。它在同一份验证字节上的 bpb 比更小的模型高 {{num:bpb.delta_d_c}}（差 {{num:bpb.delta_d_c_pct}}%）。更大的那个输了。

**延长的那次已经跑了。** 半预算留下的是问题，不是判决，所以 D-26M 又从头训了两次：一次是完整日程的 1B 词元（`configs/d26m.yaml` 的 30,500 步），一次是 2B 词元（`configs/d26m-2b.yaml`，同一份配置把步数翻倍）。1B 词元时 D-26M 得 {{num:d26m_1b.val_bpb}} bpb —— 比 C-11M 低 {{num:bpb.gap_c_d26m_1b}}；2B 时 {{num:d26m_2b.val_bpb}} bpb，低 {{num:bpb.gap_c_d26m_2b}}。词元一到位，更大的模型就赢了。

| D-26M 运行 | 词元 | 每参数词元 | PFLOPs（6ND） | 验证损失 | 验证 bpb |
|---|---|---|---|---|---|
| 0.5B（半日程） | {{num:d26m.tokens}} | {{num:tpp.d26m}} | {{num:compute.f.d26m_pflops}} | {{num:d26m.val_loss}} | {{num:d26m.val_bpb}} |
| 1B（完整日程） | {{num:d26m_1b.tokens}} | {{num:tpp.d26m_1b}} | {{num:compute.f.d26m_1b_pflops}} | {{num:d26m_1b.val_loss}} | {{num:d26m_1b.val_bpb}} |
| 2B | {{num:d26m_2b.tokens}} | {{num:tpp.d26m_2b}} | {{num:compute.f.d26m_2b_pflops}} | {{num:d26m_2b.val_loss}} | {{num:d26m_2b.val_bpb}} |
| C-11M 1B（参照） | 999,424,000 | {{num:tpp.c11m}} | {{num:compute.f.c11m_pflops}} | {{num:era_b.c11m.val_loss}} | {{num:era_b.c11m.val_bpb}} |

想一下一次训练能怎样收场，因为这两条正是这张平面的两根轴。一个对所见数据来说太小的模型会撞上容量的墙：它还在读新词元，损失就平了，再多词元只换来更慢的变平。一个对能负担的词元来说太大的模型是欠训练：步数用尽时它的损失还在陡降，它的验证数更多是在说预算，而不是在说结构。A-260K 是第一种失败，而且是有意的：2024 年那份基线就是想看 260K 这个形状在 TinyStories 上被容量限制到什么程度。D-26M 的 0.5B 点是第二种，也是设计如此：半预算的天花板检查。两次运行都不浪费，一起标出了这张平面：一个说“词元救不了一个 260K 模型”，另一个说“26M 模型在 0.5B 词元时还没赢过 1B 词元的 11M 模型”。延长跑分开了这两种诊断：260K 模型再多花词元也回不来，而 D-26M 在 1B 与 2B 词元上反超了 C-11M。

在这个仓库里“更大”是一小段梯子：A-260K、B-1M、C-11M、D-26M，每一份都是宽度乘深度的一行（第 19 章的账本）。B-1M 在每参数 {{num:tpp.b1m}} 词元、2048 片词表上，是“2048 词表可学、1.4M 模型在基准循环里很宽裕”的那一步；它的任务是吞吐（第 22 章），所以它没有验证数，图上也没有它的点。剩下三个有评估的点，足以看出 bpb 并不随参数数单调下降。

A-260K 远远在右边：每参数 {{num:tpp.a260k}} 词元：2024 年那份基线用 26 万个参数训了 65.5 亿词元，是二十词元那条线的上千倍，结果停在 {{num:era_b.a260k_clean.val_bpb}}。这是秤砣：D-26M 对它的尺寸是欠训练的，A-260K 对它的尺寸是极度过训练，两个说法都不是批评。A-260K 必须多花词元，因为限制它的是容量（第 7 章）；D-26M 是一次“可选的天花板检查”，故意只给半份预算，是为了把平面上这个角落标出来，而不是去赢榜。

第三份有验证结果的配置 B-1M 不在图上：它只为吞吐基准而建（第 22 章），从来没有验证跑。这是仓库历史的事实，不是画错了点，也是一个提醒：只有真的有人评估过的配置之间，才有“谁更大”的比较。

图 20-1 还藏着一条关于横轴的安静教训。A-260K 的点在每参数两万五千词元处，C-11M 在八十八处：用线性轴的话 260K 那次会飞出图外，所以图用对数刻度。把比值而不是两个原始数画出来，才让这个图案显形。这本身也是该留下的习惯：当一张图跨了四个数量级，就用对数空间画它并把轴标出来，否则故事会被刻度藏掉。

## 公式

两行算术就能撑起这段论证。每参数词元数是这次运行消耗的词元与模型大小的比：

$$ \text{每参数词元数} = \frac{\text{步数} \times \text{批} \times \text{块}}{N} $$

而花掉的计算是通常的 $6ND$ 估计，$D$ 是见过的词元：

$$ C \approx 6 \\, N \\, D \\;\text{FLOPs} $$

把三次运行代进去。A-260K：$N$ = 260,032、$D$ = 6,553,600,000 → 每参数 {{num:tpp.a260k}} 词元，训练计算 {{num:compute.f.a260k_pflops}} PFLOPs。C-11M：11,408,256 与 999,424,000 → 每参数 {{num:tpp.c11m}} 词元，{{num:compute.f.c11m_pflops}} PFLOPs。D-26M：25,960,960 与 499,712,000 → 每参数 {{num:tpp.d26m}} 词元，{{num:compute.f.d26m_pflops}} PFLOPs。读最后一对：D-26M 花的计算比 C-11M **更多**（{{num:compute.d26m_over_c11m}}×），结果仍然更差。所以损失不只取决于 FLOPs：同样预算下，把它花在哪里（把模型变宽、少看词元；还是把模型收窄、多看词元）有影响；在这个尺度上，经验法则只是起点，不是判决。完整日程下更大模型的账单也跟着涨——是 C-11M 的 {{num:compute.d26m_1b_over_c11m}}× 与 {{num:compute.d26m_2b_over_c11m}}×——而排位翻转了，这又是同一个道理的另一面：比较只在这次运行真正见到的词元数上成立。

两个保留让比较保持诚实。第一，这两个 bpb 可比，只因为两次运行用了同一份验证字节与同一个分词器（`tok2048`），理由在第 6 章。第二，0.5B 那次只跑了默认日程的一半：`configs/d26m.yaml` 写着 30,500 步，但运行传了 `--steps 15250`，而报告的配置哈希是**带这个覆盖**（以及带 `--compile`）算出来的哈希。一个在预算用尽时还在变好的更大的模型，不是缩放的相反证据，而是一次值得延长的运行。延长已经跑了：完整 30,500 步（1B 词元）与 61,000 步（2B 词元，`configs/d26m-2b.yaml`），都从头训练、种子 1234、开着 `--compile`，墙钟 {{num:d26m_1b.wall_h}} 小时与 {{num:d26m_2b.wall_h}} 小时，吞吐 {{num:d26m_1b.tok_s}} 与 {{num:d26m_2b.tok_s}} tok/s。

用这个计算估计之前留意一条：$6ND$ 数的是线性层的矩阵乘，忽略注意力分数的代价，后者随序列长度增长。在本书 512 词元的窗口上这只是很小的修正；在 32k 词的上下文上就不是了（第 16 章的平方项）。对这些运行，$D$ 的形态一样、序列一样，这个公式就是合适的钝器：它也是报告里有效 TFLOPs 那一栏用的约定，所以这里的数能和吞吐那一章对上。

顺带一句为什么“同样步数”在这里不公平：一步的词元数是 `batch × block`，四份配置里 A 是 128×512，其余是 64×512，于是 A 一步六万五千五百三十六个词元、其余三万两千七百六十八个。同样 15,250 步，A 会走 999,424,000 个词元，D-26M 只走 499,712,000：差的就是这一步长。看报告时先看 tokens/iter，再看 step 数，否则“步数相同”听起来像“见到的一样多”。

## 在 TinyLLM 里看哪里

配置 `configs/d26m.yaml` 只是一份形状声明：`d_model: 512`、`n_layer: 8`、`n_head: 8`、`n_kv_heads: 8`、 `vocab_size: 2048`、`lr: 3.0e-4`；默认的 `iters: 30500` 是完整日程。把这次运行变成半预算的是命令行，不是文件：

```
python -m tinyllm.train --config configs/d26m.yaml --out_dir runs/2026-06-20-d26m --steps 15250 --device cuda:0 --data-dir data --compile
```

`train.py` 把这件事对哈希的影响记了下来：报告的配置哈希是用**带覆盖**的配置算的，所以只靠哈希就能分出半跑与全跑。同一份配置不传覆盖就是 1B 那次（`runs/2026-12-23-d26m-1b`）；`configs/d26m-2b.yaml` 只是同一文件改成 `name: d26m-2b` 与 `iters: 61000`，是 2B 那次（`runs/2026-12-24-d26m-2b`）。两份报告用同一套验证规程与同样的分箱；`experiments/E8_d26m_ladder.py` 重算三次运行的每参数词元与 6ND 账单。这次运行还开着 `--compile`（第 22 章：D-26M 的稳态是 206.40 毫秒每步），报告同时记了稳态速率与整次运行的平均（{{num:d26m.tok_s}} tok/s、{{num:d26m.ms_iter}} 毫秒每步）；差值来自编译预热与 44 秒的验证。检查点是 {{num:d26m.ckpt_mb}} MB：25,960,960 个参数按 4 字节（fp32）、加上优化器状态与配置。峰值显存 {{num:d26m.peak_gb}} GB，主要是为记录：这是仓库训过的最大的配置，仍然宽裕地放得下。

验证数与别的报告一样出自 `tinyllm/evaluate.py`：同一个 `add_bpb`、同样三个位置分箱（D-26M 是 {{num:d26m.bin1}}、{{num:d26m.bin2}}、{{num:d26m.bin3}}）、同样的被计分目标数。正是这一点让一个数能在四份配置与两年的运行之间比较。

顺带读 D-26M 报告里的一对数，它像是欠训练的画像：它的位置分箱是 {{num:d26m.bin1}}、{{num:d26m.bin2}}、 {{num:d26m.bin3}}：最容易的前六十四个位置与困难的尾段之间差约 0.1 纳特，形状与 C-11M 的画像（{{num:cmp.c11m.bin1}} / {{num:cmp.c11m.bin2}} / {{num:cmp.c11m.bin3}}）相近。更大的模型不是某种特别地更差于尾段；它是在处处都差一点，这正是“词元少一半”在损失曲线上的样子。

关于检查点大小的一条实用注记：{{num:d26m.params}} 个参数换来 {{num:d26m.ckpt_mb}} MB，约每参数 11 字节，分给四字节权重、两个各四字节的优化器动量（8 字节），再加上几 MB 的配置与计数器。本书每个检查点都守着这条算术，这也是为什么 D-26M 的文件是 298 MB 而 C-11M 是 131 MB（第 19 章的账本乘十一）：检查点不只是权重，是权重加上优化器背着的东西。

关于“公平比较”可以再具体一点。两个配置之间在同一份数据上有三种比法：同词元（都看 1B 词元，比参数）；同计算（都花相同 FLOPs，比分配）；同墙钟（都在十小时内跑完，比硬件利用与分配）。这三种比法会给出不同的排序，而报告里每一次运行只回答了其中一种。D-26M 与 C-11M 的比较是“D 花更多计算、看更少词元、参数更多”，三者同时变了；所以那一句话“更大的模型输了”只在“同验证字节下的 bpb”这个意义上成立，别的话都是过度引申。

## 动手环节

用报告里的数，算出四份配置的每参数词元数：

```
python3 -c "print(f'{6553600000/260032:,.1f} {30500*32768/1394304:,.1f} {999424000/11408256:,.1f} {499712000/25960960:,.2f}')"
```

它印出四个比值：A-260K {{num:tpp.a260k}}、B-1M {{num:tpp.b1m}}、C-11M {{num:tpp.c11m}}、D-26M {{num:tpp.d26m}}，最后一个正好落在每参数二十词元那条线下方。然后算两位选手的计算账单：

```
python3 -c "for n,d in ((11408256,999424000),(25960960,499712000)): print(f'{6*n*d/1e15:.1f} PFLOPs  {d/n:.1f} tok/param')"
```

两行输出里，C-11M 与 D-26M 的计算量差得并不多，而每参数词元数差了四倍半——正是这个不对称说明“更大的模型”这句话本身不解释任何事，要看它拿多少词元；所有数值都列在下面的证据表里。C-11M 是 `68.4 PFLOPs 87.6 tok/param`，D-26M 是 `77.8 PFLOPs 19.2 tok/param`：在半个预算下，要让一张表讲清更大的模型为什么落后，这两行就够了。跑 `python3 experiments/E8_d26m_ladder.py` 会打印带上两次延长运行的梯子（每参数 {{num:tpp.d26m_1b}} 与 {{num:tpp.d26m_2b}} 词元；C-11M 计算的 {{num:compute.d26m_1b_over_c11m}}× 与 {{num:compute.d26m_2b_over_c11m}}×），并看到排位翻转。

给 D-26M 补完日程就是那次实验，现在它跑完了：1B 词元到验证损失 {{num:d26m_1b.val_loss}}（bpb {{num:d26m_1b.val_bpb}}），2B 到 {{num:d26m_2b.val_loss}}（bpb {{num:d26m_2b.val_bpb}}）。半预算那个点是欠训练，预言说对了。

## 常见误解

**误解一：“越大总是越好”。** 当更大的模型被饿着词元时不是。D-26M 的参数是 {{num:compute.params.d26m_over_c11m}} 倍，词元只有一半，结果比 C-11M 高 {{num:bpb.delta_d_c}} bpb。参数定容量，词元定这份容量被填了多少：一份 26M 的配置在 19 个词元每参数上还只是刚开了个头，而 11M 的配置在 88 上早已过了拐点；这时参数多出来的那部分容量是闲置的，它只让每步更贵，没让答案更好。有意义的比较是在同等计算或同等词元上做的，从来不是在同等口号上做的。同一个更大的模型在 1B 与 2B 词元上的确赢了 C-11M：参数的便宜要等词元把容量填满才兑现。

**误解二：“每参数二十词元的法则说 D-26M 本该赢”。** 这条法则是关于固定预算下的计算最优**分配**：拿预算在模型大小与词元之间分配，使比值约二十。0.5B 那次正好按这个比训练，然后被拿去和超出它四倍半的模型比，而且预算还更大。法则干完了它的活（它告诉你这个分配是合理的），它并不承诺损失排位，尤其是对手只是见了更多数据的时候。把比值抬到 38.50 与 76.99 之后，D-26M 就领先了——它自己越过了二十那条法则，因为在固定数据上更多词元胜过了更小的模型。

**误解三：“最后一次评估还在变好的模型是失败的”。** D-26M 的报告写得很明白：这次运行是一次可选的天花板检查，只给 {{num:d26m.tokens}} 词元。它的验证损失 {{num:d26m.val_loss}} 在预算用完时还在降；训练最终损失 {{num:d26m.final_loss}} 与验证很近，所以这是欠训练，不是过拟合。缩放的结论要两个模型都把曲线走完（或至少在曲线的同一点上比）。给 D-26M 补完日程是那个实验，现在它跑完了：1B 词元到 {{num:d26m_1b.val_loss}} 验证损失（bpb {{num:d26m_1b.val_bpb}}），2B 到 {{num:d26m_2b.val_loss}}（bpb {{num:d26m_2b.val_bpb}}）。半预算那个点是欠训练，预言说对了。

### 自测

1. D-26M 有 {{num:d26m.params}} 个参数、见过 {{num:d26m.tokens}} 个词元。算它的每参数词元数，并与 {{num:tpp.d26m}} 对一下。
2. C-11M 与 D-26M 都在 8,034,331 验证字节上评估。D-26M 的 bpb 是 {{num:d26m.val_bpb}}，C-11M 是 {{num:era_b.c11m.val_bpb}}：哪个低，低多少？
3. 用上面的公式算两次运行的计算量。哪次花的 FLOPs 更多？
4. 为什么图 20-1 上没有 B-1M？要把它加上得跑什么？
5. 朋友有十小时 GPU 和一份 26M 的配置（日程 0.5B 词元）。他们问该把模型翻倍还是把词元翻倍。图 20-1 与 D-26M 梯子表分别给了什么建议？又各没解决什么？
6. D-26M 在 2B 词元上花的计算是 C-11M 的 {{num:compute.d26m_2b_over_c11m}}×，得 {{num:d26m_2b.val_bpb}} bpb，对手是 {{num:era_b.c11m.val_bpb}}。这是每参数二十词元法则的反例吗？请用“分配”的读法解释。

## 本章用到的证据

| 量 | 取值 | 来源 |
|---|---|---|
| D-26M：参数、词元、步数 | {{num:d26m.params}} / {{num:d26m.tokens}} / {{num:d26m.steps}} | `reports/2026-06-20-d26m.md` |
| D-26M：验证损失、困惑度、bpb | {{num:d26m.val_loss}} / {{num:d26m.val_ppl}} / {{num:d26m.val_bpb}} | 同一报告 |
| D-26M：吞吐、毫秒每步、TFLOPs、峰值 | {{num:d26m.tok_s}} tok/s；{{num:d26m.ms_iter}} 毫秒；{{num:d26m.tflops}}；{{num:d26m.peak_gb}} GB | 同一报告 |
| D-26M：循环内墙钟、检查点 | {{num:d26m.wall_inloop_s}} 秒；{{num:d26m.ckpt_mb}} MB | 同一报告 |
| C-11M 验证 bpb（同验证字节） | {{num:era_b.c11m.val_bpb}} | `reports/2026-05-06-compare.md` |
| A-260K 验证 bpb（同验证字节） | {{num:era_b.a260k_clean.val_bpb}} | 同一报告 |
| 每参数词元数（A / B / C / D） | {{num:tpp.a260k}} / {{num:tpp.b1m}} / {{num:tpp.c11m}} / {{num:tpp.d26m}} | 手算（`facts/handcalc.toml`） |
| D-26M 减 C-11M | {{num:bpb.delta_d_c}} bpb（{{num:bpb.delta_d_c_pct}}%） | 手算 |
| 训练计算（A / C / D） | {{num:compute.f.a260k_pflops}} / {{num:compute.f.c11m_pflops}} / {{num:compute.f.d26m_pflops}} PFLOPs | 手算 |
| 经验法则 | 每参数 {{num:lit.chinchilla.tpp}} 词元 | Hoffmann 等 2022（Chinchilla） |
| D-26M 1B：词元、步数、验证损失、困惑度、bpb | {{num:d26m_1b.tokens}} / {{num:d26m_1b.steps}} / {{num:d26m_1b.val_loss}} / {{num:d26m_1b.val_ppl}} / {{num:d26m_1b.val_bpb}} | `reports/2026-12-24-d26m-1b.md` |
| D-26M 1B：墙钟、吞吐 | {{num:d26m_1b.wall_s}} 秒（{{num:d26m_1b.wall_h}} 小时）；{{num:d26m_1b.tok_s}} tok/s | 同一报告 |
| D-26M 2B：词元、步数、验证损失、困惑度、bpb | {{num:d26m_2b.tokens}} / {{num:d26m_2b.steps}} / {{num:d26m_2b.val_loss}} / {{num:d26m_2b.val_ppl}} / {{num:d26m_2b.val_bpb}} | `reports/2026-12-24-d26m-2b.md` |
| D-26M 2B：墙钟、吞吐 | {{num:d26m_2b.wall_s}} 秒（{{num:d26m_2b.wall_h}} 小时）；{{num:d26m_2b.tok_s}} tok/s | 同一报告 |
| D-26M 1B/2B 每参数词元与计算量 | {{num:tpp.d26m_1b}} / {{num:tpp.d26m_2b}}；{{num:compute.f.d26m_1b_pflops}} / {{num:compute.f.d26m_2b_pflops}} PFLOPs；C-11M 的 {{num:compute.d26m_1b_over_c11m}}× / {{num:compute.d26m_2b_over_c11m}}× | 手算（`experiments/E8_d26m_ladder.py`） |
| C-11M 减 D-26M 的 bpb 差（1B / 2B） | {{num:bpb.gap_c_d26m_1b}} / {{num:bpb.gap_c_d26m_2b}} | 手算 |
| 基座 held-out 对损失（阶段二，0.5B / 1B / 2B） | {{num:d26m_0p5b.base_heldout}} / {{num:d26m_1b.base_heldout}} / {{num:d26m_2b.base_heldout}} | `reports/2026-12-23-sft-d26m-100k-probe.md`；`reports/2026-12-24-d26m-1b.md`；`reports/2026-12-24-d26m-2b.md` |
