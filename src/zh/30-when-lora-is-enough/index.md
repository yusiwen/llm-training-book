<!--
status: draft
kind: measured
evidence: reports/2026-12-27-sft-c11m-100k-lora.md; experiments/E10_lora_ledger.py; TinyLLM-plan PLAN §16.1
-->

# 30 · LoRA 什么时候够用

## 问题

第 29 章那次微调动了模型里的每一个权重。非动不可吗？还能算作一次微调的最小改动是什么，而这个小改动又到什么时候就不够了？

这一章现在立在一次实测运行上。LoRA（低秩适配，Hu 等，2021）仍是文献里的方法，下面的算术仍是在 TinyLLM 的 C-11M 配置上手算的；但 TinyLLM v0.17.0 已经加了 `tinyllm/lora.py`，并在 C-11M 上跑了一次预注册的秩 8 注意力适配器（PLAN §16.1）。这次运行过了预注册的验收线，数字在 `reports/2026-12-27-sft-c11m-100k-lora.md`；E10 复算这本账。图 30-1 仍是按 `configs/c11m.yaml` 的手算。

## 先建立直觉

微调一个模型像是在给一本教科书改错。全参微调是把每一页都重印一遍：每个权重都收到梯度，优化器还得为每个权重额外保存两个数。LoRA 不动这本教科书，只在每一页和读者之间夹一张薄薄的便签：这一页原来写什么还写什么，只是给它的输出再加上一个小小的修正矩阵。写上去的只有便签，书本身没有动。

对一个把 $d_{\text{in}}$ 个输入映到 $d_{\text{out}}$ 个输出的权重矩阵 $W$，这个修正由两个细矩阵相乘得到：$B$ 的形状是 $d_{\text{out}} \times r$，$A$ 的形状是 $r \times d_{\text{in}}$，而秩 $r$ 比任何一个维度都小得多。这一层算的是 $h = W x + \frac{\alpha}{r} B A x$，其中 $\alpha / r$ 只是把适配器缩放一下（一个标量，不增加参数）。$W$ 被冻住：没有梯度，也没有优化器状态。和论文里一样， $A$ 从小的随机数开始，$B$ 从零开始，所以第 0 步时 $B A$ 是零，这次微调从基础模型本身出发。图 30-1 把两条路线的账画在同一个刻度上。

<figure>
{{#include ../../../figures/30-1-when-lora-is-enough.zh.svg}}
</figure>

图 30-1 · C-11M 上的全参微调与 LoRA，单位 MB：全参微调的可训练权重加 AdamW 状态是 {{num:lora.full.total_mb}} MB，只适配四个注意力投影矩阵的秩 8 适配器是 {{num:lora.c11m.total_mb}} MB——相差 {{num:lora.ratio}} 倍；这是按 `configs/c11m.yaml` 手算的账，不是实测运行

*适配器多大，由它的秩决定，不由它修正的那个矩阵决定。* C-11M 有六个块，每个块里有四个注意力投影：`wq`、`wk`、`wv`、`wo`（六个查询头、六个 KV 头，使这四个矩阵都是 384 × 384）。秩 8 时，一个矩阵上的适配器是 $8 \times (384 + 384) = {{num:lora.c11m.per_matrix}}$ 个参数，而那个矩阵本身有 147,456 个数；每个块四个矩阵是 {{num:lora.c11m.per_layer}}，六个块是 {{num:lora.c11m.params}} 个，约为基础模型 {{num:era_b.c11m.params}} 个参数的 {{num:lora.c11m.share}}%。同一个秩挂在更多矩阵上就按比例更贵：把三个 MLP 投影（`gate`、`up`、 `down`）也加上，适配器变成 {{num:lora.all.params}} 个参数（{{num:lora.all.share}}%）。

图 30-2 把两个细矩阵画在冻结的那个矩阵旁边：形状 $d \times r$ 的 $B$ 与形状 $r \times d$ 的 $A$，相乘之后就是加到 $W$ 上的修正。

<figure>
{{#include ../../../figures/30-2-lora-is-two-thin-matrices.zh.svg}}
</figure>

图 30-2 · LoRA 适配器是两个细矩阵——W 保持冻结；秩为 {{num:lora.c11m.rank}} 的 B 与 A 挂在每个注意力投影上（每个矩阵 {{num:lora.c11m.per_matrix}} 个参数，合计 {{num:lora.c11m.params}} 个）

*内存为什么降下来。* 每个可训练参数有三份账。权重在 fp32 里每个占四字节（bf16 减半，但优化器状态才是大头）。AdamW 为每个可训练参数保存两个矩，每个四字节：全参微调是 {{num:lora.full.opt_mb}} MB，这个 LoRA 适配器是 {{num:lora.c11m.opt_mb}} MB。梯度是可训练权重的又一份拷贝。于是全参微调是 {{num:lora.full.w_mb}} MB 权重加 {{num:lora.full.opt_mb}} MB 优化器状态，合计 {{num:lora.full.total_mb}} MB；C-11M 实测的检查点是 {{num:era_b.c11m.ckpt_mb}} MB（第 19、20 章），账本和文件对得上。适配器则是 {{num:lora.c11m.w_mb}} MB 权重加 {{num:lora.c11m.opt_mb}} MB 状态，合计 {{num:lora.c11m.total_mb}} MB，比全参的账低 {{num:lora.ratio}} 倍。这里的 MB 按 1,048,576 字节算，和报告里用的一致。

*更便宜的检查点。* 全参微调的检查点同时带权重和优化器状态，因为这次运行必须能续训（第 20 章），也就是那个 {{num:era_b.c11m.ckpt_mb}} MB 的文件。适配器的检查点就是适配器自己： {{num:lora.c11m.w_mb}} MB，比实测检查点小 {{num:lora.ckpt_ratio}} 倍。这也是为什么一份冻结的基础模型能配许多适配器：留下一个 {{num:era_b.c11m.ckpt_mb}} MB 的基座，每个任务再加一个小文件，而不是每个任务存一个大文件。节省只在**可训练**这一侧：基础权重仍然占着内存，前向仍然要过每一个权重，激活内存也不关心你有多少参数可训练。在 12 GB 的卡上，全参那 {{num:lora.full.opt_mb}} MB 优化器状态并不是拦住你的东西（第 21 章）；模型更大、任务更多时，它才是。

*把适配器合回去。* 推理时两个矩阵可以折成一个：$W' = W + \frac{\alpha}{r} B A$。这样模型的形状和参数数目都跟原来一样，没有额外的延迟，服务路径上也没有适配器代码。诚实的另一面是同一个事实： $W'$ 仍然是一个同样大小的权重矩阵，它编码的改变被限制在秩 $r$ 的**更新**里，不是一个新层，也不是新知识。基础模型里没有的事实，注意力权重上的低秩修正没法凭空取来，这正是第 25 章为预训练数据划出的那条限制。

*什么时候够。* 这一部分书接下来要做的微调，主要改的是**行为与格式**：角色标记、回合结束、回答分布（第 25–27 章）。基础模型已经会说这门语言；对子要教的是对话长什么样、在哪里停。那是一个小而定向的移动，低秩修正从形状上看是合适的。Hu 等（2021）报告他们的适配器在其基准上达到全参微调的质量，同时可训练的参数少得多；LIMA（Zhou 等，2023）是数据一侧的补充说法：一小批挑得好的对子就足以解锁格式。两条都不是对你这个模型的承诺：它们都是在留出集上评估的，对 TinyLLM 来说，那个留出集就是第 31 章的评估。

*什么时候不够。* 有四种情况会把适配器放到线的另一边。第一是知识层面的改变，例如事实、词汇，或者答案不在基础里的任务：基础权重是冻结的，适配器只是对它们已有计算的修正。第二是分布层面的广泛改变，需要每个矩阵朝低秩乘积表达不了的方向去动；秩是容量旋钮（秩 4：{{num:lora.r4.params}} 个参数、 {{num:lora.r4.share}}%；秩 8：{{num:lora.c11m.params}} 个、{{num:lora.c11m.share}}%；秩 16： {{num:lora.r16.params}} 个、{{num:lora.r16.share}}%；秩 32：{{num:lora.r32.params}} 个、 {{num:lora.r32.share}}%），而对这些方阵来说，$r$ 等于矩阵宽度时“省”就消失了，因为 $B A$ 和 $W$ 一样大。第三是需要同时改动处处权重的任务：加上 MLP 投影有帮助，但每多挂一处适配器，就多一个超参数、多一种在小对集上过拟合的方式。第四，也是最实际的一条：“够不够”是评估的性质，不是参数数目的性质。LoRA 适配器仍然可以改到足以忘记基础分布（第 29 章的 $\Delta_{\text{forget}}$），也仍然可以被喂错数据（第 27 章）。对“这里 LoRA 够不够”唯一诚实的回答是：两条都跑，都在留出指令上打分，再把两份账摆在一起。

还有一层设计选择要说清。“LoRA 的参数量”并不是一个数，而是三个决定的结果：秩 $r$、挂在哪些矩阵上，以及缩放 $\alpha / r$ 怎么取。论文把适配器加在注意力的投影上；工程实践里也常把 MLP 的三个矩阵一起加上，或者只加 $q$ 和 $v$ 两个。每多挂一类矩阵，可训练参数就按 $(d_{\text{in}} + d_{\text{out}})$ 的比例增加，检查点也跟着变大。缩放 $\alpha$ 不增加任何参数，却会改变同一秩下更新的有效大小：$\alpha$ 取 $r$ 时缩放为一，取别的值时等于把秩的效果重新加权。也正因为如此，比较两次 LoRA 实验时，至少要一起报告秩、目标矩阵和 $\alpha$，否则“LoRA 的结果”这句话没有可复现的含义。本章的算术账本固定了三个形状选择：秩 8、四个注意力投影、缩放一（α=8），这样参数数字都能从 `configs/c11m.yaml` 的形状重新算出来；P1 实测采用 α=16（缩放二），参数个数不变。

## 公式

方法就是一行。对一个冻结的权重矩阵 $W$：

$$ h = W x + \frac{\alpha}{r} B A x \qquad W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}} \qquad B \in \mathbb{R}^{d_{\text{out}} \times r} \qquad A \in \mathbb{R}^{r \times d_{\text{in}}} $$

参数数目和内存账都由形状推出来：

$$ N_{\text{LoRA}} = r \cdot (d_{\text{in}} + d_{\text{out}}) \qquad M_{\text{weights}} = 4 \cdot N_{\text{trainable}} \text{ bytes} \qquad M_{\text{AdamW}} = 8 \cdot N_{\text{trainable}} \text{ bytes} $$

把两个矩阵拆开看：$B$ 有 $d_{\text{out}} \cdot r$ 个数，$A$ 有 $r \cdot d_{\text{in}}$ 个数，两者相加就是上面的公式；因为 $r$ 远小于两个维度，这个和由 $r$ 主导，而不是由矩阵的面积 $d_{\text{in}} d_{\text{out}}$ 主导。

拿 C-11M 注意力的一个矩阵来算：$d_{\text{in}} = d_{\text{out}} = 384$，$r = 8$。那么 $N_{\text{LoRA}} = 8 \times (384 + 384) = {{num:lora.c11m.per_matrix}}$，而原来那个矩阵里有 147,456 个数。六个块各四个投影，给出 {{num:lora.c11m.params}} 个可训练参数，是 {{num:era_b.c11m.params}} 的 {{num:lora.c11m.share}}%。字节数跟着来：$147{,}456 \times 8 = 1{,}179{,}648$ 字节，也就是 {{num:lora.c11m.opt_mb}} MB，全参那边是 {{num:lora.full.opt_mb}} MB。比值还是同一个 {{num:lora.ratio}}，因为两边乘的是同样的每参数字节数。

## 在 TinyLLM 里看哪里

LoRA 现在住在 TinyLLM 里。`tinyllm/lora.py` 定义了 `LoRALinear`（冻结的基础线性层加上 `scale * B @ A`，`B` 零初始化）、`apply_lora()`（冻结模型、包住匹配的投影、报告可训练与总参数）、`load_adapter()`，以及 `save_adapter()`（只含适配器的检查点，同时记下基础模型哈希、分词器哈希与清单哈希）。`tinyllm/sft.py` 读一个可选的 `lora:` 块，在加载基础检查点之后应用适配器，只对可训练参数建 AdamW，保存 `adapter.pt` 而不是 `ckpt.pt`，并把秩、alpha、目标、模块数与可训练参数数量写进报告。实测配置是 `configs/sft-c11m-100k-lora.yaml`（秩 8、alpha 16、目标 `wq`/`wk`/`wv`/`wo`、lr 1.0e-3、2 个 epoch、seed 1234）。报告在 `reports/2026-12-27-sft-c11m-100k-lora.md`，本书的 `experiments/E10_lora_ledger.py` 复算下面的对照。

适配器包住的矩阵仍是 `tinyllm/model.py` 里 `CausalSelfAttention.__init__` 那四个投影：

```python
self.wq = nn.Linear(cfg.d_model, cfg.n_head * cfg.head_dim, bias=False)
self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
self.wo = nn.Linear(cfg.n_head * cfg.head_dim, cfg.d_model, bias=False)
```

同一个文件里的 `SwiGLU.__init__` 定义了三个 MLP 矩阵（`gate`、`up`、`down`）；`Llama.__init__` 加上词嵌入，又因为 C-11M 的 `tie_embedding` 为真，没有单独的输出头。`configs/c11m.yaml` 给出形状：`d_model` 384、六层、六个查询头与六个 KV 头、SwiGLU 隐藏大小 {{num:c11m.params.hidden_dim}}。`tinyllm/config.py` 的 `count_parameters_formula()` 对这些设置返回 {{num:era_b.c11m.params}}，也就是本章账本的起点。

`TinyLLM-plan` PLAN §6 的第一阶段→第二阶段契约仍是该读的历史：第二阶段新增了 `tinyllm/sft.py`、`scripts/build_sft_data.py` 与 `configs/sft-c11m.yaml`，加上测试、报告和 v0.2.0 版本号；它靠 `train.py --init-from <ckpt>` 做全参微调（只加载权重、全新优化器、从第 0 步开始；`init_from_checkpoint()` 核对配置和分词器的 sha）。第二阶段没有点名适配器；P1 是另一条追加式路径，复用同一份检查点加载与 SFT 循环，不改任何第二阶段报告。适配器检查点由 `save_adapter()` 写出：每个被包住的投影只存两个矩阵；实测文件大小与完整比较见下面的动手环节。


## 动手环节

把形状从仓库里读出来，再跑账本。不训练、不联网；在 `~/git/TinyLLM` 里跑：

```
python3 -c "from tinyllm.config import load_config, count_parameters_formula; c = load_config('configs/c11m.yaml'); print(count_parameters_formula(c), c.model.d_model, c.model.hidden_dim)"
grep -rli --exclude-dir=__pycache__ "lora\|adapter" tinyllm configs tests README.md CHANGELOG.md | wc -l
```

它打印 `11408256 384 1024`，然后是 `6`（包、配置、测试与顶层文档里现在提到 LoRA 或适配器的文件数）。接着跑本书的账本检查：

```
python3 experiments/E10_lora_ledger.py
```

它打印：

```
LoRA rank-8 attention ledger checks
trainable 147,456 / base 11,408,256 = 1.29%
base 1.246891 -> full FT 1.0523 (15.6% reduction)
LoRA 1.0561 (15.3% reduction); bar <= 1.1496 -> margin +0.0935 (met)
share of full-FT reduction recovered: 98.0%
checklist 12/12; val bpb 0.438254 <= 0.440544 (met)
adapter file 605,523 bytes = 0.58 MB; wall 1519.7 s vs full 1431.3 s
```

这就是实测对照。全参微调（第 29 章，C-11M，100k 对，2 个 epoch）把 held-out 对损失从 {{num:sft.base.heldout}} 推到 {{num:sft.d1.heldout}}（下降 {{num:lora.run.full_reduction}}%），val bpb 是 {{num:sft.d1.val_bpb}}。秩 8 注意力适配器在基础冻结、只有 {{num:lora.c11m.params}} 个可训练参数（C-11M 的 {{num:lora.c11m.share}}%）的情况下到达 {{num:lora.run.heldout}}——下降 {{num:lora.run.reduction}}%、回收了全参微调降幅的 {{num:lora.run.recovered}}%——checklist {{num:lora.run.checklist}}，val bpb {{num:lora.run.val_bpb}}（Δ_forget {{num:lora.run.delta_forget}}）。预注册的检查全部通过：held-out 损失验收线是 {{num:lora.run.bar}}，余量 {{num:lora.run.margin}}；val bpb 的线是 {{num:sft.d1.val_bpb}}。墙钟时间是 {{num:lora.run.wall_s}} 秒，对全参微调的 {{num:sft.d1.wall_s}} 秒，所以适配器跑得差不多快、并没有更快；缩小的是可训练状态与检查点（{{num:lora.run.adapter_bytes}} 字节，约 0.58 MB，对 43.5 MB 的基础检查点）。

现在动手算适配器：秩 8 下一个注意力矩阵是 $8 \times (384 + 384)$；乘四个投影；乘六个块；乘 AdamW 两个矩的八字节；再除以 $2^{20}$ 换成 MB。拿这个乘积和全部 {{num:era_b.c11m.params}} 个参数的同一笔账对比。然后在纸上回答两个问题：(1) 秩 4、8、16、32 时，适配器各占基础模型的多少，小到什么时候就不算“一个小文件”了？(2) 这道读题现在有了实测答案：在这个格式变化上，秩 8 注意力适配器按预注册的线是够的；但那个线只关于这个模型、这份数据和这个种子，不是普遍承诺。


## 常见误解

**误解一：“LoRA 让模型在内存里变小了”。** 它让**可训练状态**变小：这里 {{num:lora.c11m.total_mb}} MB 对 {{num:lora.full.total_mb}} MB。冻结的基础权重每次前向仍然要加载，一步的激活内存不变，KV 缓存（第 18 章）也不动。LoRA 是训练时冻住大部分模型、再挂一个小增量的办法，不是拿一个更小的模型去服务。

**误解二：“LoRA 是免费午餐：结果一样，活还少”。** 在基准上结果可能一样（Hu 等，2021），节省也是真的，但“结果一样”是关于任务的经验命题。秩 4 的适配器可能在秩 32 学得会的移动上欠拟合；秩 32 的适配器可能在几千个对上过拟合，它的 {{num:lora.r32.params}} 个参数是基础的 {{num:lora.r32.share}}%，不是舍入误差。秩和选哪些矩阵都是超参数，知道它们够不够的唯一办法是评估。

**误解三：“LoRA 改不了模型，所以不会遗忘”。** 合并后的权重 $W + \frac{\alpha}{r} B A$ 是另一个矩阵，函数已经变了；改变回答分布的微调仍可能移动预训练分布（第 29 章）。秩限制的是改变的**方向**，不是它的大小。在窄对集上反复训练的低秩适配器，是一次小而准的更新，但它仍然可能遗忘。

**误解四：“低秩适配器在真实的变化上一定追不上全参微调”。** 在这次实测里，四个注意力投影上的秩 8 适配器到达 {{num:lora.run.heldout}}，全参微调是 {{num:sft.d1.heldout}}，回收了 {{num:lora.run.recovered}}% 的降幅，checklist 为 {{num:lora.run.checklist}}。这是关于 C-11M 这次格式变化的证据，不说明秩 8 对知识变化、更大的模型或别的秩/矩阵选择也够。

### 自测

1. 写出对一个 $d_{\text{out}} \times d_{\text{in}}$ 矩阵的低秩更新，并用 $d_{\text{in}}$、 $d_{\text{out}}$ 和 $r$ 写出它的参数数目。
2. 对 C-11M，秩 8、适配四个注意力投影时，算出适配器的参数数目、它占基础模型的份额，以及它的 AdamW 状态占多少 MB。
3. 为什么 LoRA 不减少激活内存？它减少的到底是什么？
4. 举出两种低秩适配器很可能不够的情况，再说一项能告诉你它够不够的评估。
5. 秩 8 注意力适配器回收了全参微调降幅的多少？预注册的验收线由哪几项检查决定？
6. LoRA 包装层、配置与只存适配器的检查点现在住在 TinyLLM 的哪里？第一阶段→第二阶段契约对原来的全参微调仍是怎么说的？

## 本章用到的证据

| 量 | 取值 | 来源 |
|---|---|---|
| C-11M 参数 | {{num:era_b.c11m.params}} | `reports/2026-04-25-c11m.md`；`configs/c11m.yaml`；第 19 章 |
| C-11M 实测检查点 | {{num:era_b.c11m.ckpt_mb}} MB | `reports/2026-04-25-c11m.md`；第 19 章 |
| 可训练权重：全参微调 | {{num:lora.full.w_mb}} MB | 本章手算 |
| AdamW 状态：全参微调 | {{num:lora.full.opt_mb}} MB | 本章手算 |
| 账本：全参微调 | {{num:lora.full.total_mb}} MB | 本章手算 |
| 适配器参数（秩 8，注意力） | {{num:lora.c11m.params}}（{{num:lora.c11m.share}}%） | 本章手算 |
| 适配器权重 / AdamW 状态 / 合计 | {{num:lora.c11m.w_mb}} / {{num:lora.c11m.opt_mb}} / {{num:lora.c11m.total_mb}} MB | 本章手算 |
| 全参与适配器之比 | {{num:lora.ratio}} | 本章手算 |
| 秩变体（4 / 16 / 32，注意力） | {{num:lora.r4.params}} / {{num:lora.r16.params}} / {{num:lora.r32.params}} | 本章手算 |
| 秩 8、全部七个投影 | {{num:lora.all.params}}（{{num:lora.all.share}}%） | 本章手算 |
| TinyLLM 里的 LoRA 代码 | 已有：`tinyllm/lora.py`、`configs/sft-c11m-100k-lora.yaml`、`tests/test_lora.py`；实测报告 | `reports/2026-12-27-sft-c11m-100k-lora.md` |
| 第二阶段新增（已建；全参微调，无适配器） | `tinyllm/sft.py`、`scripts/build_sft_data.py`、`configs/sft-c11m.yaml`、v0.2.0 | `TinyLLM-plan` PLAN §6；`reports/2026-12-23-sft-c11m.md` |
| 基础 C-11M held-out 对损失 | {{num:sft.base.heldout}} | `reports/2026-12-24-sft-bins.md` |
| 全参微调 held-out 对损失 / 降幅 | {{num:sft.d1.heldout}} / {{num:lora.run.full_reduction}}% | `reports/2026-12-23-sft-c11m-100k.md` |
| 全参微调 val bpb / 墙钟 | {{num:sft.d1.val_bpb}} / {{num:sft.d1.wall_s}} s | `reports/2026-12-23-sft-c11m-100k.md` |
| LoRA held-out 对损失 / 降幅 / 回收份额 | {{num:lora.run.heldout}} / {{num:lora.run.reduction}}% / {{num:lora.run.recovered}}% | `reports/2026-12-27-sft-c11m-100k-lora.md`；`experiments/E10_lora_ledger.py` |
| LoRA 预注册验收线 / 余量 | {{num:lora.run.bar}} / {{num:lora.run.margin}} | `TinyLLM-plan` PLAN §16.1 |
| LoRA checklist / val bpb / Δ_forget | {{num:lora.run.checklist}} / {{num:lora.run.val_bpb}} / {{num:lora.run.delta_forget}} | `reports/2026-12-27-sft-c11m-100k-lora.md` |
| LoRA 适配器文件 / 墙钟 | {{num:lora.run.adapter_bytes}} 字节 / {{num:lora.run.wall_s}} s | `reports/2026-12-27-sft-c11m-100k-lora.md` |
| 初始点 | `--init-from`、`init_from_checkpoint()`；适配器读写见 `tinyllm/lora.py` | `tinyllm/train.py`、`tinyllm/lora.py` |
| E10 实验 | `experiments/E10_lora_ledger.py` | `facts/experiments/E10.md` |
| 文献 | LoRA（Hu 等 2021）；LIMA（Zhou 等 2023）；灾难性遗忘（Kirkpatrick 等 2017） | 正文引用 |
