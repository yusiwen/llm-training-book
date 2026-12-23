<!--
status: draft
kind: demo
evidence: facts/handcalc.toml
-->

# 附录 B · 公式表与手算页

## 问题

这本书里用到的公式都有哪些、每一条是在哪一章推导的——一个初学者能不能拿着铅笔把里面的算术核对一遍？

全书用一个想法、四块砖头讲完训练：条件概率、真实词元的负对数、对位置求平均、梯度下降。第 1 章之后的每一章，都是在回答"这个平均跑在哪些词元上、跑在什么数据上"，用的还是这同一套语言。本附录是这套语言的索引和工作台。公式表把核心表达式收在一处，每一行都指向推导它、定义其中符号的那一章；手算页随后走四张小表，数字小到可以用计算器逐项检查：实验 E2 的一次梯度步、E6 的标签掩码、第 32 章的奖励模型偏好对、第 34 章的 DPO 偏好对。这里没有一个新的测量。公式是指向章节的路标，手算页是章节已经做过的算术的示范，所用数值都记在 `facts/handcalc.toml` 里。

## 先建立直觉

想象工坊的一面工具墙。工具按干活的先后顺序挂好，每个挂钩旁边有一张卡片，写着"这件工具是怎么做出来的，看哪一章"。这面墙不是第二间工坊：你没法只靠一面工具墙学会打一张桌子。它的用处是，当你记得某个公式的样子却忘了它的符号，或者想一眼看见全书的论证骨架时，知道该往哪儿看。章节是老师，卡片是索引。

公式表按四组来读。第一组是目标函数：softmax 把一串未归一化分数变成一行概率（第 3 章），概率链式法则沿着序列把每一行的条目乘起来（第 3 章），对真实词元取负对数把连乘变成连加，再对这些代价求平均就是交叉熵（第 4 章）。困惑度、每字节比特数、词元/字节比都不是新的量，它们是同一个损失换了一把尺子（第 4、6 章）。第二组是机器：损失对未归一化分数的梯度就是预测减标签，一次梯度下降让每个参数逆着梯度走一步（第 8 章），AdamW 用两个滑动平均和一个权重衰减给这一步重新定步长（第 9 章），参数个数的闭式让你在造模型之前就知道它有多大（第 7、19 章）。第三组是模型内部和一个被掩码的窗口：带缩放 softmax 的注意力（第 16 章）、旋转位置编码（第 17 章），以及分母只数回答词元的监督微调损失（第 28 章）。第四组是后训练：Bradley–Terry 把一对偏好变成一个 logistic 损失（第 32 章），KL 正则化的目标函数是奖励减去一根缰绳（第 33 章），DPO 用隐式对数比替换奖励模型（第 34 章），GRPO 用组内均值和标准差替换评论家（第 35 章）。最后两行是记账：$6ND$ 的计算量估算（第 20 章）和轮数的除法（第 24、27 章）。

手算页放在公式表旁边，就像配方放在配料表旁边。它们故意做得很小：四个词、五个目标、两对分数。数字小，每一步才看得见；有些答案还特意选成精确值：E6 的概率都是 2 的幂，所以两个损失都是 $\ln 2$ 的整数倍；奖励模型和 DPO 的那两对都复用同一个间隔 $0.80$，于是同一个 logistic 值在两章里各出现一次。四页都不训练任何东西，只是用铅笔确认：公式说的正是章节声称它说的那件事。

## 公式

公式表每行一条核心公式。"推导章"指出定义符号、做出论证的那一章；公式列只是提醒，不能代替那一章。用一行之前，先把第三列的符号读清楚。

| # | 公式 | 符号 | 推导章 |
|---|---|---|---|
| 1 | $p_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}$ | $z_i$ 是第 $i$ 项的未归一化分数；$V$ 是词表大小；$p_i$ 是它的概率 | 3 |
| 2 | $p(w_1 \cdots w_T) = \prod_{t=1}^{T} p(w_t \mid w_{<t})$ | 一段序列的概率等于各位置条件概率的连乘 | 3 |
| 3 | $\mathcal{L} = \frac{1}{N} \sum_{t=1}^{N} -\ln p(w_t \mid w_{<t})$ | $N$ 是参与计分的词元数；$w_t$ 是实际出现的下一个词元 | 4 |
| 4 | $\text{ppl} = e^{\mathcal{L}}$ | 困惑度是损失取指数；同一个数换到"平均分支数"的坐标上 | 4, 6 |
| 5 | $\text{bpb} = \frac{\mathcal{L}}{\ln 2} \cdot \frac{T}{B}$ | $T$ 个词元对应 $B$ 个原始字节；$T/B$ 是词元/字节比 | 6 |
| 6 | $\frac{\partial L}{\partial z_i} = p_i - y_i$, $\theta \leftarrow \theta - \eta \frac{\partial L}{\partial \theta}$ | $y$ 是独热标签；$\eta$ 是学习率；整条式子是普通梯度下降 | 8 |
| 7 | $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$, $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$ | $g_t$ 是批梯度；$m$、$v$ 分别是它的滑动平均和平方的滑动平均 | 9 |
| 8 | $\theta_t = \theta_{t-1} - \eta_t \left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda \theta_{t-1}\right)$ | $\hat m$、$\hat v$ 是偏差修正后的值；$\lambda$ 是权重衰减 | 9 |
| 9 | $N = L\left(2d^2 + 2 d d_{kv} + 3 d h + 2d\right) + d + V d$ | $L$ 层、宽度 $d$、键值宽度 $d_{kv}$、MLP 宽度 $h$、词表 $V$；嵌入与输出头共享 | 7, 19 |
| 10 | $\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$ | $d_k$ 是头宽；$M$ 在 $j \le i$ 处为 $0$、上方为 $-\infty$；缩放让分数留在合适范围 | 16 |
| 11 | $\begin{pmatrix} x' \\\\ y' \end{pmatrix} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\\\ \sin m\theta_i & \cos m\theta_i \end{pmatrix} \begin{pmatrix} x \\\\ y \end{pmatrix}$ | 位置 $m$ 的向量里第 $i$ 对通道；$\theta_i = 10000^{-2i/d}$；只作用于查询和键 | 17 |
| 12 | $\mathcal{L}\_{\text{SFT}} = \frac{\sum m\_t (-\ln p\_\theta(x\_t \mid x\_{<t}))}{\sum m\_t}$ | $m_t = 1$ 当且仅当 $t$ 在回答里，否则为 $0$；分母只数参与计分的词元 | 28 |
| 13 | $L = -\ln\sigma(\Delta) = \ln(1 + e^{-\Delta})$, $\Delta = r(x,y_+) - r(x,y_-)$ | $\sigma(z) = 1/(1+e^{-z})$；$y_+$ 是被选项、$y_-$ 是被拒项；$\frac{dL}{d\Delta} = \sigma(\Delta) - 1$ | 32 |
| 14 | $\max_\theta \mathbb{E}[r_\phi(x,y)] - \beta  \mathrm{KL}(\pi_\theta \Vert \pi_{\text{ref}})$ | $y$ 从 $\pi_\theta$ 采样；$r_\phi$ 是冻结的奖励模型；$\beta$ 是缰绳强度 | 33 |
| 15 | $\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) e^{r(x,y)/\beta}$, $L_{\text{DPO}} = -\ln\sigma(\beta[\Delta_w - \Delta_l])$ | $\Delta_w = \ln\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)}$，$\Delta_l$ 同理；$Z$ 在一对里抵消 | 34 |
| 16 | $A_i = \frac{r_i - \mathrm{mean}(r_1,\dots,r_G)}{\mathrm{std}(r_1,\dots,r_G)}$ | 同一个提问采出 $G$ 个回答；$r_i$ 是验证器给的分数；没有学出来的评论家 | 35 |
| 17 | $C \approx 6 N D$ FLOPs, $\text{epochs} = \frac{\text{steps} \times \text{batch} \times \text{block}}{N_{\text{scored}}}$ | $N$ 个参数、$D$ 个见过的词元；$N_{\text{scored}}$ 是掩码后参与计分的词元数 | 20, 24, 27 |

第 3–5 行是同一个数的三把尺子。拿 A-260K 在 gpt4-clean 上的验证结果来说：损失是 {{num:cmp.a260k.val_loss}} 纳特每词元，所以困惑度是 $e^{\mathcal{L}}$ = {{num:cmp.a260k.val_ppl}}；它的验证字节按 $T/B$ = {{num:splits.val.tpb}} 词元每字节换算。把损失除以 $\ln 2 = {{num:metrics.ln2}}$ 再乘 $T/B$，得到 {{num:era_b.a260k_clean.val_bpb}} 每字节比特数。如果只拿表里印出来的损失反算，得到 {{num:metrics.a260k.bpb_recomputed}}，和报告只差最后一位：报告用未舍入的平均损失算每字节比特数，只在显示时舍入。正是这个小小的差，说明公式表为什么要把三把尺子并排放，而不是报一个藏起换算。

第 6–8 行是一次训练步。未归一化分数的梯度 $p - y$ 每一项都夹在 $-1$ 和 $+1$ 之间，模型已经百分之百预测对的词元梯度为零；第 8 章的小例子把它算了一遍：标签 `a` 的概率是 $p = {{num:toy4.p_true}}$，所以它的梯度是 $-{{num:toy4.grad.a}}$。普通梯度下降按学习率 $\eta$ 乘这个梯度移动参数；AdamW 把固定的 $\eta$ 换成逐参数重标定的一步，本项目用 $\beta_1 = {{num:era_a.a260k.beta1}}$、$\beta_2 = {{num:era_a.a260k.beta2}}$，权重衰减 $\lambda = {{num:era_a.a260k.weight_decay}}$，并且在更新前把全局梯度范数裁剪到 {{num:era_a.a260k.grad_clip}}。`configs/a260k.yaml` 里的学习率是 {{num:era_a.a260k.lr}}，前 {{num:era_a.a260k.warmup_iters}} 步线性预热，之后余弦衰减到基础值的 {{num:era_a.a260k.min_lr_ratio}}。

第 9 行是一个造模型之前就能算的闭式。对 A-260K：$L = 5$、$d = 64$、$d_{kv} = {{num:a260k.params.kv_dim}}$（4 个键值头，每个头宽 {{num:a260k.params.head_dim}}）、$h = {{num:a260k.params.hidden_dim}}$、$V = {{num:era_a.tok512.vocab}}$，代进去得到总数 {{num:a260k.params.total}}；一个块占 {{num:a260k.params.per_layer}}，其中两个 RMSNorm 增益占 {{num:a260k.params.norm_layer}}。把嵌入和输出头解开共享，同样的宽度得到 {{num:a260k.params.untied}}。

第 10–11 行是模型内部的一对。注意力的缩放是 $1/\sqrt{d_k}$；A-260K 的头宽为 {{num:a260k.params.head_dim}}，因果掩码在 softmax 之前加上，被挡住的格子权重正好变成零，整行再重新归一化。旋转位置编码按"位置乘频率"的角度旋转成对的通道；第 17 章的四个频率是 {{num:rope.freq0}}、{{num:rope.freq1}}、{{num:rope.freq2}}、{{num:rope.freq3}}，同样的查询与键在距离为零时点积是 {{num:rope.dot_d0}}，距离为一、二时分别是 {{num:rope.dot_d1}} 和 {{num:rope.dot_d2}}。旋转不增加任何可学参数，第 9 行数出来的参数总量不变。

第 12–16 行是同一个形状的四种用法。交叉熵给一个词元定价；监督微调给同一个词元定价，但分子分母只数回答位置；Bradley–Terry 通过 $-\ln\sigma(\Delta)$ 给一对回答定价；DPO 用同一个 logistic 给一对回答的对数比间隔定价，再乘上 $\beta$；GRPO 用裁剪后的概率比给一个采样回答定价，权重是它在组内标准化后的优势。第 14 行的 KL 项是三个偏好目标共用的缰绳：第 33 章用 $\beta$ 把奖励和散度拴在一起，DPO 把最优策略写成参考策略乘 $e^{r/\beta}$ 再归一化，GRPO 沿用同一个裁剪范围和参考策略。第 27 章的轮数除法是记账行：监督微调的 $N_{\text{scored}}$ 是回答长度之和，不是全部位置数；掩码一换，同样的步预算就对应不同的轮数。

## 在 TinyLLM 里看哪里

这张表里的公式分三种检查方式，值得说清哪一行归哪一种。

| 公式行 | 代码在哪里 | 看什么 |
|---|---|---|
| 1、2、3、12 | `tinyllm/model.py` | `cross_entropy` 的 `ignore_index=-1`；`Llama.forward` 把未归一化分数和标签错位对齐 |
| 10 | `tinyllm/model.py` | `CausalSelfAttention.forward` 按头算出 `q`、`k`、`v`，并传进因果掩码 |
| 11 | `tinyllm/model.py` | `precompute_rope`、`apply_rope`；三角函数表由位置和频率一次算好 |
| 4、5 | `tinyllm/evaluate.py` | `add_bpb` 用指数得到困惑度，再用词元数、字节数和 $\ln 2$ 算每字节比特数 |
| 6、7、8 | `tinyllm/train.py`、`tinyllm/lr.py` | `build_optimizer`、步循环里的 `clip_grad_norm_`、调度函数 `lr_at` |
| 9 | `tinyllm/config.py`、`tests/test_model.py` | `count_parameters_formula`；测试拿它和真实实例化的张量逐项比 |
| 13–16 | —（第 32–35 章） | 来自文献的定义和下面的手算；包里还没有训练器 |
| 17 | 第 20、24、27 章 | 对报告和清单做的算术；没有哪一个函数独占它 |

三种证据在这页上碰头。目标函数那几行由代码和测试钉住：`tests/test_model.py` 断言每个随包发布的配置里，闭式算出的参数个数等于所有张量的总数；`test_masked_labels_ignore_index` 用一行手算的交叉熵钉住掩码后的平均。指标那几行由 `tinyllm/evaluate.py` 的 `add_bpb` 钉住，它就是第 5 行的逐字转写。偏好那几行不一样：包里没有奖励模型、没有 PPO、没有 DPO、也没有 GRPO 的代码，所以它们的检查是章节里的文献引用加上本附录的铅笔算术。说清一行受的是哪种检查，本身就是诚实读表的一部分：拿张量验过的公式，比拿两对随手写的分数验过的公式，证据更强，即便两个都算对了。

## 动手环节

下面四页手算。E2 和 E6 在书仓库里有脚本；奖励模型和 DPO 那两页是围绕 `facts/handcalc.toml` 的铅笔练习。下面每个带编号的数值都是一个数字标记，所以这一页不可能和记录的算术悄悄分家。在书仓库根目录运行两个脚本：

```
python3 experiments/E2_gradient_step.py
python3 experiments/E6_mask_loss.py
```

### E2 · 四词表上的一步

第 3 章的表有四个词和一行与前缀无关的概率 $p = ({{num:toy4.p_once}}, {{num:toy4.p_upon}}, {{num:toy4.p_true}}, {{num:toy4.p_time}})$，加起来是 {{num:toy4.row_sum}}。真正的下一个词元是 `a`，标签是独热向量 $y = ({{num:toy4.y_once}}, {{num:toy4.y_upon}}, {{num:toy4.y_one}}, {{num:toy4.y_time}})$。用预测减标签，就得到损失对四个未归一化分数的梯度：$p - y = (+{{num:toy4.grad.once}}, +{{num:toy4.grad.upon}}, -{{num:toy4.grad.a}}, +{{num:toy4.grad.time}})$。这一步之前的损失是 $-\ln {{num:toy4.p_true}}$ = {{num:toy4.loss_before}} 纳特，远低于均匀表的基准线 $\ln 4 = {{num:toy4.uniform_baseline}}$ 纳特。

取学习率 $0.5$ 走一步。每个未归一化分数逆着自己的梯度移动，于是 `a` 的分数上升，其余三个下降；过一遍 softmax，真实词元的概率变成 {{num:toy4.p_true_after}}，损失变成 {{num:toy4.loss_after}} 纳特。切线的核对是同一份算术的反面：损失沿这个方向在起点的斜率是 $-{{num:toy4.slope}}$，直线切线在步长 $0.5$ 处会预测 {{num:toy4.tangent_pred}}，比实际的 {{num:toy4.loss_after}} 略低，因为曲线离开切线后向上弯。脚本印出来的正是这些值：

```
table:  once 0.05  upon 0.50  a 0.30  time 0.15
gradient p - y:  +0.050  +0.500  -0.700  +0.150
after step (lr 0.5):  p(a) 0.300 -> 0.424
loss 1.204 -> 0.857
matches facts/handcalc.toml: p_true 0.30, p_true_after 0.424, loss 1.204 -> 0.857
```

### E6 · 掩码小表

监督微调那页用五个目标，概率都是 2 的幂：提示部分两个 $1/2$，回答部分依次是 $1/4$、$1/8$、$1/16$。每个目标的负对数是 {{num:e6.neglog.1}}、{{num:e6.neglog.2}}、{{num:e6.neglog.3}}、{{num:e6.neglog.4}} 和 {{num:e6.neglog.5}} 纳特。五个全加起来除以 {{num:e6.targets.all}}，全部词元的平均是 {{num:e6.all.nats}} 纳特，困惑度 {{num:e6.all.ppl}}。现在把提示的两个标签设成 $-1$：和里少掉两个 $\ln 2$，分母降到 {{num:e6.targets.resp}}；只看回答的平均升到 {{num:e6.resp.nats}} 纳特，困惑度是 {{num:e6.resp.ppl}}。两个平均的比是 {{num:e6.ratio}}。用 $\ln 2 = {{num:metrics.ln2}}$ 精确地写，全部词元的平均是 $(11/5)\ln 2$，只看回答的平均是 $3\ln 2$。

要记住的是分母。掩码不只是把提示的两项从分子里去掉，也把它们从计数里去掉，于是平均换到了一组不同的位置上。这里的回答词元恰好是更意外的那些，所以去掉更容易的提示以后，报出来的损失反而**升了**，而模型一点没变。脚本输出：

```
per-target -log p (nats): 0.693147  0.693147  1.386294  2.079442  2.772589
all tokens   : 5 targets  mean 1.524924 nats  ppl 4.594793
response only: 3 targets  mean 2.079442 nats  ppl 8.000000
labeled -1   : 2 prompt targets (excluded from both the sum and the count)
ratio response/all: 1.363636
exact: all = (11/5) ln 2, response = 3 ln 2 (ppl 8); matches facts/handcalc.toml e6.*
```

### Bradley–Terry 的一对（第 32 章）

奖励模型那页是两对任意单位的分数。第 1 对里，被选项得分 {{num:rm.pair1.chosen}}，被拒项得分 {{num:rm.pair1.rejected}}，间隔是 $\Delta = {{num:rm.pair1.margin}}$。把负间隔取指数：$e^{-0.80} = {{num:rm.pair1.exp}}$；加一得到分母 {{num:rm.pair1.denom}}；取自然对数就是损失 {{num:rm.pair1.loss}} 纳特。模型自己认为被选项胜出的概率是它的倒数，$\sigma(\Delta) = {{num:rm.pair1.sigma}}$；对间隔的梯度是 $\sigma(\Delta) - 1 = {{num:rm.pair1.grad}}$，也就是每个分数朝相反方向各推 {{num:rm.pair1.push}}。

第 2 对是模型排反了的一对：被选得分 {{num:rm.pair2.chosen}}，被拒得分 {{num:rm.pair2.rejected}}，间隔 {{num:rm.pair2.margin}}。现在 $e^{1.20} = {{num:rm.pair2.exp}}$，分母是 {{num:rm.pair2.denom}}，损失是 {{num:rm.pair2.loss}} 纳特，$\sigma(\Delta) = {{num:rm.pair2.sigma}}$，梯度是 {{num:rm.pair2.grad}}，推力 {{num:rm.pair2.push}}。两对取平均得到 {{num:rm.mean.loss}} 纳特。间隔为零时损失是硬币正面的值 $\ln 2 = {{num:rm.tie.loss}}$；间隔到 $2.0$ 时已经降到 {{num:rm.margin2.loss}}。还要注意，给两个分数同时加上同一个常数，间隔、损失和梯度都不变：被约束的只有差值。

### DPO 的一对（第 34 章）

先看恒等式。令 $\beta = {{num:dpo.beta}}$，三个参考概率是 $({{num:dpo.id.pref1}}, {{num:dpo.id.pref2}}, {{num:dpo.id.pref3}})$，三个奖励是 $({{num:dpo.id.r1}}, {{num:dpo.id.r2}}, {{num:dpo.id.r3}})$。把每个参考概率乘上 $e^{r/\beta}$，得到权重 {{num:dpo.id.w1}}、{{num:dpo.id.w2}}、{{num:dpo.id.w3}}；它们的和是 $Z = {{num:dpo.id.z}}$，所以 $\ln Z = {{num:dpo.id.lnz}}$、$\beta \ln Z = {{num:dpo.id.const}}$。除以 $Z$，最优策略是 $({{num:dpo.id.opt1}}, {{num:dpo.id.opt2}}, {{num:dpo.id.opt3}})$。倒过来算，$\beta \ln(\pi^*/\pi_{\text{ref}})$ 给出三个对数比 {{num:dpo.id.lr1}}、{{num:dpo.id.lr2}}、{{num:dpo.id.lr3}}；加上 $\beta \ln Z$，奖励又回到 {{num:dpo.id.r1}}、{{num:dpo.id.r2}}、{{num:dpo.id.r3}}。拿（第 1 个、第 3 个）这一对来说，对数比差是 {{num:dpo.id.lrdiff}}，隐式间隔是 {{num:dpo.id.margin}}，正好等于显式奖励差 {{num:dpo.id.rdiff}}。常数 $\beta \ln Z$ 在一对里抵消了。

再跟着同一对看策略移动。初始化时策略等于参考策略，两个对数比都是零，差为零，间隔为零，$\sigma = {{num:dpo.init.sigma}}$，损失是 {{num:dpo.init.loss}} 纳特，梯度是 {{num:dpo.init.grad}}，两个对数比各被推 {{num:dpo.init.push}}。训练了一点之后，被选的对数比是 {{num:dpo.mid.lrw}}、被拒的是 {{num:dpo.mid.lrl}}，差为 {{num:dpo.mid.delta}}，间隔 {{num:dpo.mid.margin}}，$\sigma = {{num:dpo.mid.sigma}}$，损失 {{num:dpo.mid.loss}}，推力 {{num:dpo.mid.push}}。换成恒等式实验里那个最优策略，对数比是 {{num:dpo.moved.lrw}} 和 {{num:dpo.moved.lrl}}：差 {{num:dpo.moved.delta}}，间隔 {{num:dpo.moved.margin}}，$\sigma = {{num:dpo.moved.sigma}}$，损失 {{num:dpo.moved.loss}}，推力 {{num:dpo.moved.push}}；这和第 32 章那一对正着的损失相同，因为两条路都拿同一个 logistic 函数给间隔 $0.80$ 定价。

系数 $\beta$ 决定一段对数比差能换多少间隔。把差固定为 {{num:dpo.moved.delta}} 来扫：$\beta = {{num:dpo.beta.low}}$ 时间隔是 {{num:dpo.sweep.b01.margin}}，$\sigma = {{num:dpo.sweep.b01.sigma}}$，损失 {{num:dpo.sweep.b01.loss}}；$\beta = {{num:dpo.beta.mid}}$ 时间隔 {{num:dpo.sweep.b025.margin}}，$\sigma = {{num:dpo.sweep.b025.sigma}}$，损失 {{num:dpo.sweep.b025.loss}}；$\beta = {{num:dpo.beta.high}}$ 时间隔 {{num:dpo.sweep.b10.margin}}，$\sigma = {{num:dpo.sweep.b10.sigma}}$，损失 {{num:dpo.sweep.b10.loss}}。做这类页面时带上三个习惯：检查单位，检查分母数的是什么，检查梯度往哪个方向推。

## 三条常见误解

**"公式表是第二遍推导。"** 它是索引。一行把公式剥到只剩符号，再写出解释这些符号的那一章；那一章的论证、例子和提醒塞不进一个格子。如果哪一行和它推导章真的冲突了，对的是章节，表是那个有错的。

**"手算只是玩具，说明不了真实训练。"** 手算检查的是算术，不是预测训练结果。E2 的三位小数轨迹（{{num:toy4.p_true}} 到 {{num:toy4.p_true_after}}，损失 {{num:toy4.loss_before}} 到 {{num:toy4.loss_after}}）被脚本一比一复现；E6 的两个平均都是 $\ln 2$ 的精确倍数；这些精确答案说明公式确实按写出来的样子实现了。真实训练另有一套核对：第 4 章把分箱损失重新合起来得到 {{num:e1.a260k.recombined}}，对照报告里的 {{num:cmp.a260k.val_loss}}；第 6 章反算每字节比特数，和报告只差最后一位。别拿随手造的一对分数去要预测，要它回答的是你的减法算对没有。

**"困惑度、每字节比特数、轮数和计算量是四个独立测量。"** 它们是对同一个损失或同一份词元计数的换算和除法。困惑度是 $e^{\mathcal{L}}$；每字节比特数是 $\mathcal{L}/\ln 2$ 乘以词元/字节比；轮数是见过的词元数除以掩码后计分的那份切分词元数；$6ND$ 是对一次前向加反向传播的 FLOPs 估算。这些数没有给模型增加损失和计数之外的信息。这就是为什么跨分词器比每字节比特数必须用同一份验证字节，为什么监督微调的损失不能和预训练损失直接比，为什么计算量估算不是实测墙钟时间。

### 自测

1. 哪一条公式把一串词元概率的连乘变成连加？它是在哪一章推导的？
2. 用损失和词元/字节比写出每字节比特数。为什么 A-260K 的损失 {{num:cmp.a260k.val_loss}} 不能拿 C-11M 的词元/字节比来换算？
3. 在 E6 里，把两个提示目标掩掉以后，平均损失为什么从 {{num:e6.all.nats}} 升到 {{num:e6.resp.nats}}？
4. 对排反的那一对奖励模型样本，算出间隔、损失和梯度；哪个分数被推高、哪个被推低？
5. DPO 初始化时损失是 {{num:dpo.init.loss}}、梯度是 {{num:dpo.init.grad}}；为什么 $\beta \ln Z$ 不出现在一对的损失里？

## 本篇用到的证据

| 数量 | 值 | 来源 |
|---|---|---|
| 公式表行数 / 手算页数 | 17 / 4 | 本附录 |
| E2 走一步前的损失 | {{num:toy4.loss_before}} | `facts/handcalc.toml`（`toy4.loss_before`）；第 3 章 |
| E2 走一步后的损失 | {{num:toy4.loss_after}} | `facts/handcalc.toml`（`toy4.loss_after`）；第 8 章；E2 |
| E6 全部词元平均 / 只看回答平均 | {{num:e6.all.nats}} / {{num:e6.resp.nats}} | `facts/handcalc.toml`（`e6.all.nats`、`e6.resp.nats`）；第 28 章；E6 |
| 奖励模型第 1 对损失 / 第 2 对损失 | {{num:rm.pair1.loss}} / {{num:rm.pair2.loss}} | `facts/handcalc.toml`；第 32 章 |
| DPO 间隔 / 该间隔下的损失 | {{num:dpo.moved.margin}} / {{num:dpo.moved.loss}} | `facts/handcalc.toml`；第 34 章 |
| A-260K 参数个数（闭式） | {{num:a260k.params.total}} | `facts/handcalc.toml`；第 7、19 章 |
