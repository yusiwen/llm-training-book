<!--
status: draft
kind: demo
evidence: — (literature)
-->

# 33 · PPO 与 KL 缰绳

## 问题

第 32 章造出了一个会给回答打分的评委，第 29 章得到了一个会写回答的 SFT 模型。怎样训练这个语言模型去爬评委的分数，同时不让它的语言垮掉——又是什么拦住了它去钻评委的空子？

这是一章文献章——**未在这里跑过**。TinyLLM 里没有强化学习代码：没有 PPO 模块，没有评论家，没有参考策略，没有奖励模型，也没有偏好对；第一到第二阶段的合同只增加一个 SFT 模块，强化学习循环是更后面的想法。下面所有数字都是在玩具上的手算，并用 `python3` 复核过；第一张图是示意图，不是实测。文献来源是 Schulman 等（2017）的 PPO、Christiano 等（2017）与 Stiennon 等（2020）的偏好优化，以及 Ouyang 等（2022）在大规模上搭起的 SFT → 奖励模型 → PPO 流水线。

## 先建立直觉

想象一只小狗被一根长长的弹簧缰绳拴在主人身边。小狗是策略——你正在训练的那个语言模型。主人是参考模型——SFT 之后那个模型冻结起来的一份副本，站着不动。旁边一位训练师举着一张分数牌：第 32 章的奖励模型。小狗想让分数往上涨。没有缰绳的话，它会高高兴兴地学会任何能让牌上数字变大的行为，哪怕是对着一根奇怪的调子叫——只要训练师碰巧喜欢。可要是把缰绳拉得太紧，小狗又一步也走不了。弹簧的张力就是策略的词元分布与参考分布之间的 KL 散度：策略把概率放到参考几乎不放的地方，张力就变大，并把策略往 SFT 的语言拉回去。

这幅画里有四个模型，而且四个必须同时待在内存里。**策略** $\pi_\theta$ 是正在训练的语言模型，负责生成回答。**参考模型** $\pi_{\text{ref}}$ 是 SFT 模型的冻结副本，是缰绳的锚点，永远不会收到梯度。**奖励模型** $r_\phi$ 是第 32 章那个标量评委，同样冻结，给整段回答打分。**评论家** $V_\psi$ 是第四份网络副本，头上带一个标量价值头；它负责预测从某个前缀出发的期望回报，让更新知道这个回答是比预期好还是差。只有策略和评论家被训练，另外两个站着不动。

循环是这样转的：给策略一条提示 $x$，让它一个词元一个词元地生成回答 $y$；奖励模型给完成的回答打分；参考模型对这些相同词元的概率给出缰绳项；评论家给出基线。它们合起来是优势与裁剪后的 PPO 目标，把策略稍微更新一点；然后循环从新策略重新采样回答。这种“新”就是它与 SFT 最大的区别：第 28 章的目标拟合的是一组固定的对子，而这里的回答由正在训练的模型自己产生，所以这个批次是 on-policy 的。图 33-1 画出这四个模型与这个循环，KL 项就是策略和参考之间的那根弹簧。

<figure>
{{#include ../../../figures/33-1-the-kl-leash.zh.svg}}
</figure>

图 33-1 · KL 缰绳——一次 PPO 更新周围的策略、参考模型、奖励模型与评论家，KL 项画成策略与冻结的 SFT 参考之间的弹簧；**示意图——未实测**

为什么需要这根缰绳？因为奖励模型是一个代理指标。第 32 章的评委是用某一个策略在某个分布上产生的比较拟合出来的；一旦优化把回答分布推到那份数据之外，分数就不再能可靠地代表人的偏好。策略会找到评委确信自己正确、其实大错特错的输入。这就是奖励破解——Amodei 等（2016）给它起了名字，Stiennon 等（2020）报告说优化推得足够远之后金标准奖励开始下降，Ouyang 等（2022）描述了语言模型上同样的过度优化。没有缰绳时，两件坏事会一起发生：分数往上爬，文本漂进重复、退化的模式（“语言崩溃”）。KL 惩罚让每一步离开 SFT 分布都付钱，于是只有那些得到的奖励比付出的距离更值的移动才值得走。它是安全阀，也是让模型继续说人话的那根线。

图 33-2 画出了这个交换的形状：奖励模型的分数随距离上升，而金标准分数触顶之后开始下降。

<figure>
{{#include ../../../figures/33-2-reward-up-kl-up.zh.svg}}
</figure>

图 33-2 · 奖励往上，KL 也往上——三个缰绳强度停在三个点上，以及奖励破解从哪里开始；**示意图——未实测**

## 公式

从偏好出发的 RLHF 目标只有一行：

$$ \max\_\theta \quad \mathbb{E}\_{x \sim D,\quad y \sim \pi\_\theta(\cdot \mid x)}\big[r\_\phi(x, y)\big] - \beta \mathrm{KL}\big(\pi\_\theta(\cdot \mid x) \Vert \pi\_{\text{ref}}(\cdot \mid x)\big) $$

逐项读。$x$ 是从提示集合 $D$ 里抽出的提示；$y$ 是从当前策略 $\pi_\theta$ 采样的完整回答，不是来自固定数据集；$r_\phi(x,y)$ 是冻结奖励模型给出的标量；$\pi_{\text{ref}}$ 是冻结的 SFT 策略；$\beta > 0$ 是缰绳的强度；KL 散度衡量策略的分布离开了参考多远：

$$ \mathrm{KL}(\pi\_\theta \Vert \pi\_{\text{ref}}) = \mathbb{E}\_{y \sim \pi\_\theta}\Big[\ln \frac{\pi\_\theta(y \mid x)}{\pi\_{\text{ref}}(y \mid x)}\Big] $$

对语言模型来说，一段回答的概率是各个词元概率的乘积，所以回答的对数比值可以拆成对词元求和。这就是为什么实现里可以把惩罚逐词元地减掉：设 $y_t$ 是位置 $t$ 的词元，

$$ R(x, y) = r_\phi(x, y) - \beta \sum_{t=1}^{|y|} \ln \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{ref}}(y_t \mid x, y_{<t})} $$

这个 $R(x,y)$ 才是策略真正在爬的分数。凡是在策略比参考更自信的词元上，它都要付一笔钱；这笔钱在策略分布下的期望就是 $\beta \mathrm{KL}$。所谓“逐词元 KL 惩罚”指的就是这个求和，而不是另外拴在优化器上的一个正则项。

动手算 KL 这一半。设三个词元上的策略是 $\pi = ({{num:ppo.kl.p1}}, {{num:ppo.kl.p2}}, {{num:ppo.kl.p3}})$，参考是 $({{num:ppo.kl.q1}}, {{num:ppo.kl.q2}}, {{num:ppo.kl.q3}})$。三项 $p_i \ln(p_i/q_i)$ 分别是 {{num:ppo.kl.term1}}、{{num:ppo.kl.term2}} 和 {{num:ppo.kl.term3}}，加起来是 $\mathrm{KL} = {{num:ppo.kl.total}}$。（前两个词元的对数比值分别是 {{num:ppo.logratio1}} 和 {{num:ppo.logratio2}}，在期望里它们按策略的概率加权。）当 $\beta = {{num:ppo.beta}}$ 时，惩罚是 {{num:ppo.kl.penalty}}：一个 {{num:ppo.reward}} 的奖励因此变成 {{num:ppo.net}}。这个散度不对称：反向的 $\mathrm{KL}(\pi_{\text{ref}} \Vert \pi)$ 是 {{num:ppo.kl.reverse}}，所以方向是有讲究的。现在把策略推得更远，取 $({{num:ppo.kl2.p1}}, {{num:ppo.kl2.p2}}, {{num:ppo.kl2.p3}})$：三项变成 {{num:ppo.kl2.term1}}、{{num:ppo.kl2.term2}} 与 {{num:ppo.kl2.term3}}，散度升到 {{num:ppo.kl2.total}}，同样的 $\beta$ 下惩罚是 {{num:ppo.kl2.penalty}}，净得分掉到 {{num:ppo.kl2.net}}。这个演示很小，但形状是对的：把大量概率压到一个词元上的策略，要交的税大得多，留下的奖励也就相应更少。

PPO 是让策略在爬这个目标时不至于一脚踩空的算法。它还需要一个量：新策略与生成这批数据的旧策略之间的概率比值：

$$ \rho_t(\theta) = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{old}}(y_t \mid x, y_{<t})}, \quad L^{\text{CLIP}}(\theta) = \mathbb{E}_t\big[\min\big(\rho_t A_t,\quad \operatorname{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon) A_t\big)\big] $$

这里 $\pi_{\text{old}}$ 是生成这批数据那一刻的策略冻结副本，所以更新刚开始时 $\rho_t = 1$。$\varepsilon$ 是裁剪范围，一个很小的数，在下面的玩具里取 {{num:ppo.eps}}；比值会被裁进 $[{{num:ppo.clip.low}}, {{num:ppo.clip.high}}]$。$A_t$ 是优势——这个词元这一步动作，比评论家根据这个前缀预期的结果好了多少。裁剪替代目标就是“PPO”这个名字下面的东西：它优化的还是同一个奖励目标，但拒绝为把概率比值推过信赖域的那部分改变记功。

优势需要一个基线，这就是评论家的活：$A_t = Q(s_t, y_t) - V_\psi(s_t)$，其中回报 $Q$ 来自奖励 $R$，减去评论家的预测 $V_\psi(s_t)$ 是为了降方差。实际实现里优势估计常用广义优势估计（GAE）——把评论家的单步预测与完整采样的回报按权重混合，由 $\lambda$ 控制；$\lambda$ 小则更信评论家、偏差大，$\lambda$ 大则更信采样、噪声大。对语言模型的回答来说，奖励出现在末尾一次，KL 惩罚落在每个词元上，回报就是累计起来的塑形奖励；评论家是 transformer 的另一份副本再加一个标量头（在 C-11M 上是 {{num:rm.head.params}} 个参数，与第 32 章的奖励头形状相同）。

现在手算裁剪。取一个比值 $\rho = {{num:ppo.toy.ratio}}$，$\varepsilon = {{num:ppo.eps}}$。裁剪范围是 $[{{num:ppo.clip.low}}, {{num:ppo.clip.high}}]$，所以裁剪后的比值是 {{num:ppo.toy.ratio.clipped}}。如果优势为正，$A = {{num:ppo.toy.adv_pos}}$，两项分别是 $\rho A = {{num:ppo.toy.pos.rA}}$ 与 $\operatorname{clip}(\rho)A = {{num:ppo.toy.pos.clipA}}$，取最小值得到 {{num:ppo.toy.pos.min}}：目标被裁剪，经过比值的梯度为零，再把这个概率往上推不会多拿任何东西。如果优势为负，$A = {{num:ppo.toy.adv_neg}}$，两项是 ${{num:ppo.toy.neg.rA}}$ 与 ${{num:ppo.toy.neg.clipA}}$，最小值是 {{num:ppo.toy.neg.min}}——没有被裁，经过比值的梯度是 ${{num:ppo.toy.grad_neg}}$，所以一个比预期更差的词元如果变得更可能，仍然要挨罚。看另一侧，$\rho = {{num:ppo.toy.low.ratio}}$ 时，正优势的那一项是 {{num:ppo.toy.low.pos.min}}（没裁：模型把一个好动作的概率拉低要受罚），负优势的那一项是 {{num:ppo.toy.low.neg.min}}（裁了：再往下压也不给额外奖励）。这个最小值只拿掉“朝已经有利的方向继续跑出信赖域”的激励——它是停止牌，不是给奖励封顶。图 33-3 把两条分支画在同一张坐标上。

<figure>
{{#include ../../../figures/33-3-what-the-clip-does.zh.svg}}
</figure>

图 33-3 · 裁剪做了什么——比值 r 被拦在 {{num:ppo.clip.low}} 与 {{num:ppo.clip.high}} 之间：高过 {{num:ppo.clip.high}} 之后目标不再奖励更大的比值（正优势），低于 {{num:ppo.clip.low}} 时负优势的比值也不再被惩罚

本书工具箱里唯一真正新的项，就落在这里。第 1 章到第 31 章训练的都是同一个损失：观测到的词元的 $-\ln p$（第 28 章只是遮住了哪些词元算数）；第 32 章虽然学了一个标量，训练的仍然是一对对已观测标签。这里的目标不再是观测到的词元，而是奖励 $r_\phi$ 减去缰绳 $\beta \mathrm{KL}$，策略自己的概率以比值 $\rho_t$ 的形式出现，对着旧策略和参考策略比。第 5 章说偏好学习会加上全书唯一真正新的项；这个奖励加 KL 的对子就是它。

每一块在数据和算力上要付什么。数据方面：奖励模型需要偏好对（第 32 章）；策略循环需要提示，而每条提示都会让策略现场生成新的回答。批次是 on-policy 的，所以更新之后必须重新生成（或者只在裁剪替代目标上多复用几个 epoch），数据是由模型产出来而不是存下来的。算力方面：四个模型同时驻留内存——策略和评论家训练，参考和奖励模型冻结。C-11M 有 {{num:era_b.c11m.params}} 个参数；fp32 下一份副本是 {{num:era_b.c11m.params}} × 4 字节 = {{num:ppo.copy.bytes}} 字节，约 {{num:ppo.copy.mib}} MiB，四份就是 {{num:ppo.four.bytes}} 字节，约 {{num:ppo.four.mib}} MiB，这还没算两份可训练副本的梯度、优化器状态和激活值。每次更新还要付出生成（每个回答每个词元一次前向）、奖励打分、参考模型对数概率和评论家前向的开销。相比之下，SFT 只需要一份模型，在一个固定批次上做一次前向加反向。

## 在 TinyLLM 里看哪里

包里没有 PPO，也没有强化学习循环。在 `tinyllm/`、`configs/`、`tests/` 里不区分大小写地搜 `ppo`、`reward`、`preference`、`critic`、`advantage`、`rlhf`、`dpo` 和 `kl_penalty`，一行都搜不到。`tinyllm/model.py` 里有两样强化学习循环会复用的机制，但两样都不是强化学习：`Llama.forward` 返回下一词元的 logits，`generate()` 能采样一段续写，所以回答是产得出来的；`cross_entropy(logits, labels, ignore_index=-1)` 仍然是包里唯一的损失，它拿词表大小的 logits 去对词元标签。它没有地方放标量奖励、优势、对旧策略的比值或参考模型的对数概率。也没有 `sft.py`：`tinyllm/` 里只有 `config.py`、`data.py`、`evaluate.py`、`lr.py`、`model.py`、`sample.py`、`tokenizer.py` 和 `train.py`。

计划对顺序的说法也一样。`TinyLLM-plan` PLAN §6 的第一到第二阶段合同，为第二阶段点名的文件正好三个：`tinyllm/sft.py`、`scripts/build_sft_data.py` 和 `configs/sft-c11m.yaml`，再加测试与报告。奖励模型（第 32 章）、策略优化器、评论家、参考副本和 KL 系数都不在其中任何一行。保留行 5,000–9,999 是留给第二阶段评估的（第 31 章），不是用来跑强化学习的。第三阶段要把这些全补上：一个记录旧策略与参考模型逐词元对数概率的 rollout 循环，一个标量奖励模型和它的成对数据，一个带 GAE 的价值头，一个 β 调度，以及一份把平均奖励、平均 KL 和回答长度记在一起的报告——还得有一份留出清单来判断这些到底有没有让回答变好。

所以诚实的状态和第 32 章一样：文献里有配方，这个仓库里没有代码。本章没有任何 TinyLLM 的测量，也没有奖励曲线可以展示。

## 动手

下面这段算术只用标准库 Python。在书的工作目录里跑即可，不导入 TinyLLM，也不需要模型。它计算裁剪玩具（信赖域两侧、两种优势符号）和两个 KL 玩具：

```
python3 -c "import math; e=0.2; lo,hi=1-e,1+e; c=lambda r:min(hi,max(lo,r)); f=lambda r,a:min(r*a,c(r)*a); print(round(lo,2),round(hi,2),round(c(1.3),2)); print(round(f(1.3,1.0),2),round(f(1.3,-1.0),2),round(f(0.7,1.0),2),round(f(0.7,-1.0),2)); print(round(math.log(0.5/0.4),6),round(math.log(0.3/0.4),6)); p=(0.5,0.3,0.2); q=(0.4,0.4,0.2); k=sum(a*math.log(a/b) for a,b in zip(p,q)); print(round(k,6),round(0.1*k,6),round(1-0.1*k,6)); p2=(0.7,0.2,0.1); k2=sum(a*math.log(a/b) for a,b in zip(p2,q)); print(round(k2,6),round(0.1*k2,6),round(1-0.1*k2,6)); print(round(sum(b*math.log(b/a) for a,b in zip(p,q)),6))"
```

它打印：

```
0.8 1.2 1.2
1.2 -1.3 0.7 -0.8
0.223144 -0.287682
0.025267 0.002527 0.997473
0.183787 0.018379 0.981621
0.025815
```

第一行是裁剪的上下界和裁过的比值；第二行是四个目标值（比值 {{num:ppo.toy.ratio}} 分别配正优势与负优势，比值 {{num:ppo.toy.low.ratio}} 分别配正优势与负优势）。第三行是两个词元的对数比值；第四行是 KL、它在 β = {{num:ppo.beta}} 下的惩罚以及较近策略的净奖励；第五行对较远的策略做同样的事；第六行是反向 KL。每个数在 `facts/handcalc.toml` 里都有一条手算记录。

接下来是仓库检查。在 `~/git/TinyLLM` 里：

```
ls tinyllm/*.py
grep -rnEi '\b(ppo|reward|preference|critic|advantage|rlhf|dpo|kl_penalty)\b' tinyllm/ configs/ tests/ | wc -l
```

它打印出八个模块名，然后是 `0`。第二行就是 TinyLLM 全部强化学习支持：包、配置、测试里没有任何一行匹配这些词。第一行说明没有 `sft.py`、没有 `ppo.py`、没有 `reward.py`，也没有 `value.py`。

练习是在纸上把缺的零件搭出来。取一个两词元的回答，用上面的玩具分布，写出带 β = {{num:ppo.beta}} 的塑形奖励 $R$，手算 KL，检查每一项的符号。再取比值 {{num:ppo.toy.ratio}}，把正优势与负优势两种情况的裁剪替代目标都填出来，说出哪一支的梯度为零。最后算 C-11M 在 fp32 下四个模型的权重内存，并指出哪两个需要梯度。这三件事能不回头地做完，你就掌握了本章没能跑起来的整套机制。

## 三条常见误解

**误解一——“KL 项只是个正则项，把 β 设得很小，专心爬奖励就行”。** 奖励模型是一个代理指标，它是在一个分布的一对对子上训练出来的。没有缰绳，策略就可以自由离开那个分布，去找评委的错处；分数一路往上，回答越来越差，这就是经典的奖励破解曲线（Amodei 等 2016；Stiennon 等 2020；Ouyang 等 2022）。β 不是装饰性的权重：太小缰绳拉不住，太大惩罚会淹没奖励，策略被粘在 SFT 副本上一点进步也没有。而且奖励模型的刻度是任意的（第 32 章），奖励没有归一化之前 β 没有意义——要拿 β 去比奖励的分布宽度，而不是它的原始大小。

**误解二——“裁剪常数是学习率，裁剪就是给奖励封顶”。** 比值裁剪是在概率比值上的信赖域，不是权重的步长，也不是分数的上限。目标取两项的最小值：优势为正时，比值涨过 $1 + \varepsilon$ 之后它就不再给钱；优势为负时，比值跌到 $1 - \varepsilon$ 以下之后它就不再给钱；另一侧那一项照样拉。这就是为什么比值 {{num:ppo.toy.ratio}} 的玩具里，正优势项被裁到 {{num:ppo.toy.pos.min}}，而负优势项保留完整的 {{num:ppo.toy.neg.min}}。奖励仍然由奖励模型说了算；裁剪限制的只是一个词元的概率朝已经有利的方向猛跑时，替代目标还能被抬高多少。

**误解三——“奖励涨了，所以策略变好了”。** 奖励模型的分数在涨，说的是代理指标的事，不是回答的事。诊断要一组数一起读：平均奖励、相对参考的平均 KL、回答长度，还有第 31 章那份独立的留出清单。在过度优化区间里，奖励继续涨，KL 也在涨，而人或金标准的评估在跌；只报奖励的报告分不出改进和钻空子。这也是本章对 TinyLLM 没有任何进步可报的原因：这里既没有奖励模型，也没有 PPO 循环，更没有可以打分的 rollout 数据。

### 自测

1. 写出 RLHF 的目标并定义每个符号。第 1 到第 31 章用的都是 $-\ln p$，为什么第 5 章说奖励加 KL 这一对才是全书唯一真正新的项？
2. 取 $\rho = {{num:ppo.toy.ratio}}$、$\varepsilon = {{num:ppo.eps}}$，计算 $A = {{num:ppo.toy.adv_pos}}$ 与 $A = {{num:ppo.toy.adv_neg}}$ 时的裁剪替代目标。哪一个被裁了？为什么最小值让另一个不被裁？
3. 计算 $\pi = ({{num:ppo.kl.p1}}, {{num:ppo.kl.p2}}, {{num:ppo.kl.p3}})$ 与参考 $({{num:ppo.kl.q1}}, {{num:ppo.kl.q2}}, {{num:ppo.kl.q3}})$ 之间的 $\mathrm{KL}(\pi \Vert \pi_{\text{ref}})$；给出 $\beta = {{num:ppo.beta}}$ 下的惩罚，以及 $r = {{num:ppo.reward}}$ 时的净奖励。为什么反向 KL 不一样？
4. 说出内存里的四个模型，并指出哪两个被训练。C-11M 在 fp32 下四份副本占多少字节？评论家给更新提供什么？
5. 在 `tinyllm/`、`configs/`、`tests/` 里搜 `ppo`、`reward`、`critic` 会返回什么？`TinyLLM-plan` PLAN §6 说第二阶段要加哪些文件？在能报出任何奖励数字之前，第三阶段的一行还得补什么？

## 本章用到的证据

| 量 | 取值 | 来源 |
|---|---|---|
| 裁剪范围 ε（玩具） | {{num:ppo.eps}} | 玩具用设计常数；PPO 裁剪范围 |
| 裁剪上下界 | {{num:ppo.clip.low}} / {{num:ppo.clip.high}} | $1 - \varepsilon$ / $1 + \varepsilon$ |
| 玩具比值 / 裁剪后比值 | {{num:ppo.toy.ratio}} / {{num:ppo.toy.ratio.clipped}} | 手算，`facts/handcalc.toml` |
| 目标值，正 / 负优势 | {{num:ppo.toy.pos.min}} / {{num:ppo.toy.neg.min}} | 玩具比值上的裁剪替代目标 |
| 比值 {{num:ppo.toy.low.ratio}} 的目标值 | {{num:ppo.toy.low.pos.min}} / {{num:ppo.toy.low.neg.min}} | 信赖域的另一侧 |
| KL 玩具，较近策略 | {{num:ppo.kl.total}} | $\sum p_i \ln(p_i/q_i)$，`facts/handcalc.toml` |
| β = {{num:ppo.beta}} 的惩罚 / 净奖励 | {{num:ppo.kl.penalty}} / {{num:ppo.net}} | 奖励取 {{num:ppo.reward}} |
| KL 玩具，较远策略 | {{num:ppo.kl2.total}} | 惩罚 {{num:ppo.kl2.penalty}}，净奖励 {{num:ppo.kl2.net}} |
| 反向 KL | {{num:ppo.kl.reverse}} | 同一个玩具上的 $\mathrm{KL}(\pi_{\text{ref}} \Vert \pi)$ |
| C-11M 一份 fp32 副本 | {{num:ppo.copy.bytes}} 字节（{{num:ppo.copy.mib}} MiB） | {{num:era_b.c11m.params}} × 4 字节 |
| 四份 fp32 副本 | {{num:ppo.four.bytes}} 字节（{{num:ppo.four.mib}} MiB） | 策略、参考模型、奖励模型、评论家 |
| C-11M 参数量 | {{num:era_b.c11m.params}} | `reports/2026-04-25-c11m.md`；第 19 章 |
| C-11M 上的标量头 | {{num:rm.head.params}} 个参数 | 第 32 章手算 |
| TinyLLM 里的强化学习代码 | 没有——没有 PPO、评论家、参考、奖励模型、`sft.py` | `tinyllm/`、`configs/`、`tests/`；`TinyLLM-plan` PLAN §6 |
| 文献 | Schulman 等（2017）；Christiano 等（2017）；Stiennon 等（2020）；Ouyang 等（2022）；Amodei 等（2016） | 正文引用 |
