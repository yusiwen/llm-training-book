<!--
status: draft
kind: demo
evidence: — (hand calculation)
-->

# 34 · DPO：不用奖励模型的偏好学习

## 问题

第 33 章让策略去爬奖励模型的分数，用一根 KL 缰绳拉住它；代价是内存里同时放着四个模型，而且每一步都要从策略现场采样回答。如果你手里已经有一对对的偏好数据——一条提示、一个被选中的回答、一个被拒绝的回答——还需要奖励模型吗？

这是一章手算章——**未在这里跑过**。TinyLLM 里没有 DPO 代码：没有偏好对，没有奖励模型，没有策略优化器，也没有一份参考副本；第一到第二阶段的合同只增加一个 SFT 模块。下面所有数字都是手工算的玩具，并用 `python3` 复核过；图画的也是这个玩具，不是一次测量。这个想法来自 Rafailov 等（2023）的 Direct Preference Optimization（直接偏好优化），它建立在 Christiano 等（2017）的成对目标与 Ouyang 等（2022）的 SFT → 奖励模型 → PPO 流水线之上。

## 先建立直觉

第 33 章的画面是一只被弹簧缰绳拴住的小狗，旁边一位训练师举着分数牌。小狗去追分数牌，弹簧不让它跑远。DPO 从这幅画里的一个观察出发：站在平衡点上，分数牌和弹簧说的是同一件事。一个在缰绳之下对某个奖励最优的策略，它离参考模型有多远，恰好就是这个奖励换来的东西。策略比冻结的 SFT 副本更愿意写出某个回答的程度——两个概率的对数比值——就是这个奖励除以 β。所以并没有一张独立的分数牌要去学：分数牌可以直接从策略自己身上读出来。

于是 DPO 不去学一个打分器再追它。它对每一对偏好数据直接问策略：你让被选中的回答比参考模型更可能的幅度，是不是大于你让被拒绝的回答更可能的幅度？这个问题是两个对数比值的比较，答案交给第 32 章的成对损失。循环里不生成任何文本；对子是固定的数据，所以一轮训练长得像 SFT——每次都是同一批——而不是一次采样。

两样东西消失了。奖励模型没有了：在偏好对上被训练的只有策略本身。评论家和采样循环也没有了：没有价值头，没有 on-policy 批次，没有每一步的生成。两样东西留下了。一份参考策略，冻结不动，因为对数比值是相对它来量的。还有偏好对，因为损失定义在被选中与被拒绝这两个回答上。

于是内存里放两个模型而不是四个：正在训练的策略，加上 SFT 模型的一份冻结副本。省下的是模型数量和采样，不是前向次数：每一对仍然要在策略上做一次前向拿到对数概率，再在参考模型上做一次前向，而后者不收梯度。

图 34-1 把同一对偏好对沿两条路画出来——第 33 章的奖励模型和 DPO 的隐式奖励——并显示它们落到同一个间隔、同一个损失上。

<figure>
{{#include ../../../figures/34-1-dpo-is-a-reparameterisation.zh.svg}}
</figure>

图 34-1 · DPO 是一次重新参数化——同一对偏好对，一条路由奖励模型打分（第 33 章），另一条路由隐式奖励 $\beta \ln(\pi_\theta/\pi_{\text{ref}})$ 打分（本章），两条路到达同一个成对损失；**手算，非实测**

## 公式

从第 33 章针对单条提示 $x$ 的目标写起：策略下的期望奖励，减去缰绳。

$$ \max\_\pi \quad \mathbb{E}\_{y \sim \pi(\cdot \mid x)}[r(x, y)] - \beta \\, \mathrm{KL}\big(\pi(\cdot \mid x) \Vert \pi\_{\text{ref}}(\cdot \mid x)\big) $$

这个优化有闭式解，而这正是全部诀窍。最大值取在

$$ \pi^*(y \mid x) = \frac{1}{Z(x)} \\, \pi_{\text{ref}}(y \mid x) \\, \exp\\!\left(\frac{r(x, y)}{\beta}\right), \qquad Z(x) = \sum_y \pi_{\text{ref}}(y \mid x) \\, \exp\\!\left(\frac{r(x, y)}{\beta}\right) $$

$Z(x)$ 是对该提示下所有可能回答做的归一化项；它让右边加起来等于一。把这行读成一句关于“某个奖励下最好的策略”的话：它就是参考模型，按 $\exp(r/\beta)$ 的因子朝高奖励的回答倾斜，然后再归一化。取对数、解出 $r$：

$$ r(x, y) = \beta \ln \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \ln Z(x) $$

第一项就是 DPO 用的隐式奖励。第二项只跟 $x$ 有关，对同一条提示的被选中回答和被拒绝回答完全相同，会在差值 $r(x, y_w) - r(x, y_l)$ 里消掉。把这个差值代进第 32 章的 Bradley–Terry 损失，记 $\Delta_w = \ln(\pi_\theta(y_w \mid x)/\pi_{\text{ref}}(y_w \mid x))$ 为被选中回答的对数比值、$\Delta_l$ 为被拒绝的那个，一对数据的损失是

$$ L_{\text{DPO}}(\theta) = -\ln \sigma\big(\beta [\Delta_w - \Delta_l]\big) $$

式子里没有奖励模型。$\theta$ 是策略的权重，就是产生 $\pi_\theta$ 的那一组；参考 $\pi_{\text{ref}}$ 永远不收梯度；$\beta$ 是第 33 章的缰绳强度，职责没有变。这一对就是第 32 章用的那个对象：提示、被选中的回答、被拒绝的回答。

动手算这个恒等式，取 $\beta = {{num:dpo.beta}}$，三个回答，参考概率 $({{num:dpo.id.pref1}}, {{num:dpo.id.pref2}}, {{num:dpo.id.pref3}})$，奖励 $({{num:dpo.id.r1}}, {{num:dpo.id.r2}}, {{num:dpo.id.r3}})$。把每个参考概率乘上 $\exp(r/\beta)$：三个权重是 {{num:dpo.id.w1}}、{{num:dpo.id.w2}}、{{num:dpo.id.w3}}，于是 $Z = {{num:dpo.id.z}}$，$\ln Z = {{num:dpo.id.lnz}}$，$\beta \ln Z = {{num:dpo.id.const}}$。除以 $Z$ 得到最优策略 $({{num:dpo.id.opt1}}, {{num:dpo.id.opt2}}, {{num:dpo.id.opt3}})$。再反解：$\beta \ln(\pi^*/\pi_{\text{ref}})$ 是 {{num:dpo.id.lr1}}、{{num:dpo.id.lr2}}、{{num:dpo.id.lr3}}；加上 $\beta \ln Z = {{num:dpo.id.const}}$，答案回到 {{num:dpo.id.r1}}、{{num:dpo.id.r2}}、{{num:dpo.id.r3}}，正是这个玩具出发时的那些奖励。对（第一个回答，第三个回答）这一对，隐式间隔是 $\beta({{num:dpo.id.lr1}} - ({{num:dpo.id.lr3}})) = {{num:dpo.id.margin}}$，恰好等于 $r_1 - r_3 = {{num:dpo.id.rdiff}}$。这个常数对一对数据不起作用，也从不进入损失。

现在看这一对的损失随策略怎么动。初始化时 $\pi_\theta = \pi_{\text{ref}}$，两个对数比值都是零，差是零，间隔是零，$\sigma(0) = {{num:dpo.init.sigma}}$：损失是 $\ln 2 = {{num:dpo.init.loss}}$，也就是第 32 章的平局值，而梯度 $dL/d\Delta = \beta(\sigma - 1)$ 是 {{num:dpo.init.grad}}——每个对数比值上挨一记 {{num:dpo.init.push}} 的推力。假设策略挪了一点点，到 $\Delta_w = {{num:dpo.mid.lrw}}$、$\Delta_l = {{num:dpo.mid.lrl}}$，差为 {{num:dpo.mid.delta}}：间隔是 {{num:dpo.mid.margin}}，$\sigma = {{num:dpo.mid.sigma}}$，损失降到 {{num:dpo.mid.loss}}，推力降到 {{num:dpo.mid.push}}。换成恒等式玩具里的那个最优策略，对数比值是 {{num:dpo.moved.lrw}} 和 {{num:dpo.moved.lrl}}：差为 {{num:dpo.moved.delta}}，间隔 {{num:dpo.moved.margin}}，$\sigma = {{num:dpo.moved.sigma}}$，损失 {{num:dpo.moved.loss}}，推力 {{num:dpo.moved.push}}。这个损失就是第 32 章间隔 0.80 那一对排对了时的值，本来就该如此：图 34-1 的两条路是同一套算术。

对策略的梯度很短。设 $\Delta$ 是对数比值之差，$\partial L/\partial \Delta = \beta(\sigma(\beta \Delta) - 1)$，在这一对被排得足够对之前为负；它带着相反的符号分别落到两个回答上：

$$ \nabla_\theta L = -\beta \\, \sigma(-\beta \Delta) \left[ \nabla_\theta \ln \pi_\theta(y_w \mid x) - \nabla_\theta \ln \pi_\theta(y_l \mid x) \right] $$

所以一步会把被选中回答的对数概率抬高，把被拒绝的按同样幅度压低，权重取决于这一对现在还有多错。与 SFT 有两点不同：一个损失里同时比较两个回答，而不是一个回答对着一个标签；权重不再是第 9 章那个残差，而是一个由 $\beta$ 定下间隔的逻辑函数。与 PPO 也有两点不同：没有奖励模型，没有评论家；也没有对旧策略的比值，因为本来就没有 on-policy 批次。

β 的作用可以从扫描里读出来。把差固定在 {{num:dpo.moved.delta}}，转系数。$\beta = {{num:dpo.beta.low}}$ 时间隔是 {{num:dpo.sweep.b01.margin}}，$\sigma = {{num:dpo.sweep.b01.sigma}}$，损失 {{num:dpo.sweep.b01.loss}}——比抛硬币只好一点点。$\beta = {{num:dpo.beta.mid}}$ 时间隔 {{num:dpo.sweep.b025.margin}}，$\sigma = {{num:dpo.sweep.b025.sigma}}$，损失 {{num:dpo.sweep.b025.loss}}；$\beta = {{num:dpo.beta.high}}$ 时间隔 {{num:dpo.sweep.b10.margin}}，$\sigma = {{num:dpo.sweep.b10.sigma}}$，损失 {{num:dpo.sweep.b10.loss}}。β 越大，同样的对数比值之差换来更大的间隔，损失就更有力地把这一对分开；按第 33 章的读法，也就是离开参考模型的代价更大。β 越小，策略可以先漂得很远，间隔才慢慢变大，数据几乎管不住它。已发表的 DPO 跑法用接近 {{num:dpo.beta.low}} 的 β，配合好几个 nat 的对数比值；本章的玩具用 {{num:dpo.beta}}，只为让数字好读，机制是一样的。

代价呢。内存里两份模型：C-11M 在 fp32 下是 {{num:dpo.two.bytes}} 字节，约 {{num:dpo.two.mib}} MiB，而第 33 章的四份是 {{num:ppo.four.mib}} MiB。没有奖励模型的前向，没有评论家，没有每一步的生成。付出的是：每一对都要在策略上做一次带梯度的前向，在参考模型上做一次不带梯度的前向。所以缩小的是内存和循环；数据并没有缩小——偏好对还是第 32 章需要的那批，参考模型也还是得额外留着的那一份。

## 在 TinyLLM 里看哪里

包里没有 DPO，也没有偏好数据。在 `tinyllm/`、`configs/`、`tests/` 的 Python 与 YAML 文件里不区分大小写地搜 `dpo`、`preference` 或 `reward`，什么都搜不到；在 `tinyllm/` 和 `configs/` 里搜 `sft` 同样什么都搜不到。`tinyllm/` 里是八个模块加一个 `__init__.py`——`config`、`data`、`evaluate`、`lr`、`model`、`sample`、`tokenizer`、`train`——所以没有 `dpo.py`，没有 `preference.py`，也没有 `sft.py`。`Llama.forward` 返回下一词元的 logits，这正是算对数概率要用的张量；`cross_entropy(logits, labels, ignore_index=-1)` 在没被掩码的位置上返回一个平均值：它是用来平均的，不是用来交出两段序列各自的对数概率之和的。`tinyllm/evaluate.py` 用同一套掩码给一个划分打分（第 13 章）。没有东西去加载一对数据，没有东西按词元把对数比值加总，也没有东西在训练中的模型旁边留一份冻结副本。

计划对顺序的说法也一样。`TinyLLM-plan` PLAN §6 的第一到第二阶段合同，加的是 `tinyllm/sft.py`、`scripts/build_sft_data.py` 和 `configs/sft-c11m.yaml`，再加测试与报告，别的一个没点。真要加一行 DPO，还得补一个成对数据的构造器（一条提示、两个回答、其中一个标为被选中），一份从 SFT 检查点加载并冻结的参考副本，一个对两个模型都按回答求对数概率之和的步骤，以及上面那个成对损失——合同里一条都没有。而 SFT 本身正是产出那些偏好对所要依据的检查点的那一步：第 32 章说过，偏好对需要一个会回答的模型，第 29 章的 SFT 跑出来的就是那个模型。

所以诚实的状态和第 32、33 章一样：文献里有配方，这个仓库里没有代码。没有 DPO 的运行，没有偏好对，也没有一条不含奖励模型的曲线。

## 动手

下面这段算术只用标准库 Python。在书的工作目录里跑即可，不导入 TinyLLM，也不需要模型。它计算恒等式玩具、成对损失的三个状态、β 扫描，以及两份模型的内存和留出准确率：

```
python3 -c "import math; s=lambda z:1/(1+math.exp(-z)); L=lambda m:math.log(1+math.exp(-m)); b=0.5; pr=(0.5,0.3,0.2); r=(0.4,0.0,-0.4); w=[p*math.exp(x/b) for p,x in zip(pr,r)]; Z=sum(w); print(round(w[0],6),round(w[1],2),round(w[2],6),round(Z,6),round(math.log(Z),6),round(b*math.log(Z),6)); opt=[x/Z for x in w]; print([round(o,6) for o in opt]); lr=[math.log(o/p) for o,p in zip(opt,pr)]; print([round(x,6) for x in lr],round(lr[0]-lr[2],2),round(b*(lr[0]-lr[2]),2)); g=lambda lw,ll:(round(lw-ll,2),round(b*(lw-ll),2),round(s(b*(lw-ll)),6),round(L(b*(lw-ll)),6),round(b*(s(b*(lw-ll))-1),6)); print(g(0.0,0.0)); print(g(0.40,-0.60)); print(g(lr[0],lr[2])); h=lambda m:(round(m,2),round(s(m),6),round(L(m),6)); print([h(bx*1.6) for bx in (0.1,0.25,1.0)]); print(f'{2*45633024:,}',round(2*45633024/1048576,3),round(7/8,3))"
```

它打印：

```
1.11277 0.3 0.089866 1.502636 0.407221 0.203611
[0.740545, 0.199649, 0.059805]
[0.392779, -0.407221, -1.207221] 1.6 0.8
(0.0, 0.0, 0.5, 0.693147, -0.25)
(1.0, 0.5, 0.622459, 0.474077, -0.18877)
(1.6, 0.8, 0.689974, 0.371101, -0.155013)
[(0.16, 0.539915, 0.616344), (0.4, 0.598688, 0.513015), (1.6, 0.832018, 0.183901)]
91,266,048 87.038 0.875
```

第一行是三个权重、$Z$、$\ln Z$ 与 $\beta \ln Z$。第二行是最优策略；第三行是三个对数比值、它们的差与间隔。第四到第六行分别是初始化时、训练一小会儿之后、以及恒等式玩具最优处的成对损失，每行是（差，间隔，$\sigma$，损失，梯度）。第七行是扫描：差固定为 1.60 时，三个 β 各自对应的（间隔，$\sigma$，损失）。第八行是两份模型的内存（字节与 MiB），以及 8 对里排对 7 对的留出准确率。每个数在 `facts/handcalc.toml` 里都有一条手算记录。

然后是仓库检查。在 `~/git/TinyLLM` 里：

```
ls tinyllm/*.py
grep -rnEi '\b(dpo|preference|reward)\b' tinyllm/ configs/ tests/ --include='*.py' --include='*.yaml' | wc -l
```

它打印九个文件名，然后是 `0`。没有 `dpo.py`，没有 `preference.py`，也没有 `sft.py`。

练习是把算术重做一遍，然后读出缺了什么。自己挑一对对数概率（被选中的与被拒绝的），算出差、$\beta = {{num:dpo.beta}}$ 时的间隔和损失，再用 $\beta = {{num:dpo.beta.low}}$ 和 $\beta = {{num:dpo.beta.high}}$ 各算一遍，说出损失把这一对往哪个方向推。把三个回答的玩具亲手反解一次。然后用文字数出：一次 DPO 训练步骤需要什么而 TinyLLM 没有——一个存着对子的文件、一份冻结的参考模型、按回答求和的对数概率、一个读两个回答的损失。这四样能点名、损失能默写出来，你就掌握了本章没能跑起来的全部内容。

## 三条常见误解

**误解一——“DPO 和 RLHF 是两个不同的目标，它属于监督学习”。** 损失看着像监督学习——固定的一对、一个二元标签——但它就是第 33 章那个带 KL 正则的目标，解出最优再代回比较损失。这正是 $\beta$ 是同一个符号、同一个含义的原因：它是 KL 项的系数。消失的是奖励模型和评论家，不是参考模型，也不是缰绳。区别在工程上：没有采样循环，所以没有 on-policy 批次；也没有一个要单独训练、反复重训的打分器。

**误解二——“没有奖励模型就没有东西可钻，DPO 不会过度优化”。** 隐式奖励是 $\beta \ln(\pi_\theta/\pi_{\text{ref}})$，所以抬高被选中回答的对数比值、压低被拒绝回答的对数比值仍然是全部内容，而损失没有一个配分函数给它兜底。对子固定时，拉大差值最便宜的办法可能是让被拒绝的回答变得非常不可能，而不是让被选中的变好——这就是似然位移：被选中回答的概率可能在间隔变大的同时下降。回答越长，词元越多，攒下的对数比值也越多，所以长度或啰嗦的偏差同样会出现。因此评估不能只看损失：留出成对准确率——差为正就算排对，也就是 $\sigma(\beta \Delta) > 0.5$；8 对留出数据里 7 对排对时准确率是 {{num:dpo.holdout.accuracy}}，翻掉一对再动 {{num:dpo.holdout.step}}——旁边还要配上对 SFT 模型在新提示上的胜率比较，以及第 31 章那份独立清单。Rafailov 等（2023）在摘要、单轮对话和情感控制三类任务上报告了一个裁判模型给出的胜率，并把 DPO 与基于 PPO 的 RLHF 基线相比；本书没有引用那篇论文里的任何数字，因为没有为这本书复核过。

**误解三——“DPO 取代了 SFT，而且不需要参考模型”。** 它需要一份冻结的参考策略，通常就是 SFT 模型：对数比值是相对它定义的，$\beta$ 乘的也是它，没有它损失就没有可量的东西。它通常也从 SFT 检查点出发，所以 SFT 是前提而不是被取代的对象。而且这份参考锚住的是 SFT 的分布，不是基座模型的分布——所以 DPO 把策略留在 SFT 的回答附近，这正是第 33 章画的那根缰绳，只是拉它的换成了成对损失，不再是一个奖励模型。

### 自测

1. 从 $\max E[r] - \beta \mathrm{KL}(\pi \Vert \pi_{\text{ref}})$ 出发，推导 $\pi^*$ 的闭式并反解出 $r$。为什么 $\beta \ln Z(x)$ 会从一对数据的间隔里消失？
2. 取 $\beta = {{num:dpo.beta}}$，被选中回答的对数比值 {{num:dpo.mid.lrw}}、被拒绝的 {{num:dpo.mid.lrl}}，算出差、间隔、$\sigma$ 与损失。这是本章的哪个状态？梯度对两个回答分别做了什么？
3. β 起什么作用？给出差为 1.60 时 $\beta = {{num:dpo.beta.low}}$、{{num:dpo.beta.mid}}、{{num:dpo.beta.high}} 三种情况下的间隔与损失，并说明哪一侧把策略拉得更靠近参考模型。
4. 说出还留在内存里的两个模型，和 DPO 仍然需要的两样东西。为什么它的批次不是 on-policy 的？每一对仍然要付什么？
5. 在 `tinyllm/`、`configs/`、`tests/` 里搜 `dpo`、`preference`、`reward` 会返回什么？合同要加哪些文件？在能报出任何数字之前，一行 DPO 还缺哪四样东西？

## 本章用到的证据

| 量 | 取值 | 来源 |
|---|---|---|
| 玩具用的 $\beta$ | {{num:dpo.beta}} | 玩具用设计常数；即第 33 章的缰绳系数 |
| 恒等式玩具的权重 | {{num:dpo.id.w1}} / {{num:dpo.id.w2}} / {{num:dpo.id.w3}} | $\pi_{\text{ref}} \exp(r/\beta)$，手算 |
| 配分函数 $Z$ / $\ln Z$ / $\beta \ln Z$ | {{num:dpo.id.z}} / {{num:dpo.id.lnz}} / {{num:dpo.id.const}} | `facts/handcalc.toml` |
| 最优策略 | {{num:dpo.id.opt1}} / {{num:dpo.id.opt2}} / {{num:dpo.id.opt3}} | $w / Z$ |
| 最优策略的对数比值 | {{num:dpo.id.lr1}} / {{num:dpo.id.lr2}} / {{num:dpo.id.lr3}} | $\ln(\pi^*/\pi_{\text{ref}})$ |
| 差 / 间隔 / 奖励差 | {{num:dpo.id.lrdiff}} / {{num:dpo.id.margin}} / {{num:dpo.id.rdiff}} | 隐式间隔等于 $r_1 - r_3$ |
| 初始化时的成对损失 | {{num:dpo.init.loss}} | $\ln 2$；$\sigma = {{num:dpo.init.sigma}}$，推力 {{num:dpo.init.push}} |
| 训练一小会儿后的成对损失 | {{num:dpo.mid.loss}} | 差 {{num:dpo.mid.delta}}，$\sigma = {{num:dpo.mid.sigma}}$，推力 {{num:dpo.mid.push}} |
| 玩具最优处的成对损失 | {{num:dpo.moved.loss}} | 差 {{num:dpo.moved.delta}}，间隔 {{num:dpo.moved.margin}}，推力 {{num:dpo.moved.push}} |
| 差 {{num:dpo.moved.delta}} 下的 β 扫描 | {{num:dpo.sweep.b01.loss}} / {{num:dpo.sweep.b025.loss}} / {{num:dpo.sweep.b10.loss}} | $\beta = {{num:dpo.beta.low}}$ / {{num:dpo.beta.mid}} / {{num:dpo.beta.high}} |
| C-11M 两份 fp32 副本 | {{num:dpo.two.bytes}} 字节（{{num:dpo.two.mib}} MiB） | 策略 + 冻结参考；第 33 章四份为 {{num:ppo.four.mib}} MiB |
| 留出成对准确率 | {{num:dpo.holdout.accuracy}}（{{num:dpo.holdout.correct}} / {{num:dpo.holdout.pairs}}） | 本章的玩具留出集，不是实测 |
| TinyLLM 里的 DPO 代码 | 没有——没有偏好对、没有参考副本、没有成对损失、没有 `sft.py` | `tinyllm/`、`configs/`、`tests/`；`TinyLLM-plan` PLAN §6 |
| 文献 | Rafailov 等（2023）；Christiano 等（2017）；Ouyang 等（2022） | 正文引用 |
