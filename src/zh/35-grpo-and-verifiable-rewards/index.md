<!--
status: draft
kind: demo
evidence: — (literature)
-->

# 35 · GRPO 与可验证的奖励

## 问题

第 33 章的 PPO 要在内存里同时放四个模型——策略、冻结的参考模型、奖励模型和评论家；第 34 章的 DPO 扔掉了奖励模型，却仍然需要一对对写好的偏好数据。如果任务有一个计算机能检查的答案——一道算式末尾的数字、一段能通过测试的程序——那么同一条提示下的一组回答能不能自己当自己的基线，而检查器本身能不能就是奖励？

这是一章文献章——**未在这里跑过**。TinyLLM 里没有强化学习代码：没有 rollout，没有评论家，没有奖励模型，没有答案检查器，也没有偏好对。第一到第二阶段的合同只增加一个 SFT 模块；RL 循环是更后面才有的想法。下面每个数字都是手工算的玩具，并用 `python3` 复核过；图 35-1 是示意图，不是测量。文献来源是 Shao 等（2024）的 DeepSeekMath，它提出了 GRPO；DeepSeek-R1（2025），它报告了在推理任务上用规则奖励做训练；Schulman 等（2017），GRPO 留下的那个裁剪替代目标出自这里；以及 Rafailov 等（2023）——奖励与离参考模型的距离是同一件事的两个侧面，本章读 KL 项的方式与第 34 章相同。

## 先建立直觉

第 33 章是让一个学出来的评论家回答"这个回答对这条提示来说是不是超出预期"。GRPO 不为此再训练一个网络，它用这条提示自己的回答来回答：把同一条提示交给模型若干次，让一个检查器给每个回答打分，再把每个分数与这一组的平均值比。想象四个学生考同一张卷子：一位没看过卷子的老师也能说出第三位是不是考得比全班好——班级平均分就是基线，全班的分数散布告诉你这个差距算大还是算小。不需要学一个"典型回答能得多少分"的模型；同一条提示的几个回答本身就是一个。

这幅图去掉了评论家；当任务有检查器时，也去掉了奖励模型。它留下了参考模型：第 33 章的 KL 项仍然把策略往冻结的 SFT 副本那边拉，裁剪比值仍然给每一步设上限。新的有三样。回答是一组一起来，不是一次一个。一个回答的优势是相对同组伙伴量的，不是相对价值头的预测量的。奖励不是一个学出来的裁判，而是一个程序。

检查器长什么样：算术题取最终答案，做规范化——论文要求答案按固定格式写，比如放进一个方框里——再与标准答案按字符串比较；代码把回答交给编译器和一组预先写好的测试；格式要求用一个模式去匹配。DeepSeek-R1（2025）描述的正是这一套：对最终答案的正确性奖励，对代码用带测试用例的编译器，再对回答的结构给一个格式奖励。论文用"学出来的奖励模型容易被钻空子"来论证为什么用规则奖励，而这正是第 33 章那根缰绳要防的失效。

长思维链也是从这里进的故事。DeepSeek-R1（2025）报告说，在这些奖励之下回答变长了：模型在给出答案之前写了更多词元。奖励里没有任何一项要求长度——它只要求最终答案对得上。更长、能通过更多检查的推演活下来，短而失败的尝试被压下去。长度是哪类回答能通过的副产品，是一个值得盯住的副作用，而不是目标里的一项。同一篇论文也点明了一路遇到的问题，包括语言混杂和奖励被钻空子。

图 35-1 画出这个循环：一条提示变成一组回答，一个检查器逐个打分，组的均值与散布把分数变成优势，这些优势进入第 33 章那个裁剪替代目标。评论家和学出来的奖励模型被画成两个已经去掉的框。

<figure>
{{#include ../../../figures/35-1-grpo-the-group-is-the-baseline.zh.svg}}
</figure>

图 35-1 · GRPO：组就是基线——一条提示、一组采样出来的回答、一个检查器逐个打分，组的均值与散布被减掉，得到每个回答的优势；没有价值模型，也没有学出来的奖励模型；**示意图——未实测**

## 公式

第 33 章把优势写成"回报减去评论家的预测"：$A_t = Q(s_t, y_t) - V_\psi(s_t)$。GRPO 把 $V_\psi$ 换成一个从采样里算出来的数。对一条提示 $q$，从 $\pi_{\text{old}}$——生成这一批时策略的样子——采样出 $G$ 个回答 $o_1, \dots, o_G$，用检查器逐个打分，记这些分数为 $r_1,\dots,r_G$。第 $i$ 个回答的优势是

$$ A_i = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G)} $$

目标就是带 KL 缰绳的裁剪替代目标，在组内取平均：

$$ J_{\text{GRPO}}(\theta) = \mathbb{E}\Bigg[\frac{1}{G}\sum_{i=1}^{G}\Big(\min\big(\rho_i A_i,\ \operatorname{clip}(\rho_i, 1-\varepsilon, 1+\varepsilon)\, A_i\big) - \beta\,\mathrm{KL}\big(\pi_\theta \Vert \pi_{\text{ref}}\big)\Big)\Bigg], \quad \rho_i = \frac{\pi_\theta(o_i \mid q)}{\pi_{\text{old}}(o_i \mid q)} $$

逐个符号读。$q$ 是一条提示；$G$ 是组的大小，是一个设计常数——下面的玩具里取四；$o_i$ 是第 $i$ 个完整回答，$r_i$ 是检查器给它的奖励；均值和标准差只在这一组的 $G$ 个奖励上计算；$A_i$ 是组归一化的优势；$\rho_i$ 是新策略对整段回答的概率除以旧策略的；$\varepsilon$ 是第 33 章的裁剪范围；$\beta$ 是第 33 章的缰绳强度；$\pi_{\text{ref}}$ 是冻结的 SFT 副本。真正的实现里，KL 项按词元求和，旧策略的对数概率跟批次一起存下来，而不是再多留一份模型；下面的玩具根本不算 KL，直接沿用第 33 章的数字。GRPO 只改了 PPO 的一行——优势从哪里来。裁剪、缰绳、参考模型和 on-policy 批次都留着。

在一个四元组上做归一化。取奖励 $({{num:grpo.r1}}, {{num:grpo.r2}}, {{num:grpo.r3}}, {{num:grpo.r4}})$。均值是 {{num:grpo.mean}}，四个偏差是 {{num:grpo.dev1}}、{{num:grpo.dev2}}、{{num:grpo.dev2}}、{{num:grpo.dev2}}。不做任何归一化时，这些偏差就是"只用均值当基线"会给出的优势：通过的那个回答值 {{num:grpo.dev1}}，每个没通过的 {{num:grpo.dev2}}。它们的样本标准差（$n-1$ 的约定）是 {{num:grpo.std.sample}}，除下去得到优势 $({{num:grpo.adv1}}, {{num:grpo.adv2}}, {{num:grpo.adv2}}, {{num:grpo.adv2}})$，加起来是 {{num:grpo.adv.sum}}。换用总体标准差 {{num:grpo.std.pop}} 去除，同一个回答拿到 ${{num:grpo.adv.pop1}}$，每个失败拿 ${{num:grpo.adv.pop2}}$——同一组，步子大了 {{num:grpo.adv.ratio}} 倍。这个约定是一种选择，不是装饰；不写明用哪一种的代码不可复现。图 35-2 把这一组摆成三行数字。

<figure>
{{#include ../../../figures/35-2-the-group-in-numbers.zh.svg}}
</figure>

图 35-2 · 把一组答案算成数字——四个奖励（{{num:grpo.r1}}、{{num:grpo.r2}}、{{num:grpo.r3}}、{{num:grpo.r4}}）对均值 {{num:grpo.mean}} 给出偏差 {{num:grpo.dev1}} 与 {{num:grpo.dev2}}；除以样本标准差 {{num:grpo.std.sample}} 之后变成优势 {{num:grpo.adv1}} 与 {{num:grpo.adv2}}

再看"平"的那一组。给四个回答都打上检查器给正确答案的那个分数：均值是 {{num:grpo.flat.mean}}，每个偏差都是零，标准差是 {{num:grpo.flat.std}}，除数是零。每个实现都会为这种情况加保护，给四个回答都返回 {{num:grpo.flat.adv}}。比保护更值得注意的是后果：一个模型每个样本都通过的提示，和一个每个样本都失败的提示，在这一个批次里都教不了任何东西。有用的提示是那种有对有错的；也正是"一组四个"让标准差的噪声这么大——三个失败里侥幸对一个，值 {{num:grpo.adv1}}，而不是奖励 1。一步的大小取决于同组另外三个回答。

然后是裁剪，用第 33 章的 $\varepsilon = {{num:ppo.eps}}$ 和范围 $[{{num:ppo.clip.low}}, {{num:ppo.clip.high}}]$。取比值 ${{num:ppo.toy.ratio}}$，回答的优势是 ${{num:grpo.adv1}}$：两项分别是 $\rho A = {{num:grpo.step.pos.rA}}$ 和 $\operatorname{clip}(\rho)A = {{num:ppo.clip.high}} \times {{num:grpo.adv1}} = {{num:grpo.step.pos.clipA}}$，最小值是 {{num:grpo.step.pos.min}}，比值被截住了——这个方向不再有梯度，正是第 33 章那块路标。同一个比值配上优势 ${{num:grpo.adv2}}$：两项是 ${{num:grpo.step.neg.rA}}$ 和 ${{num:grpo.step.neg.clipA}}$，最小值 {{num:grpo.step.neg.min}}，没被裁剪，所以低于平均的回答仍然被往下压。信任区的另一侧，比值 ${{num:ppo.toy.low.ratio}}$：正优势的回答得到 ${{num:grpo.step.low.pos.rA}}$ 对 ${{num:grpo.step.low.pos.clipA}}$，最小值 {{num:grpo.step.low.pos.min}}，被拉回旧策略；负优势的回答得到 ${{num:grpo.step.low.neg.rA}}$ 对 ${{num:grpo.step.low.neg.clipA}}$，最小值 {{num:grpo.step.low.neg.min}}，被裁剪。四种情形，几何形状与第 33 章的玩具一样。

代价。模型方面：配一个学出来的奖励模型时，GRPO 要留三份拷贝——策略、参考模型、奖励模型——C-11M 在 fp32 下是 {{num:grpo.three.bytes}} 字节，约 {{num:grpo.three.mib}} MiB。奖励可验证时奖励模型没了，剩两份拷贝：{{num:dpo.two.bytes}} 字节、{{num:dpo.two.mib}} MiB，与第 34 章绕另一条路得到的数量相同；第 33 章的四份是 {{num:ppo.four.mib}} MiB。采样方面：PPO 每条提示要一个回答，GRPO 要 $G$ 个，所以下面的玩具对每条提示生成四个回答、存四份旧的对数概率。评论家的那一次前向，换成了 $G-1$ 次额外的生成——对长回答的任务是笔亏本买卖，对生成便宜、评论家难拟合的情形则划算。

## 在 TinyLLM 里看哪里

包里没有 GRPO，也没有 GRPO 循环的任何零件。在 `tinyllm/`、`configs/`、`tests/` 里不区分大小写地搜 `grpo`、`ppo`、`reward`、`preference`、`critic`、`advantage`、`rlhf`、`dpo`、`verifier` 或 `verifiable`，什么都搜不到——一行都没有。`tinyllm/` 里是八个模块加 `__init__.py`：`config`、`data`、`evaluate`、`lr`、`model`、`sample`、`tokenizer`、`train`。rollout 能复用的两件东西在那里，但都不是 RL：`Llama.generate(idx, max_new_tokens, temperature, top_k, top_p, seed, use_cache, eos_id)` 从一条提示采样续写，所以组采样器可以用不同的 seed 调它 $G$ 次；`tinyllm/sample.py` 已经把确定性样本写进一个 markdown 文件，还带一个记忆探针 `longest_train_match`，检查样本是不是抄了训练文本——这是对文本的检查，不是对答案的检查。包里没有任何答案解析器、测试运行器、奖励函数，也没有检查最终结果的检查器；`tinyllm/data.py` 里那个叫 `verify_manifest` 的函数校验的是数据文件的 sha256 摘要，不是答案。`cross_entropy(logits, labels, ignore_index=-1)` 仍是唯一的损失，它拿词表 logits 去对词元标签：里面没有任何位置能放一个标量优势，或一个对旧策略的比值。

计划对顺序的说法也一样。`TinyLLM-plan` PLAN §6 的第一到第二阶段合同增加 `tinyllm/sft.py`、`scripts/build_sft_data.py` 和 `configs/sft-c11m.yaml`，加测试与报告，以及日期在 2026-12-05 之后的提交，并且对第一阶段代码零改动；测试切分的第 5,000–9,999 行留给第二阶段的评估。没有一行提到奖励、检查器、rollout 或 GRPO。而 SFT 在前，理由上面的算术已经说清了：基座模型几乎什么都答不对，一组四个就是四个零，均值和散布都是零，每个优势都是零。第 29 章的 SFT 检查点，才是让每一组里有对有错、有东西可学的那一步。

真要加一行 GRPO，还得补：带 seed 的组采样器、按任务各自的检查器、存旧策略逐词元对数概率的地方、带零散布保护的组归一化、带逐词元 KL 的裁剪替代目标（相对冻结的参考模型），以及一份把留出准确率与奖励、回答长度、平均 KL 并排记录的报告。这些仓库里都没有，所以诚实的状态和第 33 章一样：文献里有配方，没有曲线可看。

## 动手

下面这段算术只用标准库 Python。在书的工作目录里跑即可，不导入 TinyLLM，也不需要模型。它计算组的均值与偏差、两种标准差约定、"平"的那一组、四种情形下的裁剪替代目标，以及 C-11M 三份和两份拷贝的内存：

```
python3 -c "import math; r=(1.0,0.0,0.0,0.0); n=len(r); m=sum(r)/n; d=[x-m for x in r]; s_s=math.sqrt(sum(x*x for x in d)/(n-1)); s_p=math.sqrt(sum(x*x for x in d)/n); A=[x/s_s for x in d]; print(round(m,2),[round(x,2) for x in d],round(s_s,6),round(s_p,6)); print([round(a,6) for a in A],[round(x/s_p,6) for x in d],round(sum(A),6)); e=0.2; lo,hi=1-e,1+e; c=lambda x:min(hi,max(lo,x)); f=lambda rho,a:(round(c(rho),2),round(rho*a,6),round(c(rho)*a,6),round(min(rho*a,c(rho)*a),6)); print(round(lo,2),round(hi,2),[f(rho,a) for rho,a in ((1.3,1.5),(1.3,-0.5),(0.7,1.5),(0.7,-0.5))]); r2=(1.0,1.0,1.0,1.0); m2=sum(r2)/4; d2=[x-m2 for x in r2]; s2=math.sqrt(sum(x*x for x in d2)/3); A2=[0.0]*4 if s2==0 else [x/s2 for x in d2]; print(round(m2,2),round(s2,6),[round(a,6) for a in A2]); print(f'{3*45633024:,}',round(3*45633024/1048576,3),f'{2*45633024:,}',round(2*45633024/1048576,3))"
```

它打印：

```
0.25 [0.75, -0.25, -0.25, -0.25] 0.5 0.433013
[1.5, -0.5, -0.5, -0.5] [1.732051, -0.57735, -0.57735, -0.57735] 0.0
0.8 1.2 [(1.2, 1.95, 1.8, 1.8), (1.2, -0.65, -0.6, -0.65), (0.8, 1.05, 1.2, 1.05), (0.8, -0.35, -0.4, -0.4)]
1.0 0.0 [0.0, 0.0, 0.0, 0.0]
136,899,072 130.557 91,266,048 87.038
```

第一行是均值、四个偏差、样本标准差和总体标准差。第二行是两种约定下的优势以及它们的和。第三行是裁剪：先是边界，然后对每一对（比值，优势）给出被裁剪后的比值、$\rho A$、$\operatorname{clip}(\rho)A$ 和最小值。第四行是"平"的那一组：均值、散布和四个零优势。第五行是 C-11M 三份拷贝（策略、参考模型、奖励模型）和两份拷贝（策略、参考模型）的内存，单位是字节和 MiB。每个数在 `facts/handcalc.toml` 里都有一条手算记录。

然后是仓库检查。在 `~/git/TinyLLM` 里：

```
ls tinyllm/*.py
grep -rnEi '\b(grpo|ppo|reward|preference|critic|advantage|rlhf|dpo|verifier|verifiable)\b' tinyllm/ configs/ tests/ | wc -l
```

它打印九个文件名，然后是 `0`。没有 `grpo.py`，没有 `ppo.py`，没有 `reward.py`，没有 `checker.py`，也没有 `sft.py`。

练习是把算术重做一遍，然后读出缺了什么。自己挑一组四个奖励——要有对有错，比如两对两错——算出均值、两种标准差和两种约定下的优势，再拿最好的那个回答的优势，在比值 1.3 和 0.7 上跑裁剪替代目标，逐种情形回答：通过比值的梯度是不是零。然后取一组四个全通过，用一句话说清更新做了什么。最后用文字数出：一步 GRPO 需要什么而 TinyLLM 没有——组采样器、检查器、存下来的旧对数概率、零散布保护，以及一份带 KL 求和的冻结参考模型。这五样能点名、目标能默写出来，你就掌握了本章没能跑起来的全部内容。

## 三条常见误解

**误解一——"GRPO 就是去掉了评论家的 PPO，所以更便宜，也不需要参考模型"。** 评论家走了；参考模型留着，因为 KL 项仍然是相对一份冻结的 SFT 副本量的，旧策略的对数概率也还得存下来，$\rho_i$ 才有分母。换来的不是免费午餐，而是一张不同的价目表：每一步少一个网络的一次前向，每条提示多 $G-1$ 个回答。而且只有当这条提示能产生有对有错的一组时，组才是个基线；四个零给出四个零优势，所以教得动的提示是策略已经半会做的那种。因此这个方法长在 SFT 之上，而不是替掉它。

**误解二——"奖励可验证就不会被钻空子，所以 KL 缰绳可以放松"。** 检查器是程序，而程序会以作者没打算的方式被满足。格式奖励可以在答案错的时候照拿；只比对答案会接受推理乱七八糟但数字碰对的回答；宽松的规范化会接受一个长表达式里的某个子串；漏掉边界情形的测试会让在边界上失败的代码通过。DeepSeek-R1（2025）在正确性奖励旁边配了一个格式奖励，并把它跑出来的问题里的奖励被钻空子、语言混杂点了名——这正是要留着缰绳、并且不能只看奖励的理由。一份报告该带的检查有：在 rollout 从未见过的题上的留出准确率；格式通过率与准确率分开报；回答长度的分布；亲手读一批"做对了"的回答，找那些蒙对的解；把检查器改严格一点，看通过率还撑不撑得住。

**误解三——"优势就是奖励；归一化只是装饰"。** 减均值让正负号相对这条提示自己的典型结果：四个人里只过一个时，过的那个人值 {{num:grpo.adv1}}；四个人全过时，过的那个人值 {{num:grpo.flat.adv}}。除标准差则让不同提示之间有一个共同的尺度，这才让一个学习率同时服务容易和难的题——但它除的也是从四个样本里估出来的数，于是一个回答的步长取决于另外三个。同一组换用另一种标准差约定，得到的是 {{num:grpo.adv.pop1}} 而不是 {{num:grpo.adv1}}。这就是上面的玩具两种都打印的原因。

### 自测

1. 写出 GRPO 的优势和 GRPO 的目标。哪一项替换了评论家？第 33 章 PPO 目标里的哪一项没有变？参考模型为什么留下来？
2. 对奖励 $({{num:grpo.r1}}, {{num:grpo.r2}}, {{num:grpo.r3}}, {{num:grpo.r4}})$，算均值、偏差和两种标准差约定下的优势。四个全通过的一组给出什么？这对"哪些提示教得动"意味着什么？
3. 取 $\varepsilon = {{num:ppo.eps}}$、比值 ${{num:ppo.toy.ratio}}$，算 $A = {{num:grpo.adv1}}$ 和 $A = {{num:grpo.adv2}}$ 两种情形的裁剪替代目标。哪一支的梯度是零？负优势的情形有什么不同？
4. 数一数 C-11M 在 fp32 下，配学出来的奖励模型和配检查器时各有几份拷贝。抵消掉评论家的新代价是什么？为什么 SFT 是前提而不是被替代的对象？
5. 在 `tinyllm/`、`configs/`、`tests/` 里搜会返回什么？第一到第二阶段的合同加了什么？在能报出任何奖励数字之前，一行 GRPO 还缺哪五样？

## 本章用到的证据

| 量 | 取值 | 来源 |
|---|---|---|
| 组内奖励（玩具） | {{num:grpo.r1}} / {{num:grpo.r2}} / {{num:grpo.r3}} / {{num:grpo.r4}} | 本章的设计玩具；四个里一个通过 |
| 组均值 / 偏差 | {{num:grpo.mean}} / {{num:grpo.dev1}}, {{num:grpo.dev2}} | 手算，`facts/handcalc.toml` |
| 样本标准差 / 总体标准差 | {{num:grpo.std.sample}} / {{num:grpo.std.pop}} | 同一组的两种约定 |
| 优势（$n-1$ 约定） | {{num:grpo.adv1}} / {{num:grpo.adv2}} | $(r_i - \mathrm{mean})/\mathrm{std}$；和为 {{num:grpo.adv.sum}} |
| 优势（$n$ 约定） | {{num:grpo.adv.pop1}} / {{num:grpo.adv.pop2}} | 大 {{num:grpo.adv.ratio}} 倍 |
| "平"的一组 | 均值 {{num:grpo.flat.mean}}，标准差 {{num:grpo.flat.std}}，优势 {{num:grpo.flat.adv}} | 四个奖励相等 |
| 裁剪范围 ε（玩具） | {{num:ppo.eps}} | 第 33 章的设计常数 |
| 比值 {{num:ppo.toy.ratio}}、$A = {{num:grpo.adv1}}$ 时 | {{num:grpo.step.pos.min}} | $\min(\rho A, \operatorname{clip}(\rho)A)$；被裁剪 |
| 比值 {{num:ppo.toy.ratio}}、$A = {{num:grpo.adv2}}$ 时 | {{num:grpo.step.neg.min}} | 未裁剪 |
| 比值 {{num:ppo.toy.low.ratio}} 时 | {{num:grpo.step.low.pos.min}} / {{num:grpo.step.low.neg.min}} | 信任区另一侧 |
| C-11M 三份 fp32 拷贝 | {{num:grpo.three.bytes}} 字节（{{num:grpo.three.mib}} MiB） | 策略、参考、奖励模型；单份 {{num:ppo.copy.bytes}} 字节 |
| 两份 fp32 拷贝 | {{num:dpo.two.bytes}} 字节（{{num:dpo.two.mib}} MiB） | 策略与冻结参考；第 33 章四份 {{num:ppo.four.mib}} MiB |
| TinyLLM 里的 GRPO 代码 | 没有——没有 rollout、没有评论家、没有检查器、没有奖励模型 | `tinyllm/`、`configs/`、`tests/`；`TinyLLM-plan` PLAN §6 |
| 文献 | Shao 等（2024）；DeepSeek-R1（2025）；Schulman 等（2017）；Rafailov 等（2023） | 正文引用；未引用其中数字 |
