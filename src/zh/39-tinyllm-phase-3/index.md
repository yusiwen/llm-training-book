<!--
status: draft
kind: measured
evidence: reports/2026-12-25-pref-50k-data.md; reports/2026-12-25-recipeC-rm.md; reports/2026-12-25-recipeF-rm.md; reports/2026-12-25-recipeJ-rm.md; reports/2026-12-25-recipeK-rm.md; reports/2026-12-25-recipeB-dpo.md; reports/2026-12-25-recipeC-grpo.md; reports/2026-12-25-recipeK-ppo.md; reports/2026-12-25-recipeL-l0.md; reports/2026-12-26-recipeL-l1.md; reports/2026-12-26-recipeL-l2.md; experiments/E9_phase3_results.py; TinyLLM-plan PLAN §15.4, §15.23-§15.26
-->

# 39 · TinyLLM 第三阶段：偏好与强化学习——造了什么，量到了什么

## 问题

TinyLLM 的第三阶段在监督微调之外加了什么，四条臂里哪些真的过了预注册验收线？

监督微调让 S2 检查点学会了对话模板，却没有奖励模型、没有给两个回答排序的办法，也没有让策略去爬一个分数的优化器。第三阶段在同一个 S2 检查点上加了四条臂：奖励模型（RM）、直接偏好优化（DPO）、带程序验证器的组相对策略优化（GRPO），以及带 KL 缰绳的 PPO。四条臂里有三条在第一次完整评估时就同时过了准确率目标和保持护栏；PPO 没有，它先触发了硬停，随后一轮预注册的稳定化方案在没有硬停的情况下完成了协议，但收益很小且有好有坏。本章记录整场战役：数据构建、选中臂、验收线、失败，以及每个结论背后的数字。

## 先建立直觉

把 SFT 模型想成一台已经校准好的机器。第三阶段是四种使用这台机器、又尽量不把它弄坏的办法。

第一种是请一位**裁判**：把同一个提示的两个回答摆在一起，问哪个更好，再拟合一个分数。分数查询便宜，PPO 可以让机器去追它。第二种是跳过裁判：把偏好对直接拟合进机器自己的似然里，让策略本身变成奖励模型。第三种是让**程序**当裁判：如果答案能被程序检查，就对同一个提示生成一组回答，把每个回答的优势和它的同组兄弟比较并归一化。第四种是 **PPO**：保留一份冻结的参考副本，让策略生成新回答，并对偏离参考的每一步扣 KL 惩罚。

每条臂都要证明两件事：它得把目标指标推上去，又不能把 SFT 模型已经学会的语言弄坏。目标是指标本身的 held-out 准确率或约束通过率；护栏是 12 项 checklist、两个长度比、故事 val bpb 和 held-out 对损失。图 39-1 画出四条臂以及每条臂读取的数据。

<figure>
{{#include ../../../figures/39-1-phase-3-arms.zh.svg}}
</figure>

图 39-1 · 第三阶段的四条臂——越过监督微调的四种走法，每张卡片写明数据、目标与记录的结果；示意图，实测值以标记形式写在本章

## 公式

第 32 章的成对损失说的是：奖励模型把一个偏好对排对时，它的分数差为正。第三阶段报告的分数是这个判别在 held-out 对上取平均，恰好打平算半个胜：

$$ A = \frac{1}{N}\sum_{i=1}^{N} \left( \mathbf{1}[r(x_i, y_{i,+]}) > r(x_i, y_{i,-})] + \frac{1}{2}\mathbf{1}[r(x_i, y_{i,+}) = r(x_i, y_{i,-})] \right) $$

用手算核对选中的奖励模型。它在 {{num:p3.rm.pairs}} 个 held-out 对上有 {{num:p3.rm.wins}} 个胜和 {{num:p3.rm.ties}} 个平，所以分子是 {{num:p3.rm.wins}} + 1 = {{num:p3.rm.wins_plus}}，准确率是 {{num:p3.rm.wins_plus}} / {{num:p3.rm.pairs}} = {{num:p3.rm.acc}}。最好的非学习基线是 S2 模型自己的平均负对数似然，{{num:p3.rm.baseline}}；验收线要求至少高出半个点：{{num:p3.rm.baseline}} + 0.05 = {{num:p3.rm.bar}}。选中的奖励模型高出这条线 {{num:p3.rm.margin}}。算术很小，重要的是验收线在运行之前就已经写好，而且每一轮 RM 都读同一个 held-out 文件。

保持护栏是第二条轴。一条臂要算安全，SFT held-out 对损失必须不超过 {{num:p3.ret.loss.limit}}，故事 val bpb 不超过 {{num:p3.ret.bpb.limit}}，12 项 checklist 必须通过 {{num:p3.rm.checklist}}，两个长度比都不能超过 1.10×。准确率高但护栏崩了不算过线；第 37 章解释为什么护栏不是可选项。

这里有两个推论。第一，各轮准确率之所以能比较，是因为那 {{num:p3.data.heldout}} 个保留行始终没变，变的只是训练对数量。第二，保持是用 SFT 的尺子量而不是用偏好对量：checklist 抓分布外的指令，长度比抓啰嗦和重复，对损失抓一般性遗忘。一个模型可以在偏好对上分清每一个 corruption 家族，却仍然不会照一句普通指令回答；50k 的 J2 与 K4 修复之间发生的正是这件事。

## 在 TinyLLM 里看哪里

核心模块现在都在。tinyllm/verify.py 是程序化的约束检查器；tinyllm/reward.py 有成对奖励模型、SFT 锚和报告写出器；tinyllm/dpo.py、tinyllm/grpo.py 与 tinyllm/ppo.py 是三个策略优化器。共享的阶段配置来自 tinyllm/sft.py（模板、掩码和对评估）与 tinyllm/anchor.py（让解冻主干留在 SFT 附近的回放锚）。

数据侧在 scripts/build_pref_data.py 和 scripts/build_pref_data_v2.py（偏好对，包括扩大的 50k 构建）以及 scripts/build_rl_data.py（RLVR 提示与约束检查）。data/manifest.json 记录了两个偏好块（pref 与 pref_50k）和 rlvr 块的哈希；configs/recipe*-rm-*.yaml、recipe*-dpo-*.yaml、recipe*-grpo-*.yaml 和 recipe*-ppo-*.yaml 保存每条臂的预注册设置。本章背后的报告是 reports/2026-12-25-recipeK-rm.md（奖励模型）、reports/2026-12-25-recipeB-dpo.md（DPO）、reports/2026-12-25-recipeC-grpo.md（GRPO）、reports/2026-12-25-recipeK-ppo.md 与 reports/2026-12-26-recipeL-l2.md（PPO）。

关键的设计选择是闸门顺序：奖励模型必须先过自己的线，PPO 才能用它，不能让 PPO 掩盖失败的 RM。DPO 与 GRPO 各有自己的验收线和保持护栏。每次 dev 网格只读 dev；选中的检查点只读一次 held-out。后来的轮次把失败如实记成负面结果，而不是去改验收线。

50k 偏好数据的构建刻意做成追加式。它从第 20,000 行起的语料里采样候选，写出新的 {{num:p3.data.train}} 对训练文件和匹配的 dev 文件，原来的 20k 训练集、1k dev 和 2,000 对 held-out 文件逐字节不动；manifest 在新的 pref_50k 块旁边保留旧的 pref 块。困难族（swap_last_two 与 wrong_story）从新配方的五分之二变成一半，正是这个杠杆把 held-out 奖励模型准确率从 20k 平台大约 {{num:p3.rm.f4.held}} 推到 50k J2 的 {{num:p3.rm.j2.acc}}。教训不是「数据永远越多越好」——同一个 J2 模型挂了保持——而是数据配比决定了在保持权衡开始之前有多少准确率可用。

RLVR 提示也分三份，由同一个 builder 从三份 SFT 文件派生：`rlvr_train` 从 `sft_train_100k`、`rlvr_dev` 从 `sft_dev_100k`、`rlvr_heldout` 从 `sft_heldout_100k`，所以 held-out 仍来自保留行 5,000–9,999；四族（subject、two_subjects、target_word、three_sentences）每族 {{num:rlvr.per.train}} / {{num:rlvr.per.dev}} / {{num:rlvr.per.heldout}} 题，合计 {{num:rlvr.train}} / {{num:rlvr.dev}} / {{num:rlvr.heldout}} 题。dev 只给网格选参，held-out 在最后只读一次；实验 E11 把这些数字连同产物账一起复算。

**产物与文件。** 每条臂训练完都在自己的 `runs/<日期>-<名字>/` 下写一个 `ckpt.pt`，同目录还有 `config.yaml`、`log.jsonl`、`metrics.json` 与 `run.log`；书里引用的结论只认入库的 `reports/*.md`。检查点是自描述的：配置、配置哈希、步数、种子、清单哈希与分词器哈希都在里面，加载时先用 `ckpt["config"]` 建模型，再核对分词器 sha256。

| 阶段 | 产物文件 | 里面是什么 | 谁来用 |
|---|---|---|---|
| 监督微调 | `runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt` | 全参 Llama 的 `model_state_dict`，加配置、哈希、步数、种子与优化器状态 | 四条臂共同的起点与冻结参考 |
| 奖励模型 | `ckpt.pt`（`kind: "reward"`） | S2 骨干加一个标量头；打分器，不是能对话的策略 | PPO 的冻结奖励 |
| DPO / GRPO | 各自的 `ckpt.pt` | 全参 Llama；各自就是一个模型，推理不再需要基座 | 各自的候选终态 |
| PPO | `ckpt.pt` 加 `value_head.pt` | 策略的全参权重，加一个单独存的价值头；参考与奖励模型是外部冻结检查点 | 候选终态 |
| LoRA | `adapter.pt` | 两矩阵增量 {{num:lora.run.adapter_bytes}} 字节，附基础模型、分词器与清单哈希 | 挂在冻结的 C-11M 上 |

除 LoRA 的适配器外，每个 `ckpt.pt` 都是**完整权重**：它从 S2 出发一路更新下来，本身就是那个模型，推理时不再需要预训练或 SFT 的检查点。奖励模型的检查点也含完整骨干，只是头是一个 {{num:rm.head.params}} 个参数的标量头，角色是打分器，不是策略。PPO 另写一个 `value_head.pt`（评论家的价值头，推理用不上）；参考模型与奖励模型从不复制进它的产物。

## 动手环节

运行本书的第三阶段实验。它不加载权重、不训练，只从记录的数值重新算选中臂的检查：

```
python3 experiments/E9_phase3_results.py
```

输出：

```
Phase 3 selected-arm checks
RM: held-out 0.9840 vs bar 0.9735 -> margin +0.0105 (met)
RM retention: pair 0.956691, bpb 0.402258, checklist 12/12, length 1.0417x / 0.9718x (met)
DPO: implicit 0.9850, pair 0.9684, bpb 0.405064, checklist 12/12 (met)
GRPO: families improved 3; deltas +0.305 +0.650 +0.555 +0.000; pair 0.9707, bpb 0.405310 (met)
PPO K4: hard stop step 149; sft loss 8.1299 = 7.8x limit; checklist 0/12
L2: held-out RLVR 0.3138 vs S2 0.2988 -> +0.0150; retention loss 0.960119, bpb 0.400589, checklist 12/12
L2 families: subject +0.2150, two_subjects -0.1750, target_word +0.0200, three_sentences +0.0000
```

这些数字背后是一条更长的路。第一次奖励模型冻结 S2 主干、只训练标量头，在 held-out 对上只到 {{num:p3.rm.h2.held}}，离验收线很远。解冻最后八个 block 并加 SFT 锚之后，20,000 个偏好对上的最好 held-out 是 {{num:p3.rm.f4.held}}，仍然不够。50k 构建把偏好集从 20,000 扩到 {{num:p3.data.train}} 对，其中 shuffle {{num:p3.data.shuffle}}、swap {{num:p3.data.swap}}、wrong_story {{num:p3.data.wrong}}、truncated {{num:p3.data.trunc}}，同时保留一份新的 {{num:p3.data.dev}} 对 dev 集和原来的 {{num:p3.data.heldout}} 对 held-out 集。

选中的 J2 模型把 held-out 准确率推到 {{num:p3.rm.j2.acc}}，但 checklist 掉到 {{num:p3.rm.j2.checklist}}，checklist 长度比升到 {{num:p3.rm.j2.len}}×，保持护栏失败。最后的 K4 配方沿用 50k 数据，把 SFT 锚提高到 0.55 并跑满三轮，得到 {{num:p3.rm.acc}}，四个族分别是 {{num:p3.rm.fam.shuffle}} / {{num:p3.rm.fam.swap}} / {{num:p3.rm.fam.trunc}} / {{num:p3.rm.fam.wrong}}；保持侧的对损失是 {{num:p3.rm.loss}}，val bpb 是 {{num:p3.rm.bpb}}，checklist {{num:p3.rm.checklist}}，两个长度比 {{num:p3.rm.len}}× 与 {{num:p3.rm.len16}}×。这是奖励模型第一次完整过线。

DPO 不需要单独训练打分器。选中的 D3 运行达到隐式准确率 {{num:p3.dpo.acc}}，held-out 对损失 {{num:p3.dpo.loss}}，val bpb {{num:p3.dpo.bpb}}，checklist {{num:p3.dpo.checklist}}，两个长度比 {{num:p3.dpo.len.check}}× 与 {{num:p3.dpo.len.held}}×，预注册检查全部通过。DPO 是偏好臂里最省推理的，因为偏好对本身就是损失；它也最清楚地说明保持的代价：SFT 对损失比 S2 高，是护栏把涨幅压住。

GRPO 是可验证的一条臂，而且它对「可验证」很谨慎：TinyStories 语料没有算术真值，检查器验证的是四类约束满足，不是真值。选中的 CG2 让 {{num:p3.grpo.families}} 个族提升至少 0.10：subject 从 {{num:p3.grpo.subject.base}} 到 {{num:p3.grpo.subject.after}}（{{num:p3.grpo.delta.subject}}），two_subjects 从 {{num:p3.grpo.two.base}} 到 {{num:p3.grpo.two.after}}（{{num:p3.grpo.delta.two}}），target_word 从 {{num:p3.grpo.target.base}} 到 {{num:p3.grpo.target.after}}（{{num:p3.grpo.delta.target}}）。第四族 three_sentences 停在 {{num:p3.grpo.three}}：一个组里没有信号的硬格式族，不会因为组内归一化就自动被解决。保持侧也过线：对损失 {{num:p3.grpo.loss}}，val bpb {{num:p3.grpo.bpb}}，checklist 12/12。

PPO 先输了一次。用 K4 奖励检查点在 RLVR 提示上训练时，策略在第 {{num:p3.ppo.step}} 步触发硬停：SFT held-out 对损失 {{num:p3.ppo.loss}}（是上限的 {{num:p3.ppo.excess}} 倍），val bpb {{num:p3.ppo.bpb}}，checklist {{num:p3.ppo.checklist}}。奖励分数从 {{num:p3.ppo.rm.first}} 掉到 {{num:p3.ppo.rm.last}}，true verifier 通过率从 {{num:p3.ppo.true.first}} 掉到 {{num:p3.ppo.true.last}}，KL 均值从 {{num:p3.ppo.kl.first}} 升到 {{num:p3.ppo.kl.last}}，输出长度打到 {{num:p3.ppo.tok.last}} 的截断上限。L0 诊断在 {{num:p3.l0.n}} 条 dev 提示上发现奖励模型并不是简单地反着打分：Spearman(RM, pass) 是 {{num:p3.l0.sp.pass}}，通过样本的平均 RM 分数是 {{num:p3.l0.rm.pass}}，失败样本是 {{num:p3.l0.rm.fail}}，整体通过率 {{num:p3.l0.pass}}，长度相关是 {{num:p3.l0.sp.len}}。那是优化崩塌，不是打分器反向。

加了优势归一化、更小的学习率、更强的 KL 与每十步检查一次的护栏之后，健康探针恢复正常：L1a 的最近十步 true pass 是 {{num:p3.l1a.pass}}，L1b 是 {{num:p3.l1b.pass}}。随后的 300 步 L2 在没有硬停的情况下完成：SFT 对损失 {{num:p3.l2.loss}}，val bpb {{num:p3.l2.bpb}}，checklist {{num:p3.l2.checklist}}，两个长度比 {{num:p3.l2.len.check}}× 与 {{num:p3.l2.len.held}}×。在 RLVR held-out 的贪心检查里，总体从 S2 基线的 {{num:p3.l2.s2}} 变成 {{num:p3.l2.overall}}（{{num:p3.l2.delta}}），但各个族有升有降：subject 从 {{num:p3.l2.subj.s2}} 到 {{num:p3.l2.subj.ppo}}（{{num:p3.l2.delta.subj}}），two_subjects 从 {{num:p3.l2.two.s2}} 到 {{num:p3.l2.two.ppo}}（{{num:p3.l2.delta.two}}），target_word 从 {{num:p3.l2.target.s2}} 到 {{num:p3.l2.target.ppo}}（{{num:p3.l2.delta.target}}），three_sentences 停在 {{num:p3.l2.three}}（{{num:p3.l2.delta.three}}）。训练曲线也很温和：奖励分数 {{num:p3.l2.rm.first}} 到 {{num:p3.l2.rm.last}}，true pass 从 {{num:p3.l2.true.first}} 到 {{num:p3.l2.true.last}}，长度从 {{num:p3.l2.tok.first}} 到 {{num:p3.l2.tok.last}}，KL 从 {{num:p3.l2.kl.first}} 到 {{num:p3.l2.kl.last}}。

要把 L2 的「完成」和「优胜」分开读：硬停护栏没有触发、保持全过、协议完成，这些是预注册的运行条件；但它们不等于 PPO 比 SFT 更好，也不等于策略在每个族都提升。L2 的总体提升来自 subject 的上升，two_subjects 反而回退；训练中的 KL 始终很小（最后只有 {{num:p3.l2.kl.last}}），说明稳定化配方把更新压得很保守，策略只移动了一点点。这样的结果在书上应当写成「修好了崩塌机制，得到了一个可复现的完成协议，但没有证明 PPO 是更好的后训练方法」。另一个容易被忽略的细节是硬停前的训练日志：第一次 PPO 在第 49 步就已经出现奖励分数下降、true pass 归零、长度打满，硬停只是到第 149 步才按原先的间隔检查到它；把护栏检查加密到每十步，是 Recipe L 能尽早止损的关键工程改动。

50k 偏好数据则提供了一个正向的对照：同一套 26M 模型和同一套 SFT 起点，仅仅把训练对从 20k 扩到 50k 并提高困难族比例，held-out 奖励模型准确率就从 20k 平台大约 {{num:p3.rm.f4.held}} 跳到 {{num:p3.rm.j2.acc}}；但同一个 J2 模型的 checklist 与长度护栏挂了，说明数据规模能买到判别力，买不到生成侧的保持，后者要靠锚、checklist 探针和更保守的更新强度一起守住。两条教训合起来才是第三阶段真正的方法论结论：先把奖励与数据做对，再用护栏约束优化；离线指标过线只说明代理在它的测试分布上成立，不说明它可以被放心地拿去驱动策略。

L2 之后还有一轮预注册的后续实验（Recipe M，PLAN §16.2），问的是把程序验证器加进终端奖励能不能修好家族失衡。除奖励外每个 L2 稳定化设置都不变，奖励只改成 `0.1 * (1.0 * RM + 5.0 * verifier)`。300 步运行再次完成了协议：SFT 对损失 {{num:p3.recipeM.loss}}，val bpb {{num:p3.recipeM.bpb}}，checklist 12/12，长度护栏通过，墙钟 {{num:p3.recipeM.wall}} 秒，护栏未触发。held-out RLVR 贪心总体是 {{num:p3.recipeM.overall}}，对 S2 {{num:p3.recipeM.s2}}（{{num:p3.recipeM.delta}}，比 L2 的 {{num:p3.l2.overall}} 略高），但预注册的质量验收线三项都没过：总体增量低于 +0.05 这条线，最差家族增量 {{num:p3.recipeM.worst}} 低于 −0.05（two_subjects 增量 {{num:p3.recipeM.two}}），并且只有 {{num:p3.recipeM.improved}} 个家族提升至少 0.05（subject {{num:p3.recipeM.subject}}；target_word {{num:p3.recipeM.target}}；three_sentences {{num:p3.recipeM.three}}）。这个负面结果如实记录；验收线没有移动，PPO 质量这条线到此关闭，L2 仍是完成协议的 PPO 结果。

## 常见误解

**误解一——「奖励模型过了线，就可以安全地当 PPO 的奖励」。** K4 奖励模型在固定的偏好测试上同时过了准确率和保持，PPO 仍然在 RLVR 提示上不到五十步就崩了。held-out 成对准确率说的是某个分布里的偏好对；策略自己生成的回答离开这个分布，而奖励的尺度又是任意的。PPO 的硬停就是「好奖励模型会让 PPO 安全」这句话的反例。

**误解二——「稳定化后的 PPO 解决了对齐」。** L2 跑完 300 步、过了保持护栏、在 RLVR 贪心总体上也正增长，但增长靠 subject 上升，而 two_subjects 掉了 {{num:p3.l2.delta.two}}。PPO 没有预注册的优胜线，诚实的读法是「协议完成，质量有好有坏」，不是「PPO 在每个族都赢了基线」。

**误解三——「偏好数据更多，保持问题也会一起变好」。** 扩到 50k 把奖励模型的 held-out 准确率抬上去了，同一个模型却挂了 checklist 和长度护栏。准确率和生成质量朝相反方向走，直到加大 SFT 锚才稳住。checklist 探针必须在选参阶段跑，而不是在读完 held-out 之后才发现。

**误解四——「GRPO 提升了约束族，所以模型学会了真话」。** 三个族提升，第四族 three_sentences 仍然是零。检查器打分的是约束满足，不是事实真假；这个结果证明的是规则被满足，不是有用性或诚实。

**误解五——「准确率高了，12 项 checklist 只是形式」。** 50k 的 J2 奖励模型在 held-out 对上到了 {{num:p3.rm.j2.acc}}，却只通过 {{num:p3.rm.j2.checklist}} 项 checklist，并且 checklist 平均长度被拉到基线的 {{num:p3.rm.j2.len}}×。分布外提示不是从偏好分布里抽的；高分模型在这些提示上仍会退化成长篇故事。dev 网格里的 checklist 闸门，正是为了避免只在读完 held-out 之后才发现这个失败。

### 自测

1. 用胜场和平局数手算选中奖励模型的 held-out 准确率，说明为什么恰好打平算半个胜能复现 {{num:p3.rm.acc}}。
2. 50k 数据的 J2 奖励模型挂了哪两个保持数字？K4 改了什么，才在不低于验收线的情况下把它们修好？
3. 为什么 PPO 在第 {{num:p3.ppo.step}} 步触发硬停？L0 诊断排除了哪一种原因？
4. 300 步的 L2 运行在 RLVR held-out 各家族上改了什么？为什么它不能算优胜结论？
5. 一个模型在偏好测试上通过了 checklist；说出一件这件事不能保证的、它在一次 RL 更新之后的行为。

## 本章用到的证据

| 数量 | 数值 | 来源 |
|---|---|---|
| 50k RM 训练 / dev / held-out 对数 | {{num:p3.data.train}} / {{num:p3.data.dev}} / {{num:p3.data.heldout}} | `reports/2026-12-25-pref-50k-data.md` |
| 训练家族（shuffle / swap / wrong / truncated） | {{num:p3.data.shuffle}} / {{num:p3.data.swap}} / {{num:p3.data.wrong}} / {{num:p3.data.trunc}} | `reports/2026-12-25-pref-50k-data.md` |
| S2 平均 NLL 基线 / RM 验收线 | {{num:p3.rm.baseline}} / {{num:p3.rm.bar}} | `reports/2026-12-25-recipeK-rm.md` |
| K4 RM held-out 准确率 / 余量 | {{num:p3.rm.acc}} / {{num:p3.rm.margin}} | `reports/2026-12-25-recipeK-rm.md` |
| K4 RM 四族 | {{num:p3.rm.fam.shuffle}} / {{num:p3.rm.fam.swap}} / {{num:p3.rm.fam.trunc}} / {{num:p3.rm.fam.wrong}} | `reports/2026-12-25-recipeK-rm.md` |
| K4 保持对损失 / bpb | {{num:p3.rm.loss}} / {{num:p3.rm.bpb}} | `reports/2026-12-25-recipeK-rm.md` |
| K4 checklist / 长度比 | {{num:p3.rm.checklist}} / {{num:p3.rm.len}}× / {{num:p3.rm.len16}}× | `reports/2026-12-25-recipeK-rm.md` |
| 冻结 H2 held-out / 探针 CV / 20k 最好 | {{num:p3.rm.h2.held}} / {{num:p3.rm.probe.cv}} / {{num:p3.rm.f4.held}} | `reports/2026-12-25-recipeC-rm.md`、`-frozen-rm-probe.md`、`-recipeF-rm.md` |
| J2 50k 准确率 / checklist / 长度比 | {{num:p3.rm.j2.acc}} / {{num:p3.rm.j2.checklist}} / {{num:p3.rm.j2.len}}× | `reports/2026-12-25-recipeJ-rm.md` |
| DPO D3 隐式准确率 / 对损失 / bpb | {{num:p3.dpo.acc}} / {{num:p3.dpo.loss}} / {{num:p3.dpo.bpb}} | `reports/2026-12-25-recipeB-dpo.md` |
| DPO checklist / 长度比 | {{num:p3.dpo.checklist}} / {{num:p3.dpo.len.check}}× / {{num:p3.dpo.len.held}}× | `reports/2026-12-25-recipeB-dpo.md` |
| GRPO CG2 家族增量（subject/two/target/three） | {{num:p3.grpo.delta.subject}} / {{num:p3.grpo.delta.two}} / {{num:p3.grpo.delta.target}} / {{num:p3.grpo.delta.three}} | `reports/2026-12-25-recipeC-grpo.md` |
| GRPO 对损失 / bpb / checklist | {{num:p3.grpo.loss}} / {{num:p3.grpo.bpb}} / 12/12 | `reports/2026-12-25-recipeC-grpo.md` |
| PPO K4 硬停步 / 损失 / bpb / checklist | {{num:p3.ppo.step}} / {{num:p3.ppo.loss}} / {{num:p3.ppo.bpb}} / {{num:p3.ppo.checklist}} | `reports/2026-12-25-recipeK-ppo.md` |
| L0 Spearman(RM, pass) / Spearman(RM, 长度) | {{num:p3.l0.sp.pass}} / {{num:p3.l0.sp.len}} | `reports/2026-12-25-recipeL-l0.md` |
| L2 保持对损失 / bpb / checklist | {{num:p3.l2.loss}} / {{num:p3.l2.bpb}} / {{num:p3.l2.checklist}} | `runs/2026-12-26-recipeL-ppo-l2/metrics.json` |
| L2 held-out RLVR 总体 / S2 | {{num:p3.l2.overall}} / {{num:p3.l2.s2}} | `reports/2026-12-26-recipeL-l2.md` |
| Recipe M 协议：对损失 / bpb / 墙钟 | {{num:p3.recipeM.loss}} / {{num:p3.recipeM.bpb}} / {{num:p3.recipeM.wall}} s | `reports/2026-12-27-recipeM-ppo.md` |
| Recipe M held-out 总体 / S2 / 增量 | {{num:p3.recipeM.overall}} / {{num:p3.recipeM.s2}} / {{num:p3.recipeM.delta}} | `reports/2026-12-27-recipeM-ppo.md` |
| Recipe M 家族增量 / 提升家族数 | {{num:p3.recipeM.subject}} / {{num:p3.recipeM.two}} / {{num:p3.recipeM.target}} / {{num:p3.recipeM.three}}；{{num:p3.recipeM.improved}} | `reports/2026-12-27-recipeM-ppo.md` |
| E9 实验 | `experiments/E9_phase3_results.py` | 第三阶段报告输入汇总在 `facts/experiments/E9.md` |
