<!--
status: draft
kind: measured
evidence: reports/2026-12-24-sft-d26m-2b-100k.md; reports/2026-12-25-recipeK-rm.md; reports/2026-12-25-recipeB-dpo.md; reports/2026-12-25-recipeC-grpo.md; reports/2026-12-26-recipeL-l2.md; reports/2026-12-27-sft-c11m-100k-lora.md; experiments/E11_pipeline_ledger.py; TinyLLM-plan PLAN §13、§15、§16
-->

# 40 · 后训练流水线：从数据到产物

## 问题

如果把 TinyLLM 的整条后训练从原始故事复现到最后的检查点，什么按什么顺序跑，每一步又留下什么？

前面几章各讲了一件东西：模板、掩码、监督微调的损失、奖励模型、PPO、DPO、GRPO、后训练地图、失败模式。跟着读完的读者能说清每台机器，却不一定见过整个车间。这一章就是车间：三条数据线、一个起点、四条臂与一道闸门、每条臂写下的文件，以及把它们串起来的命令。这里没有新的测量；每个数字都指回报告与实验 E11。

## 先建立直觉

把仓库的后训练想成一座小工厂：三条进料线、一个中枢站、四台机器。

进料线就是那三个 builder。`scripts/build_sft_data.py` 把故事行渲染成一轮的 `User: / Assistant:` 对；`scripts/build_pref_data.py` 把这些故事改坏成偏好对；`scripts/build_rl_data.py` 把同样的主语变成带程序化检查的约束提示。三个都是确定性的，三个都把计数与文件哈希记进 `data/manifest.json`，三个都守着同一条行切分：训练行从 20,000 起，保留行 5,000–9,999 变成评估数据（held-out 的对与提示），从不做训练来源。

其中有两条进料线建过两次。SFT builder 先造出二万对给 C-11M 与 D-26M 跑；后来按同一套规则又造出十万对，给验收冲刺与 LoRA 跑。偏好对也从二万对起步，奖励模型需要更难的族时扩到 {{num:p3.data.train}} 对。扩容是追加式的，从不覆盖：每次构建写新文件，manifest 两个块都留，旧的 dev 与 held-out 文件逐字节不动，轮次之间才可比。约束提示只造了一次——训练 4,800 题、dev 400 题、held-out 800 题——因为瓶颈在检查器，不在数量。

中枢站是检查点 S2：D-26M 模型跑完二十亿预训练词元，再在十万对上做一轮监督微调。每条臂都从它的权重出发；每条偏好臂还要拿它的一份冻结副本当参考，不许离得太远。

从 S2 开始，线分岔。三台机器并排跑。奖励模型从偏好对里学一个打分器。DPO 把同一批对直接拟合进策略。GRPO 对每条约束提示采一组回答，让程序来判。第四台机器 PPO 站在奖励模型后面：它牵着 KL 缰绳去爬那个打分器的分数，而且要等奖励模型先过自己那条线才启动。LoRA 不是这条线上的机器，而是监督微调站上的一扇侧门：不训整个模型，只训两个小矩阵。

这个顺序不是偏好。监督微调排第一，因为它是唯一教回合格式的阶段，后面三条臂都站在这个格式上：基础模型用模板问它时很少肯收尾，一组采样全是失败，优势就全是零。偏好层排第二，因为它要的对得先被模板弄得可比。可验证层排第三，因为它的奖励是程序，只有模型能写完一个回答之后才谈得上。PPO 原则上能爬任何标量信号，正因为如此它才被闸门锁住：它的奖励是学出来的打分器，一个连自己 held-out 都过不了的打分器，只会教策略去模仿它的错。

这也说明为什么第 36 章把三层叠成一张地图，而这一章把它们摆成一条产线：地图讲依赖，产线讲命令、文件与闸门。

每台机器都有两块表。第一块是它自己的目标——准确率、隐式准确率、约束通过率、奖励。第二块是大家共用的：由 SFT held-out 对损失、故事 val bpb、十二项检查清单与输出长度组成的保留护栏。目标过了、护栏没过不算过；PPO 的循环运行期间还有一道硬停护栏盯着它。图 40-1 画的正是这个车间。

每条臂自己的目标也有一条开跑之前就冻住的线。奖励模型的 held-out 成对准确率要到 {{num:p3.rm.bar}}，并且比最强的非学习基线至少高 0.05；DPO 要过隐式准确率线与两条保留损失；GRPO 要让至少两个约束族提升十个百分点以上、且没有族掉下来；闸门后的 PPO 根本没有优胜线——它只要把损失压在硬停线之下（保留上限是 {{num:p3.ret.loss.limit}}，硬停设在基线的 1.10 倍）。共用的护栏是它们相遇的地方：SFT held-out 对损失不超过 S2 基线的 1.05 倍、故事 val bpb 不超过 {{num:p3.ret.bpb.limit}}、十二项检查清单 12/12、平均回答长度不超过基线的 1.10 倍。目标过了而护栏不过，记成验收线未过——第三阶段的第一轮就是这么收场的。

<figure>
{{#include ../../../figures/40-1-post-training-pipeline.zh.svg}}
</figure>

图 40-1 · TinyLLM 的后训练流水线——三个数据构建、一个监督微调起点（S2）、三条并行臂加闸门后的 PPO，以及共用的保留护栏；示意图——实测值见第 39、40 章与实验 E11

## 公式

一行就写出每条臂是什么：

$$ \theta_a = \operatorname{Fit}\big(\theta_{S2}, D_a, L_a\big) \quad \text{for } a \in \text{RM, DPO, GRPO, PPO} \qquad \text{PPO runs only if } \operatorname{Acc}_{\text{RM}} \ge \text{bar} $$

逐个符号读。$\theta_{S2}$ 是那一个监督微调检查点；$D_a$ 是这条臂的数据文件（RM 与 DPO 用偏好对，GRPO 与 PPO 用约束提示）；$L_a$ 是它的目标（Bradley–Terry、DPO 损失、组内归一化优势、带 KL 惩罚的裁剪替代目标）；$\operatorname{Acc}_{\text{RM}}$ 是奖励模型的 held-out 成对准确率，bar 是它的预注册门槛。翻成一句话：一个起点、三条并行臂、一条带闸门的臂。这也解释了各臂的内存账为什么不同：监督微调留一份 C-11M 大小的拷贝，DPO 两份（策略与冻结参考），GRPO 配学出来的奖励是三份、配检查器是两份，PPO 四份——{{num:ppo.four.mib}} MiB，而一份 fp32 拷贝是 {{num:ppo.copy.mib}} MiB。

把约束提示的数算一遍。四个族——subject、two_subjects、target_word、three_sentences——每族给训练贡献 {{num:rlvr.per.train}} 题、给 dev 贡献 {{num:rlvr.per.dev}} 题、给 held-out 贡献 {{num:rlvr.per.heldout}} 题。乘开来：$4 \times {{num:rlvr.per.train}} = {{num:rlvr.train}}$ 题训练、$4 \times {{num:rlvr.per.dev}} = {{num:rlvr.dev}}$ 题 dev、$4 \times {{num:rlvr.per.heldout}} = {{num:rlvr.heldout}}$ 题 held-out。builder 从三份 SFT 文件派生出这三份，所以 held-out 提示与 held-out 对落在同一批保留行上；dev 给网格读，held-out 只读一次。LoRA 侧门的账是另一个数：{{num:lora.c11m.params}} 个可训练参数，占基础模型的 {{num:lora.c11m.share}}%，写出来是一个 {{num:lora.run.adapter_bytes}} 字节的适配器，而不是检查点。

闸门也在纸上留痕。每条线都先写进计划再跑代码；每一轮只用 dev 选候选，对被选中的臂只读一次 held-out，把失败记成失败而不是挪线。这条纪律在四条臂自己的历史里看得见：奖励模型是在五万对的构建之后才过线的，那个构建里的 J2 模型准确率过了、检查清单却挂了；第一次 PPO 在闸门打开后到第 {{num:p3.ppo.step}} 步就崩，被护栏硬停；稳定化后的 L2 完成了协议，家族之间有升有降；随后的奖励混合实验 Recipe M 没过严格质量线，PPO 质量这条线就此关闭。这条流水线既是五个命令，也是这一串记录。

## 在 TinyLLM 里看哪里

整条流水线是五条命令加一把文件。这张表给的是顺序，不是命令索引；每个参数的细节在附录 C。

| 阶段 | 命令 | 数据或配置 | 产物 | 报告 |
|---|---|---|---|---|
| 构建数据 | `python scripts/build_sft_data.py`、`build_pref_data.py`、`build_rl_data.py` | `data/processed/*.jsonl`、`data/manifest.json` | 对、提示与 sha256 | 第二阶段 / 第三阶段数据块 |
| 监督微调 | `python -m tinyllm.sft --config configs/sft-c11m.yaml --init-from runs/archive/c11m-v0.1.pt --checklist configs/sft-checklist.yaml` | `sft_train*.jsonl` | `ckpt.pt`（S2） | `reports/2026-12-24-sft-d26m-2b-100k.md` |
| 奖励模型 | `python -m tinyllm.reward --config configs/recipeK-rm-k4.yaml` | `pref_train*.jsonl` | `ckpt.pt`（reward） | `reports/2026-12-25-recipeK-rm.md` |
| DPO | `python -m tinyllm.dpo --config configs/recipeB-dpo-d3.yaml` | `pref_train.jsonl` | `ckpt.pt` | `reports/2026-12-25-recipeB-dpo.md` |
| GRPO | `python -m tinyllm.grpo --config configs/recipeC-grpo-cg2.yaml` | `rlvr_train.jsonl` | `ckpt.pt` | `reports/2026-12-25-recipeC-grpo.md` |
| PPO | `python -m tinyllm.ppo --config configs/recipeL-ppo-l2.yaml` | `rlvr_train.jsonl` + 冻结 RM + S2 | `ckpt.pt` 加 `value_head.pt` | `reports/2026-12-26-recipeL-l2.md` |
| LoRA | `python -m tinyllm.sft --config configs/sft-c11m-100k-lora.yaml` | `sft_train_100k.jsonl` | `adapter.pt` | `reports/2026-12-27-sft-c11m-100k-lora.md` |

一次运行把东西写进 `runs/<日期>-<名字>/`：检查点 `ckpt.pt`、配置副本、`log.jsonl`、`metrics.json` 与 `run.log`；PPO 另加 `value_head.pt`，LoRA 那次则写 `adapter.pt` 代替检查点。书里引用的结论来自入库的 `reports/`，运行目录不入库。检查点是自描述的——配置、配置哈希、步数、种子、清单 sha256 与分词器 sha256——加载器先用 `ckpt["config"]` 建模型、再核对分词器哈希。除了适配器，每个 `ckpt.pt` 都装着它名下那个模型的完整权重；奖励模型的检查点是完整骨干加一个 {{num:rm.head.params}} 个参数的标量头，角色是打分器，不是策略。表外围的选型与放行机器是 `scripts/select_recipe*.py`、检查清单探针与 `scripts/verify.sh`。

这些 builder 不训练也能验。`scripts/build_sft_data.py`、`scripts/build_pref_data.py` 与 `scripts/build_rl_data.py` 都接受检查模式，重新哈希它们的文件、重读每一个行号；`data/manifest.json` 记录模板版本与 sha256、builder sha256、约束提示的检查器 sha256、每个文件的计数与行区间。配置名跟着各自的臂——`recipeK-rm-k4.yaml`、`recipeB-dpo-d3.yaml`、`recipeC-grpo-cg2.yaml`、`recipeL-ppo-l2.yaml`——那些选中的名字背后各有一份网格报告、一个选型脚本、一次探针。因为检查点自带配置哈希、分词器哈希与清单哈希，用另一份模板或另一份切分训出来的文件在加载时就被拒绝，而不是悄悄给出另一个数。

报告也不只是散文。每份报告的开头是同一套页眉——设备、dtype、torch、配置哈希、清单 sha256、分词器 sha256、起点检查点的 sha256、数据文件的 sha256、模板 sha256，用到检查器时再加检查器的 sha256——书里印的每个数字都留一条指向那份文件的记录。所以 `reports/` 才是这条流水线的账本：没写进去、没被哈希的结果不算书的一部分，哪怕 `runs/` 里躺着它的检查点。

防漂移的手段按层不同。监督微调锚住在 `tinyllm/anchor.py`：解冻主干的奖励模型与 GRPO 跑法用它每一批混回一点监督微调数据，把模型往起点拉住；PPO 不用锚，用的是 KL 缰绳与每十步一次的护栏（`guard_interval`），一旦 KL 均值或保留损失越限就硬停。两条路都写在配置里，默认值就是预注册的那条臂。

三份 held-out 各管一件事：SFT 的 {{num:sft.data.heldout_pairs}} 对量监督微调目标在没见过的故事上是否泛化；偏好集的 {{num:p3.data.heldout}} 对量奖励模型与 DPO 的成对判别；RLVR 的 {{num:rlvr.heldout}} 题量 GRPO 与 PPO 在四族约束上的通过率。它们与 dev（{{num:sft.data.dev_pairs}} / {{num:p3.data.dev}} / {{num:rlvr.dev}}）的分工是这条流水线能被比较的前提，也是第 13、27 章那条切分规则在后训练里的延续。

每种数据形状的一行真实样本——预训练文本、窗口、SFT 对、偏好对、RLVR 提示——逐字印在附录 I。

## 动手环节

从记录的计数重新算这本账——不加载权重、不训练：

```
python3 experiments/E11_pipeline_ledger.py
```

它打印：

```
Post-training pipeline ledger
rlvr: 4 families x 1,200 = 4,800 train; x 100 = 400 dev; x 200 = 800 held-out
rlvr sources: sft_train_100k -> train, sft_dev_100k -> dev, sft_heldout_100k -> held-out (reserved rows 5,000-9,999)
sft: 20,000 and 100,000 train pairs; 4,812 held-out pairs from reserved rows
pref: 20,000 -> 50,000 train pairs; dev 1,000; held-out 2,000
one S2 -> RM 0.9840 | DPO 0.9850 | GRPO +0.305 +0.650 +0.555 +0.000 | PPO L2 0.3138 vs 0.2988 | LoRA 1.0561
products: RM ckpt (scorer), DPO/GRPO/PPO ckpt (full policy), PPO value_head, LoRA adapter 605,523 bytes = 0.58 MiB
checks: 4*1200=4800, 4*100=400, 4*200=800; adapter 0.58 MiB
```

E11 断言四个族乘出来的三个积，把适配器的大小换算成 MiB，并列出每条臂留下的产物；它读的那些数收在 `facts/experiments/E11.md`。想直接看这座工厂转起来，TinyLLM 里的 `bash scripts/verify.sh` 会跑 lint、测试套件与二十步确定性冒烟——护着各条臂的是同一道门。

把这个账本当反例用：心里改掉四个计数里的一个——比如假设只有三个族——印出来的总数就对不上 manifest；E11 的断言在那里，就是为了让一个错的计数大声失败，而不是漏进某一章。

输出里的每一行都能在 E11.md 的输入表里找到对应行；哪天 manifest 里的计数变了，这一章与第 39 章会先坏在 `check-numbers` 上。

## 常见误解

**误解一：“这条流水线是一条链：监督微调，然后奖励模型，然后 DPO，然后 GRPO，然后 PPO。”** 只有 PPO 在等另一条臂。DPO 与 GRPO 读自己的数据，从同一个 S2 出发；它们的结果各自对自己的验收线，不交给下一步。书里画的形状是数据 → S2 → 三条并行臂，PPO 挂在奖励模型下面。一条串行链还会让人以为 DPO 的结果是 GRPO 的起点，其实它们读的是两批不同的数据。

**误解二：“每条臂的检查点都是一小片补丁，奖励模型的检查点不过是另一个会说话的模型。”** 除了 LoRA 的适配器，每个检查点都是完整权重，自己就是那个模型，加载器旁边不需要再放预训练文件或监督微调文件。奖励模型存的是打分器——完整骨干加标量头——PPO 存的是策略，外加一个推理永远不会加载的价值头文件。想知道一个文件到底是什么，去读 `ckpt.pt` 里的 `config` 与哈希，而不是猜它的文件名。

**误解三：“held-out 就是验证集，拿来调参也一样。”** dev 是从训练行里挖出来给网格用的；held-out 的对与提示来自保留行 5,000–9,999，从不做训练数据，而且在网格结束之后只读一次。正是这道分隔，才让选中臂的那个数有意义。拿 held-out 选参，选出来的数只会告诉你哪一次挑得好，不会告诉你模型好。

### 自测

1. 哪些臂直接从 S2 出发，哪条臂要等闸门？它开跑之前必须有什么东西过线？
2. 说出 RM、DPO 与 PPO 各自的产物文件。哪些推理时需要基础检查点，哪一个不需要？
3. 在约束提示数据里，每个族在三个切分中各贡献多少题，held-out 切分来自哪里？
4. 一次运行除了权重还在 `runs/<日期>-<名字>/` 里留下什么，书里引用的数又来自哪里？
5. 同事说“先跑奖励模型，再 DPO，再 GRPO，再 PPO”。这个顺序错在哪里？

## 本章用到的证据

| 量 | 取值 | 来源 |
|---|---|---|
| SFT 训练对（二万 / 十万两次构建） | {{num:sft.data.pairs20k}} / {{num:sft.data.pairs100k}} | E7.md |
| SFT held-out 对 | {{num:sft.data.heldout_pairs}} | E7.md |
| S2 held-out 对损失 | {{num:sft.s2.heldout}} | `reports/2026-12-24-sft-d26m-2b-100k.md` |
| RLVR 每族题数（训练 / dev / held-out） | {{num:rlvr.per.train}} / {{num:rlvr.per.dev}} / {{num:rlvr.per.heldout}} | E11.md |
| RLVR 总题数（训练 / dev / held-out） | {{num:rlvr.train}} / {{num:rlvr.dev}} / {{num:rlvr.heldout}} | E11.md |
| 偏好对（五万构建）/ dev / held-out | {{num:p3.data.train}} / {{num:p3.data.dev}} / {{num:p3.data.heldout}} | E11.md |
| RM K4 held-out 准确率 / 验收线 | {{num:p3.rm.acc}} / {{num:p3.rm.bar}} | E9.md |
| DPO D3 隐式准确率 | {{num:p3.dpo.acc}} | E9.md |
| GRPO CG2 家族增量 | {{num:p3.grpo.delta.subject}} / {{num:p3.grpo.delta.two}} / {{num:p3.grpo.delta.target}} / {{num:p3.grpo.delta.three}} | E9.md |
| PPO L2 held-out RLVR 总体 / S2 | {{num:p3.l2.overall}} / {{num:p3.l2.s2}} | E9.md |
| LoRA held-out 对损失 / 适配器字节 / 可训练参数 | {{num:lora.run.heldout}} / {{num:lora.run.adapter_bytes}} / {{num:lora.c11m.params}} | E10.md |
| 一份 fp32 拷贝 / PPO 四份 | {{num:ppo.copy.mib}} MiB / {{num:ppo.four.mib}} MiB | 第 33 章手算 |
| 奖励模型的头参数 | {{num:rm.head.params}} | 第 32 章手算 |
| TinyLLM 的后训练代码 | `tinyllm/{sft,reward,dpo,grpo,ppo,verify,lora}.py`、`scripts/build_*_data.py`、`configs/recipe*.yaml` | `reports/2026-12-2*`；E9–E11 |
