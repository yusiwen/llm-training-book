<!--
status: draft
kind: demo
evidence: PLAN.md §13.2 evidence floors; TinyLLM-plan PLAN §6, §13, §14; reports cited per chapter
-->

# 附录 G · 路线台账

## 问题

这本书里还有哪些章在等一次运行或一份报告——而在每一章能被叫作一次测量之前，TinyLLM 里必须先存在什么？

这个附录是全书九章 R 类章的台账。它不添加任何测量，也不跑任何训练。它写出约束路线章的闸门规则（G4），记下这一版里已经没有哪一章再挂 `kind: route` 徽章，点名计划里叫作 R 的九章，逐章印出今天的状态与仍缺的东西，并说明为什么 27、29、31 和 38 这四章在第二阶段产物与报告落地后变成了 `kind: measured`。其中第 30 章随着第四阶段 LoRA 实验臂（v0.17.0，E10）也成了 `kind: measured`；其余 33、35、36、37 等待的偏好与 RL 层已在第三阶段建成（v0.4.0–v0.16.0）并在第 39 章测量，它们仍挂 `kind: demo`，因为自身证据是手算或文献，现在指向第 39 章的实测。实验环节里的每条命令都是只读的；两个仓都在原地读。

## 先建立直觉

想象工人在工地大门口挂的那块插板。图纸上列着几十个房间。完工的房间各有一张卡片，上面带着它自己的测量：净高多少、窗宽多少、哪天验过灰。还没建成的房间挂着另一种卡片——一张存根，写明房间名、出自哪张图纸，以及墙立起来那天测量员要跑的那一项测试。插板不是愿望单，也不是道歉信。它是工地上最诚实的东西，因为它把同一件真事说了两遍：这个房间还没建，以及建成了要拿什么证明。

这本书也有这样一块插板，这一页就是。每章在它的头信息里挂一枚徽章——`measured`、`demo` 或 `route`。测量章的主张背后有这个仓库里的报告或实验数字。演示章的主张靠一条不训练模型就能跑的命令来裁：一次返回零的 grep、一次清单读取、一笔铅笔算术、一张由事实记录生成的图。路线章在这里什么都没跑过：它是理论与引用文献，它在头段自己说出来了，它在这一页被点名，而且——这是闸门管的那一半——它印出的数里没有一个是本仓库报告或实验量到的。第 38 章在第二阶段跑成之前就挂这枚徽章；现在它挂的是 `measured`，台账保留那一行，好让这次改动一直看得清。

为什么是插板而不是脚注？因为没建成的房间是全书最容易含糊的地方。一句指不到测量的句子，会从“论文报告”无声地滑到“模型会”，读者看不出这个滑动。台账把它挡住：它按名字印出缺的那个产物，所以读者今天能查那堵墙在不在，一年后也能查它是不是仍然不在。

## 公式

令 $c$ 为一章，$\operatorname{kind}(c)$ 为其头信息里的 `kind` 行，$K(c)$ 为其正文里 `num:` 标记的集合，$G$ 为本附录。闸门规则 G4 在状态徽章这一半是一条蕴含：

$$\operatorname{kind}(c) = \text{route} \\;\Longrightarrow\\; (c \in G) \\;\wedge\\; \forall k \in K(c):\\; \operatorname{kind}(k) \in \\{\text{literature}, \text{handcalc}\\}$$

逐个符号读。$\operatorname{kind}(c)$ 取 `measured`、`demo`、`route` 之一；别的值在走到这条蕴含之前就会在同一个检查里失败。$\operatorname{kind}(k)$ 是指标记解析到的事实记录的 `kind` 字段，破坏右式的两个值是 `report` 与 `experiment`。所以一章若自称路线章，就同时被绑两件事：字符串测试，它的 slug 出现在这一页上；数字测试，它的正文中没有哪个标记解析到报告或实验记录。闸门对两个语种分别读——`src/en` 的路线章必须写进英文附录，`src/zh` 的必须写进中文附录。今天没有路线章，所以两个名单都是空的，G4 的循环空转通过；规则仍然立在那里，给未来重新宣布路线章的版本用。

三种 `kind` 只在一处不同：

| kind | 章的主张背后有什么 | G4 |
|---|---|---|
| `measured` | 兄弟检出里某份带日期报告的数，或本书某个实验 | 不检查 |
| `demo` | 一条只读命令、一笔手算，或一个引用文献值；没有训练运行 | 不检查 |
| `route` | 这里什么都没跑：只有文献与理论 | 本章点名；不得有报告或实验标记 |

拿台账的一行做算术例子。第 30 章是 LoRA 那一章。C-11M 上的秩 8 适配器是 {{num:lora.c11m.params}} 个参数，占基座 {{num:era_b.c11m.params}} 个的 {{num:lora.c11m.share}}%；加上 AdamW 两个矩，可训练状态是 {{num:lora.c11m.total_mb}} MB，对全参微调的 {{num:lora.full.total_mb}} MB。这里每个数都是 `facts/handcalc.toml` 里的 `handcalc` 记录：对着配置做的铅笔算术。G4 允许路线章带这些数。第 30 章没有的是测量会给出的数——适配器在留出清单上对全参微调的成绩——因为两次运行都不存在。算术回答“适配器有多大”；它回答不了“秩 8 够不够”，而“够不够”是这一章的问题。

### 今天的徽章

D 是 `kind: demo`，M 是 `measured`，R 是 `route`。今天没有哪一章是 R。

| 章 | 今天的徽章 | 是什么让它翻转，或者还在等什么 |
|---|---|---|
| 27 | M | 对生成器、对文件、清单 `sft` 块、模板 v1 成为代码 |
| 29 | M | 八份 SFT 报告，带 held-out 对损失、val bpb / Δ_forget 与清单表 |
| 30 | M | 第四阶段 LoRA 臂：C-11M 上秩 8 注意力适配器通过预注册验收（v0.17.0，E10） |
| 31 | M | 每次 SFT 运行都打分的 12 条清单，加上 held-out 对尺子 |
| 33 | D | 第三阶段建好了循环；第 39 章记录了硬停与 L2 完成 |
| 35 | D | 第三阶段建好了循环与校验器；第 39 章记录了 CG2 实测 |
| 36 | D | 三层现在都有代码；第 39 章记录了实测结果 |
| 37 | D | 第三阶段臂在实测中失败（第 39 章）；仍无安全过滤器/拒绝数据 |
| 38 | M | SFT 报告、清单与 D-26M 梯子；偏好/RL 层在第 39 章 |

地基建好后，章就翻成 `measured`：报告存在 `reports/` 里，它的数得到带来源路径与 sha256 的 `kind = report` 或 `kind = experiment` 记录，`evidence` 行点名来源，正文把借用的维度换成新结果。27、29、31 和 38 就是这么发生的：保留行数不再是借来的维度，而是 held-out 对数；第 38 章那条路线在三个文件与它们的一次次运行存在之后成了一章测量。五章里 30 随 LoRA 臂成了 `measured`（v0.17.0，E10）；33、35、36、37 已在第三阶段有代码和实测，结果记在第 39 章，它们仍挂 `demo`，因为自身证据仍是手算或文献。

## 在 TinyLLM 里看哪里

这份清单随着第三阶段变长了。监督微调层仍在 `tinyllm/sft.py`、`scripts/build_sft_data.py` 和 `configs/sft-*.yaml`；偏好与 RL 层在 `tinyllm/reward.py`、`tinyllm/dpo.py`、`tinyllm/grpo.py`、`tinyllm/ppo.py`、`tinyllm/verify.py`、`tinyllm/anchor.py` 与 `tinyllm/lora.py`。数据侧现在有 `scripts/build_pref_data.py`、`scripts/build_pref_data_v2.py` 和 `scripts/build_rl_data.py`，`data/manifest.json` 在 `sft` 旁边记录 `pref`、`pref_50k` 和 `rlvr`。实测结果在第三阶段报告里（`reports/2026-12-25-recipeK-rm.md`、`-recipeB-dpo.md`、`-recipeC-grpo.md`、`-recipeK-ppo.md`、`-2026-12-26-recipeL-l2.md`），并由第 39 章和 E9 汇总；LoRA 臂新增 `configs/sft-c11m-100k-lora.yaml` 与 `reports/2026-12-27-sft-c11m-100k-lora.md`，供第 30 章和 E10 使用。

### 台账——九章 R 类章

| 章 | Slug | 这本书今天的主张 | 证据下限（PLAN §13.2；头信息） | TinyLLM 还缺什么 |
|---|---|---|---|---|
| 27 | `where-sft-data-comes-from` | 三个对来源——LIMA 的 {{num:lit.lima.examples}} 条精选例子、smol-smoltalk 的 {{num:lit.smoltalk.rows}} 行（其中训练 {{num:lit.smoltalk.train}}）、语料派生的模板对；许可与污染过滤；造出的对 {{num:sft.data.pairs20k}} / {{num:sft.data.pairs100k}}，从保留行得到 held-out {{num:sft.data.heldout_pairs}} | `reports/2026-12-24-sft-bins.md`、`E7`；`kind: measured` | SFT 一侧不缺；偏好对与 RL 数据仍缺 |
| 29 | `what-a-real-sft-run-shows` | 真实 SFT 运行显示什么：训练损失下降（{{num:sft.r0.first_loss}} → {{num:sft.r0.final_loss}}），held-out 对损失是判据（{{num:sft.r0.heldout}} → {{num:sft.s2.heldout}}），val bpb / Δ_forget 与清单都和掩码一起印出 | 八份 SFT 报告；`kind: measured` | SFT 一侧不缺；基础检查点的清单列还没跑 |
| 30 | `when-lora-is-enough` | 秩 8 注意力适配器：{{num:lora.c11m.params}} 个可训练参数（占基础 {{num:lora.c11m.share}}%），held-out {{num:lora.run.heldout}} 对全参 {{num:sft.d1.heldout}}，验收线 {{num:lora.run.bar}} 通过，checklist {{num:lora.run.checklist}}，val bpb {{num:lora.run.val_bpb}} | `reports/2026-12-27-sft-c11m-100k-lora.md`、`E10`；`kind: measured` | 这条臂不缺 |
| 31 | `evaluating-after-sft` | 两个轴：故事标尺与 {{num:eval.checklist.prompts}} 条清单（{{num:eval.checklist.format}} 格式、{{num:eval.checklist.instruction}} 指令、{{num:eval.checklist.off_distribution}} 分布外）；held-out 对损失；污染控制 | `reports/2026-12-24-sft-bins.md`、`configs/sft-checklist.yaml`、`E7`；`kind: measured` | 基础模型的清单列；SFT 一侧已建并打分（{{num:sft.checklist.pass_rows}}） |
| 33 | `ppo-and-the-kl-leash` | 剪裁与 KL 玩具手算；内存里四份模型（{{num:ppo.four.mib}} MiB）；第三阶段代码已在，第 39 章报告了实测运行 | `— (literature)`；`kind: demo` | 代码不缺——实测 PPO 战役见第 39 章 |
| 35 | `grpo-and-verifiable-rewards` | 组均值与散布手算、两种标准差约定下的优势、平坦组、内存三份（{{num:grpo.three.mib}} MiB）；第三阶段代码已在，第 39 章报告了 CG2 实测 | `— (literature)`；`kind: demo` | 代码不缺——实测 GRPO 战役见第 39 章 |
| 36 | `the-post-training-map` | 一个损失加一层项；掩码决定哪些位置计数（E6 的比 {{num:e6.ratio}}）；每层以模型拷贝数计的代价；三层现在都有代码 | `— (literature)`；`kind: demo` | 代码不缺——实测结果见第 39 章 |
| 37 | `failure-modes-and-safety` | 没有真与服从项的一个损失，产生整张失败清单；E4 的下降 {{num:fm.e4.drop}} 对上升 {{num:fm.e4.rise}}；九行失败，其中过拟合与分布外有 SFT 证据 | `— (literature)`；`kind: demo` | 实测失败见第 39 章；谄媚/拒绝数据与安全过滤器仍缺 |
| 38 | `tinyllm-phase-2-route` | 第二阶段造了什么、量到了什么：合同文件、模板 v1、掩码边界、第一次运行 R0、D-26M 梯子、S1 与 S2，验收线 {{num:sft.bar.target}} 在 {{num:sft.s2.reduction}}% 处过线 | SFT 报告加 `E7`/`E8`；`kind: measured` | 第二阶段不缺；偏好与 RL 层在第 39 章测量 |
| 39 | `tinyllm-phase-3` | 第三阶段建成并测量：奖励模型 K4 {{num:p3.rm.acc}} 对验收线 {{num:p3.rm.bar}}；DPO D3 隐式 {{num:p3.dpo.acc}}；GRPO CG2 三个族提升；PPO 第 {{num:p3.ppo.step}} 步硬停、L2 完成，以及 Recipe M 严格质量线未过（v0.18.0） | 第三阶段报告加 `E9` 与 `reports/2026-12-27-recipeM-ppo.md`；`kind: measured` | 第三阶段不缺 |

证据下限那一列抄自计划的章节表；每格在报告落地那天填上。

## 动手环节

在 TinyLLM 检出里跑三条只读命令，再在书目录里跑一条。第一条检查第三阶段模块在不在：

```bash
for f in tinyllm/reward.py tinyllm/dpo.py tinyllm/grpo.py tinyllm/ppo.py tinyllm/verify.py; do test -e "$f" && echo "present $f" || echo "absent $f"; done
```

它打印五行“存在”：

```text
present tinyllm/reward.py
present tinyllm/dpo.py
present tinyllm/grpo.py
present tinyllm/ppo.py
present tinyllm/verify.py
```

第二条问那三个第二阶段文件：

```bash
for f in tinyllm/sft.py scripts/build_sft_data.py configs/sft-c11m.yaml; do test -e "$f" && echo "present $f" || echo "absent $f"; done
```

它打印三行“存在”：

```text
present tinyllm/sft.py
present scripts/build_sft_data.py
present configs/sft-c11m.yaml
```

第三条读清单，报告模式、后训练块、保留区间与跳过的行数：

```bash
python3 -c "import json; m=json.load(open('data/manifest.json')); print(m['schema'], 'sft' in m, 'pref' in m, 'pref_50k' in m, 'rlvr' in m, m['row_splits']['reserved'], m['reserved_rows_skipped'])"
```

```text
1 True True True True [5000, 10000] 5000
```

现在从书本身重建台账。这条命令读九个 slug 各自己的头信息，并数其中解析到报告或实验记录的不同标记：

```bash
python3 -c "import re,pathlib,tomllib;s='27 29 30 31 33 35 36 37 38'.split();n={r['key']:r for r in tomllib.loads(open('facts/numbers.toml').read())['number']};[print(c, re.search(r'kind: (\w+)',t:=next(pathlib.Path('src/zh').glob(c+'-*/index.md')).read_text()).group(1), sum(1 for k in set(re.findall(r'\{\{num:([^}]+)\}\}',t)) if n.get(k,{}).get('kind') in ('report','experiment'))) for c in s if next(pathlib.Path('src/zh').glob(c+'-*/index.md'), None)]"
```

```text
27 measured 12
29 measured 62
30 measured 17
31 measured 20
33 demo 1
35 demo 0
36 demo 3
37 demo 20
38 measured 67
```

把这张表对着徽章读。27、29、30、31、38 五章是 `measured`，带着报告或实验标记；其余四章是 `demo`：33、35、36、37 现在指向第 39 章的第三阶段实测。没有一行是 `route`：这一版的路线章集合是空的，G4 的字符串测试没有东西可查。练习是拿第 39 章这一行，在纸上写出它汇总的实测报告头：配置哈希、清单 sha256、分词器 sha256、检查点 sha256、评估用的切分、掩码。

## 常见误解

**“已经没有路线章了，台账和 G4 可以撤了。”** 规则是徽章存在时让它保持诚实的东西，同一个机制也保护下一章不得不说“这里没跑过”的章：若作者一边挂 `route` 一边引报告数字，G4 会让构建失败，而台账就是必须点名 slug 的那一页。上面四章 `demo`（33、35、36、37）已经指向第 39 章的实测结果，但它们自身仍靠手算或文献立章。

**“台账列出的是这本书没能测量到的东西，换个更好的草稿就能测。”** 插板上的东西不能靠写修好。缺的那一列是兄弟检出里的产物——模块、配置、对文件、报告——书没法靠更用力地论证把它造出来。第 38 章能改它那一行，只因为 `TinyLLM` 里出现了文件与运行；其余五行里，30 已随 LoRA 臂（v0.17.0，E10）转成实测；33、35、36、37 已指向第三阶段的代码与第 39 章的测量。

**“`kind` 只是个标签，翻它就是改一个词。”** 翻成 `measured` 意味着报告必须存在，数字记录必须是带 sha256 的 `report` 或 `experiment` 记录，`evidence` 行必须点名报告，正文必须印测量结果而不是一个借来的维度。这就是 27、29、31、38 动了——四章、几十条新记录、八份报告——以及 30 随 LoRA 臂、39 作为第三阶段新实测章落地，而 33、35、36、37 仍保留 `demo` 的原因。徽章是关于 `facts/` 里一条记录的断言，不是作者自信心的用词。

### 自测

1. 用一句话写出 G4，并说明在第 39 章已经成为 33、35、36、37 章所述第三阶段臂的实测记录之后，它的两半各起什么作用。
2. 第 33 章的证据行写的是“literature”，为什么它仍带 report 类标记？举一个例子并写出那个数。
3. 第 35 章今天没有报告或实验标记。TinyLLM 里现在有什么让早先「没有校验器」的描述过时了？测量记在哪里？
4. 这一版有六章是 `measured`（27、29、30、31、38、39）。说出每一章背后的报告或实验，以及 27 与 31 能翻，清单里必须先有什么。
5. 说出第二阶段合同加的三个文件，以及第二阶段依赖的两个 TinyLLM 原有机制。

## 本附录用到的证据

| 量 | 取值 | 来源 |
|---|---|---|
| LIMA 精选例子数 | {{num:lit.lima.examples}} | Zhou 等 2023；第 27 章 |
| smol-smoltalk 行数 / 训练行数 | {{num:lit.smoltalk.rows}} / {{num:lit.smoltalk.train}} | HuggingFaceTB/smol-smoltalk 数据集卡片；第 27 章 |
| 留给第二阶段的保留行 | {{num:splits.reserved.stories}} | `reports/2026-03-21-splits.md`；第 13 章 |
| 造出的对 / 从保留行得到的 held-out 对 | {{num:sft.data.pairs20k}} / {{num:sft.data.pairs100k}}；{{num:sft.data.heldout_pairs}} | `data/manifest.json`；`experiments/E7_sft_contract.py`；第 27 章 |
| 清单通过行 | {{num:sft.checklist.pass_rows}} | 各 SFT 报告；第 31 章 |
| C-11M 参数 | {{num:era_b.c11m.params}} | `reports/2026-04-25-c11m.md`；第 20 章 |
| LoRA 秩 8 适配器 / 占比 | {{num:lora.c11m.params}} / {{num:lora.c11m.share}}% | `facts/handcalc.toml`；第 30 章 |
| 适配器状态 / 全参微调状态 | {{num:lora.c11m.total_mb}} MB / {{num:lora.full.total_mb}} MB | `facts/handcalc.toml`；第 30 章 |
| 清单条数（格式 / 指令 / 分布外） | {{num:eval.checklist.prompts}}（{{num:eval.checklist.format}} / {{num:eval.checklist.instruction}} / {{num:eval.checklist.off_distribution}}） | `configs/sft-checklist.yaml`；`facts/handcalc.toml`；第 31 章 |
| E6 掩码均值比 | {{num:e6.ratio}} | `facts/handcalc.toml`；第 28 章 |
| C-11M 的四份 / 三份拷贝 | {{num:ppo.four.mib}} / {{num:grpo.three.mib}} MiB | `facts/handcalc.toml`；第 33、35 章 |
| E4 下降 / 上升 | {{num:fm.e4.drop}} / {{num:fm.e4.rise}} | `facts/handcalc.toml`；第 37 章 |
| 一次性验证/测试 bpb 差 | {{num:test.c11m.bpb_delta}} | `reports/2026-11-07-test-once.md`；第 31 章 |
| 第三阶段奖励模型 K4 / PPO 硬停 / L2 RLVR 总体 | {{num:p3.rm.acc}} / 第 {{num:p3.ppo.step}} 步 / {{num:p3.l2.overall}} | `reports/2026-12-25-recipeK-rm.md`、`-recipeK-ppo.md`、`-2026-12-26-recipeL-l2.md`；第 39 章 |
