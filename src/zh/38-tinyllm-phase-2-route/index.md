<!--
status: draft
kind: measured
evidence: reports/2026-12-23-sft-c11m.md; reports/2026-12-23-sft-c11m-lambda01.md; reports/2026-12-23-sft-c11m-100k.md; reports/2026-12-23-sft-c11m-100k-lr2e.md; reports/2026-12-23-sft-c11m-100k-e4.md; reports/2026-12-23-sft-d26m-100k-probe.md; reports/2026-12-24-d26m-1b.md; reports/2026-12-24-d26m-2b.md; reports/2026-12-24-sft-d26m-1b-100k.md; reports/2026-12-24-sft-d26m-2b-100k.md; reports/2026-12-24-sft-bins.md; experiments/E7_sft_contract.py; experiments/E8_d26m_ladder.py; TinyLLM-plan PLAN §6, §13, §14
-->

# 38 · TinyLLM 第二阶段：造了什么，量到了什么

## 问题

从做好的 C-11M 检查点出发，用预训练从来不许读的那一角语料，TinyLLM 的第二阶段究竟要先加什么，才能让这个仓库里的一次监督微调被叫作一次测量？而当合同被照着做了以后，这次测量又说了什么？

v1.0 时这是一章路线：没有一行被跑过，合同点的三个文件都不存在，抬头那枚徽章写着 `kind: route`。现在文件有了，运行有了，问题也有了答案。按预注册配方跑出的第一次运行没够到验收线；一场有边界的战役——又七次 SFT 运行（λ 混合、更大的对集、两次只看 dev 的扫描、一次更大模型的探针、两次完整的 D-26M 微调）——把缺口补上并过了线。本章是这份记录：第二阶段造了什么、第一次运行显示了什么、分析怎么把一次未达标变成一份计划、最后一次运行量到了什么。第七部分的偏好与 RL 层在第三阶段已经建造，并在第 39 章测量；这里只有 SFT 这一层。

## 先建立直觉

想象车间里的两班交接。白班把它那台机器做完了、测完了、报告也写完了。留给夜班的是一张纸：做好的机器摆在哪里，哪一箱料从来没拆过、今晚也不许拆，一副夹具已经拧在台面上、不用再做一个，还有一份清单写明在切任何材料之前必须先有哪几样工具。v1.0 那一章把这张纸念了一遍。现在夜班发生了：工具造出来了，那箱料为测试被打开、不是为了干活，而日志里有了数。

图 38-1 还是那张纸，五个路标现在各自盖着“它交出了什么”的章。第一个是 C-11M 检查点，用 `--init-from` 只载入权重（后来还有从零训到 1B 与 2B 词元的 D-26M 检查点，第 20 章）。第二个是保留行——测试切分第 5,000–9,999 行，第一阶段没碰过——现在落成 {{num:sft.data.heldout_pairs}} 对的 held-out 文件（{{num:sft.data.heldout_dropped}} 行因 512 词元窗口被丢）。第三个是模板化的对：故事文本过第 26 章的对话模板，模板版本 v{{num:sft.template.version}}，小的一版 {{num:sft.data.pairs20k}} 对，大的一版 {{num:sft.data.pairs100k}} 对。第四个是微调本身，提示上盖着第 28 章的标签掩码。第五个是评估：第 6 章的故事标尺重测、held-out 对损失，以及第 31 章的清单。

<figure>
{{#include ../../../figures/38-1-tinyllm-phase-2-route.zh.svg}}
</figure>

图 38-1 · 第二阶段五个路标——C-11M（或 D-26M）检查点、保留行、模板化的对、带标签掩码的 SFT、评估——每个盖着这次运行量到的数；合同点的三个文件都存在，报告哈希在附录 D

四条预期写在任何一次运行之前；现在每条旁边都有一个测量。SFT 损失会降到很低，这是设计：{{num:sft.r0.steps}} 步、{{num:sft.data.pairs20k}} 对，把训练损失从 {{num:sft.r0.first_loss}} 压到 {{num:sft.r0.final_loss}}，而 held-out 对损失停在 {{num:sft.r0.heldout}}。损失与预训练不能比，因为掩码动了分母。会忘掉东西：C-11M 的故事 val bpb 从 {{num:era_b.c11m.val_bpb}} 抬到 {{num:sft.r0.val_bpb}}（Δ_forget {{num:sft.r0.delta_forget}}）；把十分之一预训练批次混进日程后降到 {{num:sft.lambda1.val_bpb}}（{{num:sft.lambda1.delta_forget}}）。而 SFT 买到的是格式，不是知识：每份报告里全部 {{num:sft.checklist.pass_rows}} 条清单行都通过，而分布外提示也以故事作答，因为语料里没有这些形式可模仿。

战役是按固定顺序跑的，每一步都在下一个数出现之前定好。五倍的对（D1）买到的不多；更大的学习率与四 epoch 都没买到什么；更大的模型在半个预训练上（探针，{{num:sft.probe.heldout}}）比同样对上的小模型更差，于是“把更大的模型训得更久”成了唯一没试过的杠杆。D-26M 1B（基座 held-out {{num:d26m_1b.base_heldout}}）落在 {{num:sft.s1.heldout}}——{{num:sft.s1.reduction}}%，差一千分之一过线；而 PLAN §14 在它之前写下的裁决规则说：若 held-out 损失至多 1.03、且比上一个基座好至少 0.02，就继续到 2B。它做到了；2B（基座 {{num:d26m_2b.base_heldout}}）落在 {{num:sft.s2.heldout}}，{{num:sft.s2.reduction}}%，线过了。每一步都是附录 D 里的一份报告。图 38-2 把同一段梯子画成对着预注册线的降幅。

<figure>
{{#include ../../../figures/38-2-the-bar-campaign.zh.svg}}
</figure>

图 38-2 · 验收线战役：五次运行各自对着自己基座的 held-out 对损失降幅（1 − L_after / L_base），虚线是预注册的 20% 验收线；只有 S2 在线之上

验收线有两种读法，报告把两种都印出来，读者才不会被一个数骗。对 C-11M 的基座（{{num:sft.base.heldout}}）读，S2 的降幅是 {{num:sft.s2.reduction}}%，那是预注册里写的验收；对 S2 自己的基座 D-26M 2B（{{num:d26m_2b.base_heldout}}）读，降幅是 {{num:sft.s2.own_reduction}}%。两者之差就是预训练梯子搬动的部分：同一份 SFT 配方在 C-11M 上买到 {{num:sft.r0.reduction}}% 到 {{num:sft.d1.reduction}}%，在 D-26M 上买到 {{num:sft.s2.own_reduction}}%，前后相差并不大；地板从 {{num:sft.base.heldout}} 降到 {{num:d26m_2b.base_heldout}}，线才被跨过。阶段二的成功因此要分开记账：SFT 把格式几乎打满、把故事建模挪了一小步（一两个百分点的降幅），而把剩下的缺口补上的，是补完的预训练。

读者若要复查这些数字，入口有三处：附录 D 里每份报告及其 sha256、`experiments/E7_sft_contract.py`（模板、掩码、清单计数与验收线算术），以及 `experiments/E8_d26m_ladder.py`（D-26M 梯子的每参数词元与 6ND 账单）。三者都只读、都不训练，跑起来只需要仓库里的文本与标准库（E7 另需 TinyLLM 的虚拟环境读模型代码）；任何一条输出与本书不一致，差异都能被定位到一份报告或一个事实记录上。

## 公式

一行，开关是一张掩码。这就是第 28 章的目标函数，换成第二阶段造的数据对来写：

$$ L_{\text{SFT}}(\theta) = -\frac{1}{N}\sum_{i=1}^{N}\frac{1}{|T_i|} \sum_{t \in T_i} \log \pi_\theta\big(y_{i,t} \mid x_i, y_{i,<t}\big) $$

逐个符号读。$\theta$ 是被训练的权重；$N$ 是数据对的数量；$x_i$ 是一段提示，$y_i$ 是它要学的回答；$y_{i,t}$ 是回答在位置 $t$ 上的词元；$\pi_\theta(y_{i,t} \mid x_i, y_{i,<t})$ 是模型在看过提示和前面那些回答词元之后给这个词元的概率；$T_i$ 是损失允许计数的位置集合。预训练时 $T_i$ 是全部位置；监督微调时只有回答位置：提示所在的地方标签写 $-1$，标签是 $-1$ 的位置一律不进损失。网络、交叉熵、优化器都不变。

可比性全在那个分母上，所以就用模板自己的对话算一遍。E7 把 `User: Hi!` / `Assistant: Hello!` 渲染成模板 v{{num:sft.template.version}}：一共 {{num:sft.mask.total}} 个词元 id，{{num:sft.mask.prompt}} 个是提示（一直到 `Assistant:` 角色片），{{num:sft.mask.response}} 个是回答（回答加 EOS）。标签数组有 {{num:sft.mask.total}} 项，其中 {{num:sft.mask.prompt}} 项是 $-1$；分母 $|T_i|$ 是 {{num:sft.mask.response}}，不是 {{num:sft.mask.total}}。注意边界上哪一个标签被盖住：错位损失里最后一个提示位置的目标正是回答的第一个词元，所以那个位置也要掩掉（E7 里 `labels[15] = -1`、`labels[16] = 316`）——漏掉它，十二个计分的目标就变成了十一个。回答损失一样时，把提示整个掩掉会把报出的均值放在全窗均值的 {{num:sft.mask.total}}/{{num:sft.mask.response}} 处；分母的移动让 SFT 损失只能与同掩码的 SFT 损失比，永远不能与全词元的预训练损失比。

验收线也有公式，因为它在基座的数出现之前就预注册了。$L_{\text{base}}$ 是基座的 held-out 对损失，$L_{\text{after}}$ 是微调后模型的，线是

$$ \text{reduction} = 1 - \frac{L_{\text{after}}}{L_{\text{base}}}, \qquad \text{bar met} \iff L_{\text{after}} \le 0.8\\, L_{\text{base}} = {{num:sft.bar.target}} $$

基座是在第一次运行之后才量的：一次带 `runs/archive/c11m-v0.1.pt` 的 `--eval-only` 在同一批 {{num:sft.data.heldout_pairs}} 对上打出 {{num:sft.base.heldout}}，于是线落在 {{num:sft.bar.target}}。因为 held-out 损失是对回应词元取的掩码均值、而且问题已经暗示了故事，起点远低于预训练的故事 val 损失——两边用同一批对与同一个掩码，比较才是同量纲的。

还有一个限制要说清楚，因为它决定了这些数字能主张什么、不能主张什么：语料只有故事与派生的问题，没有拒绝对，没有多轮对话，也没有开放式事实问答，所以清单里的分布外题只能显示模型“把一切答成故事”，不能显示它“学会拒绝”；而 held-out 对损失里的问题是从故事第一句派生出来的，答案的一部分提示已经给了，所以 {{num:sft.s2.heldout}} 这个数测的是带着线索的续写能力，不是从零回答问题。把这一点写进报告是诚实的做法；把它藏起来，就会把一次格式与建模的细调说成一次通用对话能力的胜利。同样的告诫也适用于清单：十二条通过说明格式与题意都站住了，说明不了模型在语料之外更可靠。

## 在 TinyLLM 里看哪里

从合同点名的东西看起，现在都在。三条路径存在，各有测试与报告钉住：

| 路径 | 装了什么 | 钉住它的 |
|---|---|---|
| `tinyllm/sft.py` | `turn_ids`、`make_example`、`SFTDataset`、`train_sft`、`evaluate_pairs`、`run_checklist`、`write_report`、命令行 | `tests/test_sft_mask.py`；每份 SFT 报告 |
| `scripts/build_sft_data.py` | 对生成器、`--tag` 变体、`--dev-pairs`、`--check` | `tests/test_sft_data.py`；清单 `sft` 块；E7 |
| `configs/sft-c11m.yaml`（加 `-100k`、`sft-d26m-*-100k`、`sft-checklist.yaml`） | 这次微调自己的配置与 {{num:eval.checklist.prompts}} 条清单 | `configs/`；报告 |

`tinyllm/model.py` 仍然把带掩码的损失写成有名字的函数，`tinyllm/sft.py` 把第 28 章的掩码传给它。`tinyllm/train.py` 的 `init_from_checkpoint` 与 `--init-from` 就是 `python -m tinyllm.sft --init-from` 调的东西；运行会打印 `INIT_FROM <path> step=0 (weights only)`，并拒绝架构或分词器 sha256 对不上的检查点。`tinyllm/evaluate.py` 的 `--split` 仍只有 `val` 与 `test` 两个选择——held-out 对评估与清单住在 `sft.py` 里，不在那里。

`data/manifest.json` 记着数据那一半。它仍有 `"schema": 1`、`row_splits` 里 `reserved` 为 5,000–9,999、`reserved_rows_skipped` 等于 {{num:splits.reserved.stories}}；v0.2 加的是 `sft` 块：模板版本 {{num:sft.template.version}} 与它的 sha256、builder 的 sha256，以及训练、dev、held-out 各自的 sha256、对与计分词元数——基础构建 {{num:sft.data.pairs20k}} 对（{{num:sft.data.scored20k}} 个计分词元），`variants["100k"]` 构建 {{num:sft.data.pairs100k}} 对（{{num:sft.data.scored100k}} 个计分词元）并从训练行切出 {{num:sft.data.dev_pairs}} 对 dev，以及 {{num:sft.data.heldout_pairs}} 对 held-out（{{num:sft.data.heldout_scored}} 个计分词元）。`scripts/build_sft_data.py check` 会重新哈希每个文件、重读每个行号。归档检查点与它的 `.sha256` 在本地检出里（不进版本库）；每次运行的检查点与日志留在 `runs/`（不进版本库），`reports/` 下的报告及其在附录 D 的哈希入库。`TinyLLM-plan` PLAN §6 是合同，§13 是带验收线的预注册，§14 是 Phase 2.1 的预注册，它两次运行之前就定下了从 1B 继续到 2B 的裁决规则。

## 动手环节

在 TinyLLM 检出里做五个只读检查：文件存在、清单带 `sft` 块、builder 校验自己的哈希、玩具一轮上的掩码边界，以及验收线的算术。都不训练任何东西，也都不读保留行。

```bash
for f in tinyllm/sft.py scripts/build_sft_data.py configs/sft-c11m.yaml; do test -e "$f" && echo "present $f" || echo "absent $f"; done
python3 -c "import json; s=json.load(open('data/manifest.json'))['sft']; print(s['template_version'], s['train']['pairs'], s['variants']['100k']['train']['pairs'], s['heldout']['pairs'])"
python3 scripts/build_sft_data.py check
python3 -c "labels=[-1]*16+[0]*5; print(len(labels), sum(1 for x in labels if x!=-1))"
```

```text
present tinyllm/sft.py
present scripts/build_sft_data.py
present configs/sft-c11m.yaml
1 20000 100000 4812
sft manifest OK: train 20000 pairs, heldout 4812 pairs, template v1
21 5
```

然后跑 `../TinyLLM/.venv/bin/python experiments/E7_sft_contract.py` 看真实模板上的掩码、清单计数与验收线算术；再打开 `reports/2026-12-24-sft-d26m-2b-100k.md`，用报告自己的数重算降幅与 Δ_forget，并对着上面那条线核对。

## 常见误解

**误解一：“第一次运行没过线，所以 SFT 没用。”** 第一次运行做完了 SFT 在格式这一侧能做的事，而且几乎全做了：它 {{num:sft.r0.reduction}}% 的降幅里，{{num:sft.decomp.format_share_pct}} 个百分点来自回答的前十六个词元——基座故事第一个词元就花掉 {{num:sft.decomp.base_tok1}} 纳特，微调后的只要 {{num:sft.decomp.r0_tok1}}——剩下的才来自故事建模。验收线还差 {{num:sft.decomp.r0_gap}} 纳特，而 SFT 侧的杠杆到头了：五倍的对只买到 {{num:sft.decomp.d1_gain}} 纳特（{{num:sft.d1.heldout}}），更大的学习率让 dev 更差（{{num:sft.d2a.dev}}），四 epoch 过拟合（训练 {{num:sft.d2b.final_loss}}，dev {{num:sft.d2b.dev}}），更大的模型在半个预训练上是个负探针（{{num:sft.probe.heldout}}）。地板是预训练移动的：D-26M 1B（{{num:d26m_1b.val_bpb}} val bpb）把 held-out 损失带到 {{num:sft.s1.heldout}}——{{num:sft.s1.reduction}}%，差一千分之一过线——2B（{{num:d26m_2b.val_bpb}}）到 {{num:sft.s2.heldout}}，{{num:sft.s2.reduction}}%，线过了。

**误解二：“第二阶段就是再预训练一遍，而保留行是免费的训练数据。”** 第二阶段是从做好的检查点出发的微调：权重载入、优化器全新、配置文件新开一个、第一阶段任何模块一行不改。保留块是训练数据的反面：它是第 13 章的分切一直在护着的评估集，第 0–4,999 行的一次性测试已经用掉了。对来自训练区故事，第 20,000 行起；保留行只变成 held-out 文件。要是哪一对是从第 5,000–9,999 行派生的，这一阶段的尺子在开场之前就没了。

**误解三：“等那一跑落地，它的损失掉到预训练损失下面，就说明成了。”** 分母更小的掩码均值不在同一个刻度上。D-26M 2B 的预训练验证损失是 {{num:d26m_2b.val_loss}}，它的 SFT held-out 对损失是 {{num:sft.s2.heldout}}；更小的那个是另一个目标，而且问题还暗示着故事。回答“成没成”的是：相对一个冻结基座的 held-out 对损失、微调后重测的预训练验证损失（Δ_forget：S2 为 {{num:sft.s2.delta_forget}} bpb，R0 为 {{num:sft.r0.delta_forget}}），以及清单（{{num:sft.checklist.pass_rows}}）。格式是 SFT 买得到的；知识只能从对里抄；一句流利的错话和一句对的话被学得一样忠实。

### 自测

1. 说出第一到第二阶段合同加的三个文件，以及这次微调靠的两个第一阶段机制。合同里的文件今天都在吗？
2. 一对有 {{num:sft.mask.total}} 个 id：{{num:sft.mask.prompt}} 个提示、{{num:sft.mask.response}} 个回答。有几个标签是 $-1$，分母是多少，掩码均值最多是全位置均值的多少倍？
3. 哪些行是保留行，现在拿来做什么；如果对是从这些行里造的，会坏在哪里？
4. R0 的 held-out 损失是 {{num:sft.r0.heldout}}。算它相对 {{num:sft.base.heldout}} 的降幅，并与预注册的线 {{num:sft.bar.target}} 比；然后说出增益是哪一部分损失扛走的（E7 与 bin 报告）。
5. 从 C-11M 到 S2，移动 held-out 损失的是 SFT 还是预训练？用基座 held-out 的梯子（{{num:sft.base.heldout}} → {{num:d26m_1b.base_heldout}} → {{num:sft.s1.heldout}} → {{num:sft.s2.heldout}}），并解释为什么 S2 的增益对 C-11M 基座是 {{num:sft.s2.reduction}}%、对它自己的基座却是 {{num:sft.s2.own_reduction}}%。

## 本章用到的证据

| 量 | 取值 | 来源 |
|---|---|---|
| 第二阶段加的三个文件 | `tinyllm/sft.py`、`scripts/build_sft_data.py`、`configs/sft-c11m.yaml`——全部存在 | `tinyllm/`、`scripts/`、`configs/`；`tests/test_sft_data.py`；`tests/test_sft_mask.py` |
| 起点检查点 | `runs/archive/c11m-v0.1.pt` 加 `.sha256`，不进版本库，留给第二阶段 | `TinyLLM-plan` PLAN §6；`reports/2026-11-07-test-once.md` |
| 保留行 | 测试切分第 5,000–9,999 行 → {{num:sft.data.heldout_pairs}} 对 held-out（丢掉 {{num:sft.data.heldout_dropped}}） | `data/manifest.json`（`row_splits.reserved`、`sft.heldout`）；E7 |
| 模板与数据构建 | 模板 v{{num:sft.template.version}}；{{num:sft.data.pairs20k}} / {{num:sft.data.pairs100k}} 对；{{num:sft.data.dev_pairs}} dev 对 | `experiments/E7_sft_contract.py`；`data/manifest.json` `sft` 块 |
| 计分词元 | {{num:sft.data.scored20k}} / {{num:sft.data.scored100k}}；held-out {{num:sft.data.heldout_scored}} | 同上 |
| 玩具一轮上的掩码 | {{num:sft.mask.prompt}} / {{num:sft.mask.response}} / {{num:sft.mask.total}} 个 id | `experiments/E7_sft_contract.py` |
| 掩码损失 | `cross_entropy(logits, labels, ignore_index=-1)`；`make_example` | `tinyllm/model.py`；`tinyllm/sft.py`；PLAN §13 |
| 基座 held-out 对损失（C-11M） | {{num:sft.base.heldout}} | `reports/2026-12-24-sft-bins.md`；`--eval-only` |
| 第一次运行 R0（λ=0）：步数、训练损失、held-out、降幅 | {{num:sft.r0.steps}}；{{num:sft.r0.first_loss}} → {{num:sft.r0.final_loss}}；{{num:sft.r0.heldout}}；{{num:sft.r0.reduction}}% | `reports/2026-12-23-sft-c11m.md`；bin 报告 |
| R0 val bpb（Δ）、墙钟 | {{num:sft.r0.val_bpb}}（{{num:sft.r0.delta_forget}}）；{{num:sft.r0.wall_s}} 秒 | 同一报告 |
| λ=0.1 运行：held-out、降幅、val bpb（Δ） | {{num:sft.lambda1.heldout}}；{{num:sft.lambda1.reduction}}%；{{num:sft.lambda1.val_bpb}}（{{num:sft.lambda1.delta_forget}}） | `reports/2026-12-23-sft-c11m-lambda01.md` |
| 位置分解（基座 → R0） | 格式 {{num:sft.decomp.base_format}} → {{num:sft.decomp.r0_format}}；故事 {{num:sft.decomp.base_story}} → {{num:sft.decomp.r0_story}}；增益 {{num:sft.decomp.format_gain}} 格式 + {{num:sft.decomp.story_gain}} 故事；占比 {{num:sft.decomp.format_share_pct}}% | `reports/2026-12-24-sft-bins.md`；手算 |
| S2 的分解 | 格式 {{num:sft.decomp.s2_format}}；故事 {{num:sft.decomp.s2_story}} | 同一报告 |
| 预注册的线 | {{num:sft.bar.target}}；R0 缺口 {{num:sft.decomp.r0_gap}} | 手算 |
| 100k 运行 D1：步数、dev、held-out、降幅 | {{num:sft.d1.steps}}；{{num:sft.d1.dev}}；{{num:sft.d1.heldout}}；{{num:sft.d1.reduction}}% | `reports/2026-12-23-sft-c11m-100k.md`；bin 报告 |
| D1 val bpb（Δ）、墙钟 | {{num:sft.d1.val_bpb}}（{{num:sft.d1.delta_forget}}）；{{num:sft.d1.wall_s}} 秒 | 同一报告 |
| dev 扫描：lr 2e-4 / 4 epoch | {{num:sft.d2a.dev}} / {{num:sft.d2b.dev}}；最终训练 {{num:sft.d2a.final_loss}} / {{num:sft.d2b.final_loss}} | `reports/2026-12-23-sft-c11m-100k-lr2e.md`；`-e4.md` |
| D-26M 0.5B 探针：基座 → 之后 | {{num:d26m_0p5b.base_heldout}} → {{num:sft.probe.heldout}}（{{num:sft.probe.reduction}}%） | `reports/2026-12-23-sft-d26m-100k-probe.md` |
| D-26M 1B 预训练：val bpb、基座 held-out | {{num:d26m_1b.val_bpb}}；{{num:d26m_1b.base_heldout}} | `reports/2026-12-24-d26m-1b.md`；基座评估 JSON |
| S1（D-26M 1B + SFT）：held-out、降幅、dev、val bpb（Δ） | {{num:sft.s1.heldout}}；{{num:sft.s1.reduction}}%；{{num:sft.s1.dev}}；{{num:sft.s1.val_bpb}}（{{num:sft.s1.delta_forget}}） | `reports/2026-12-24-sft-d26m-1b-100k.md`；bin 报告 |
| D-26M 2B 预训练：val bpb、基座 held-out | {{num:d26m_2b.val_bpb}}；{{num:d26m_2b.base_heldout}} | `reports/2026-12-24-d26m-2b.md` |
| S2（D-26M 2B + SFT）：held-out、降幅、dev、val bpb（Δ）、墙钟 | {{num:sft.s2.heldout}}；{{num:sft.s2.reduction}}%；{{num:sft.s2.dev}}；{{num:sft.s2.val_bpb}}（{{num:sft.s2.delta_forget}}）；{{num:sft.s2.wall_s}} 秒 | `reports/2026-12-24-sft-d26m-2b-100k.md`；bin 报告 |
| S2 相对自己的基座 | {{num:sft.s2.own_reduction}}% | 手算 |
| 清单 | {{num:eval.checklist.prompts}} 条 = {{num:eval.checklist.format}} + {{num:eval.checklist.instruction}} + {{num:eval.checklist.off_distribution}}；通过行 {{num:sft.checklist.pass_rows}} | `configs/sft-checklist.yaml`；E7；各报告 |
| D-26M 梯子（第 20 章） | 0.5B {{num:d26m.val_bpb}}；1B {{num:d26m_1b.val_bpb}}；2B {{num:d26m_2b.val_bpb}} | `reports/2026-06-20-d26m.md`；`-1b.md`；`-2b.md`；E8 |
| 文献 | Ouyang 等（2022）；Zhou 等（2023） | 正文引用；未引用其中数字 |
