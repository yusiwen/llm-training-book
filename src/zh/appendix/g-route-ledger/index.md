<!--
status: draft
kind: demo
evidence: PLAN.md §13.2 evidence floors; TinyLLM-plan PLAN §6; reports cited per chapter
-->

# 附录 G · ROUTE 台账

## 问题

这本书里哪些章没有跑过——要让其中每一章称得上一次测量，TinyLLM 里必须先存在什么？

本附录是路线章背后那本台账。它不添一次测量，也不跑一次训练。它写出管着路线章的那条门禁规则（G4），列出计划里标为 R 的九章，逐章印出它们今天的主张、计划给的证据下限、以及 TinyLLM 缺的那一件东西；并且用白话记下：为什么这九章里有八章今天的徽章是 `kind: demo`，而第九章——在这一页落地之后才写的第 38 章——是 `kind: route`。动手环节里的每条命令都只读；两个仓库都在原地读，不改一个字节。

## 先建立直觉

想象工地门口挂着的那块板。图纸上有几十个房间。盖完的房间各有一张卡，卡上是它自己的测量：盖好之后的层高、装好之后的窗宽、抹灰验收的日期。还没盖的房间是另一张卡——一根桩：房间的名字、它出自哪张图纸，以及验收员在墙立起来那天要跑的唯一一项测试。这块板不是愿望单，也不是道歉。它是工地上最诚实的东西，因为它把同一件真事说了两遍：这间还没盖；这就是将来证明它盖起来的那件事。

本书也有这样一块板，这一页就是它。每章文件开头有一个注释块，块里三行：`status`、`kind`、`evidence`。`kind` 那一行就是徽章，取 `measured`、`demo` 或 `route`。实测章的主张背后，站着本仓库某份报告或某次实验里测出的数。演示章的主张，靠一条不用训练模型就能跑的命令来验：一次返回 0 的 grep、一次读清单、一次铅笔算术、一张用事实记录画出来的图。路线章在这里什么都没跑：它是理论和引文，章首那一段自己这么说，名字写在这一页上，而且——门禁真正管的是这半句——它不印任何由本仓库报告或实验测出来的数。

为什么用一块挂板，而不是一个脚注？因为没盖的房间是书里最容易含糊的地方。一句话在指不出测量的时候，会从「论文报告了」滑到「模型做到了」，中间一声不响，读者看不见那次滑动。台账把滑动取消掉：它把缺的那件工件按名字印出来，于是读者今天能核对墙在不在，一年以后还能核对它是不是仍然不在。

这块板上还有一条纪律，值得在开头就说清楚：桩卡不许抄别人卡上的测量。一个房间的层高不是另一个房间的层高；一章借来给自己量尺寸的数，不能当成自己测出来的结果去用。这条纪律在本附录里是可机检的，就是下一节那条蕴含。

## 公式

设 $c$ 为一章，$\operatorname{kind}(c)$ 为它文件开头那个注释块里的 `kind` 行，$K(c)$ 为它正文里所有 `num:` 标记的集合，$G$ 为本附录。门禁规则 G4 在徽章这一半上是一条蕴含：

$$\operatorname{kind}(c) = \text{route} \\;\Longrightarrow\\; (c \in G) \\;\wedge\\; \forall k \in K(c):\\; \operatorname{kind}(k) \in \\{\text{literature}, \text{handcalc}\\}$$

读符号。$\operatorname{kind}(c)$ 取 `measured`、`demo`、`route` 之一；取别的值，在走到这条蕴含之前就已经失败。$\operatorname{kind}(k)$ 是某个标记所落到的事实记录里的 `kind` 字段，右边那两个会把它打破的取值是 `report` 和 `experiment`。所以一章若自称路线章，就被绑两次：字符串那一次，它的 slug 必须出现在这一页上；数那一次，它里面不能有任何一个标记落到报告记录或实验记录上。门禁对两个语种分别读——`src/en` 的路线章要写进英文附录，`src/zh` 的路线章要写进中文附录；一个语种的台账不能替另一个语种作证。

门禁自己的话，在 `scripts/gate.py` 的 `g4_status` 里。数的那一次读的是：

```python
if kind == "route":
    route_slugs[lang].append(slug)
    for key in MARKER_RE.findall(text):
        rec = numbers.get(key) or calcs.get(key)
        if rec is None:
            continue
        rk = str(rec.get("kind", "handcalc"))
        if rk in ("report", "experiment"):
            errs.append(f"G4: {lang}/{slug}: route chapter uses a {rk} number ({key})")
```

字符串那一次读的是：

```python
text = read(appendix)
for slug in slugs:
    if slug not in text and slug.split("-", 1)[1] not in text:
        errs.append(f"G4: {lang}: route chapter {slug} is not in Appendix G")
```

这两段里有两点值得读出来。第一，字符串那一次很松：本附录只要含有该 slug，或者含有「把 slug 第一个连字符词去掉之后」的那一串，就算过。一页碰巧写到 “sft data comes from” 这几个词，也会无意中通过门禁。这就是为什么本附录把每个 slug 整条印在反引号里，也是为什么读者该信的是台账，而不是门禁。第二，数的那一次只看**标记**。直接敲进正文的数归 G3 管，围栏代码块里的数谁都不管。门禁是个机械的读者：它管的是一个数的出处，而挂板告诉你的是还缺什么。把这两件事混成一件，就会以为门禁过了就等于证据齐了。

三类徽章只在一个地方不同：

| 类别 | 支撑这一章主张的是什么 | G4 |
|---|---|---|
| `measured` | 并排检出里某份带日期的报告里的数，或本书某次实验的数 | 不查 |
| `demo` | 一条只读命令、一次手算、一个引用的文献值；不训练 | 不查 |
| `route` | 这里什么都没跑：只有文献与理论 | 必须写在本篇；不得有报告或实验标记 |

把台账里的一行当算术例子做一遍。第 30 章是 LoRA 那章。C-11M 上一个秩 8 的适配器是 {{num:lora.c11m.params}} 个参数，占基座 {{num:era_b.c11m.params}} 的 {{num:lora.c11m.share}}%；算上 AdamW 的两个矩，可训练状态是 {{num:lora.c11m.total_mb}} MB，全量微调是 {{num:lora.full.total_mb}} MB。这些数每一个都是 `facts/handcalc.toml` 里的 handcalc 记录：对着配置做的铅笔算术。按 G4，路线章可以带它们。第 30 章没有的，是测量才能给出的那个数——适配器在一份留出检查表上的得分，与全量微调并列——因为两个跑都不存在。算术回答的是「适配器有多大」；它答不了「秩 8 够不够」，而「够不够」正是那章的问题。一行台账里真正贵的从来不是手算，是那个还没出现的报告。

### 为什么八章写 demo，第 38 章写 route

计划把这些章叫作 R，计划的 G4 那一行也说：R 章必须出现在本篇里，并且不得带报告数或实验数。两半指向同一处，而今天这本书满足不了后一半。第 38 章之前写好的八章 R 里，有七章——27、29、30、31、33、36、37——至少带一个落到 `report` 或 `experiment` 记录的标记：保留行的行数、C-11M 的参数数与检查点大小、一次性测试的 bpb、记忆化探针。这些数没有错。它们属于第一阶段的测量，而这些章借它们给第二阶段的对象量尺寸——当尺子用，不当结论用。但借一个已测的数，恰恰是路线徽章禁止的事。在这七章里任何一章上写 `kind: route`，都会撞上 G4 的数检查；而在这一页存在之前，它还会撞上字符串检查，因为附录 G 缺席时门禁直接拒绝路线章。所以当时能选的只有 `demo`。

所以今天这枚徽章对那七章说是 `demo`，并且它诚实：它们靠的是引用的文献、手算，以及当尺子用的第一阶段数字。G4 暂时还不绑它们。有一个例外显眼。第 35 章的标记全是手算，单看 G4 的数检查，这一页落地之后它已经可以写成 `route`；它的前置块仍然写 `demo`，台账把这个差别记下来。第 35 章是后来的版本不必等一次运行就能做的第一次翻转，而它仍然是一次待做的翻转。第 38 章是第九章，它写在这一页存在之后，也是照着规则写的：前置块声明 `kind: route`，不带任何报告或实验标记，slug 印在下面。别的都没变——第 27 到 37 章仍然把第一阶段的数借来当尺子，而借来的数仍然是报告里的数。把差别写在这里，比把它藏起来好：读者看到徽章时，应该知道它今天说的是「证据从哪里来」，不是「这一章有多可信」。

### 徽章与第一次翻转

D 即 `kind: demo`，M 即 `measured`，R 即 `route`。

| 章 | 今天的徽章 | 证据下限填上后 | 眼下能做的那次翻转 |
|---|---|---|---|
| 27 | D | M | 偏好对构建脚本，加上清单里的 `sft` 块 |
| 29 | D | M | 一份带四行数的 SFT 报告 |
| 30 | D | M | 一条在检查表上打过分的 LoRA 支路 |
| 31 | D | M | 一份在保留行上跑出来的检查表报告 |
| 33 | D | M | 一份 RL 报告：策略、参考、奖励模型、评论者 |
| 35 | D | R 或 M | `route` 今天改一行就够；M 要 rollout 与验证器 |
| 36 | D | M | 最后翻：至少两层有了报告 |
| 37 | D | M | 一个会失败的、后训练过的模型，每种失败一条探针 |
| 38 | R | M | 一份 SFT 报告、一份检查表、在保留行上打分 |

后来的版本靠证据翻这些章，方向有两个。证据下限被填上的章翻成 `measured`：`reports/` 里有那份报告，它的数配上 `kind = report` 的记录、来源路径和 sha256，前置块的 `evidence` 行写出报告名，正文把借来的尺子换成新的结果。还没跑的章翻成 `route`：它得已经写着「本仓库没有跑过」，得没有报告或实验标记，还得写在这一页上——九条 slug 为此整条印在这里。第 38 章在被写下的那天就声明了 `route`，那是已经做完的一次；它上面八章的翻转要等第二阶段，而第二阶段要跑什么，下一节列的就是。

## 在 TinyLLM 里看哪里

台账最后一列是一张缺席清单，而缺席比在场好查：查在场要读内容，查缺席只要 `test -e`。下面是一个第二阶段章节会点到的路径，以及每一条今天装着什么：

| 路径 | 今天装着什么 | 台账在等什么 |
|---|---|---|
| `tinyllm/` | 九个文件：`__init__` 加八个模块（`config`、`data`、`evaluate`、`lr`、`model`、`sample`、`tokenizer`、`train`） | `sft.py`——包里没有任何文件提到 SFT、奖励、偏好、验证器或 LoRA 适配器 |
| `scripts/` | `prep_corpus.py`、`make_tokenizer.py`、`export_bin.py`、`verify.sh` | `build_sft_data.py` |
| `configs/` | `a260k`、`b1m`、`c11m`、`d26m` 以及 `exp/lr3e-4`、`exp/lr1e-3` | `sft-c11m.yaml` |
| `data/manifest.json` | 模式 1：`dataset`、`total_rows`、`row_splits`、`reserved_rows_skipped`、`processed`、`tokenizers`、`scripts_sha256` | 一个 `sft` 块，写明偏好对文件及其哈希 |
| `data/processed/` | `val.jsonl` 与 `test.jsonl`——每行一篇故事，正是模板要的文本——加上三个文本文件 | 一份偏好对文件：提示、回答、掩码 |
| `tinyllm/evaluate.py` | `--split` 只收 `val` 或 `test`；打分的选择就这么多 | 一个检查表模式，或一位单独的评估器 |
| `runs/archive/c11m-v0.1.pt` | 本地检出里有，未入库，旁边有它的 `.sha256`——第二阶段的起点 | 无；这件工件第二阶段确实有 |
| `README.md` | 路线图那一行：第二阶段是将来工作，v0.1 不做 | 一行背后有报告撑着的路线图 |

其中三条缺席各值得一句话。第一条是 `tinyllm/sft.py`：它不是往现有文件里加一行，它是一位训练器，带着第 28 章那个目标函数所要求的掩码、循环和报告头。第二条是偏好对：第 32 章和第 34 章在自编的偏好对上算 Bradley–Terry 与 DPO 损失，仓库里一个偏好对文件也没有——任何格式都没有。第三条是模板：第 26 章的模板由本书 `experiments/` 里的 `E5_template_render.py` 渲染，TinyLLM 里没有任何东西提到对话模板，所以那批字符串要等构建脚本写出来才存在。第 29 章的四行报告、第 31 章的检查表、第 37 章的失败探针，都从这三件工件上读；它们没有一件能只建一半。

有两样东西确实在，值得点名，因为合起来它们才让第二阶段是加法而不是改写：`train.py` 已经收 `--init-from`，只装权重、优化器全新；`Llama.generate` 已经收 `temperature`、`top_k`、`top_p`。前一件是台账在等的那次 SFT 跑的起点；后一件是第 35 章那种组内相对 rollout 要用的采样器。两件都不是测量，也都不是奖励；两件都只能让「跑起来」变便宜，不能让「测过」变成真。

### 台账——九章 R 章

| 章 | slug | 书里今天的说法 | 证据下限（PLAN §13.2；前置块） | TinyLLM 里缺什么 |
|---|---|---|---|---|
| 27 | `where-sft-data-comes-from` | 三种偏好对来源——LIMA 的 {{num:lit.lima.examples}} 条人工例子、smol-smoltalk 的 {{num:lit.smoltalk.rows}} 行（训练 {{num:lit.smoltalk.train}} 行）、由语料派生出的模板对；许可与污染过滤；一个用训练行、把 {{num:splits.reserved.stories}} 条保留行留给评估的第二阶段方案 | `— (literature)`；`kind: demo` | 构建脚本；偏好对文件；清单里的 `sft` 块；写成代码的模板 |
| 29 | `what-a-real-sft-run-shows` | 一次 SFT 的日志会是什么样，以及第二阶段报告必须印的四行：偏好对上的 SFT 损失、留出指令上的 SFT 损失、微调前后的预训练验证损失、每行背后的掩码；把遗忘当成一个报出来的差值 | `— (literature)`；`kind: demo` | `tinyllm/sft.py`；`configs/sft-c11m.yaml`；任何一份 SFT 报告 |
| 30 | `when-lora-is-enough` | 秩 8 适配器的账：{{num:lora.c11m.params}} 个参数，占基座 {{num:lora.c11m.share}}%，可训练状态 {{num:lora.c11m.total_mb}} MB 对全量 {{num:lora.full.total_mb}} MB；包里零处提到 LoRA；契约写的是全量微调 | `— (literature)`；`kind: demo` | 适配器实现、适配器配置，以及一条用来对照的第二次 SFT |
| 31 | `evaluating-after-sft` | 两把标尺：故事标尺，加一份 {{num:eval.checklist.prompts}} 条的检查表（{{num:eval.checklist.format}} 条格式、{{num:eval.checklist.instruction}} 条指令、{{num:eval.checklist.refusal}} 条拒答）；污染控制；为什么验证损失判不了指令服从 | `— (literature)`；`kind: demo` | 检查表及其打分器；一个可打分的 SFT 模型；把 {{num:splits.reserved.stories}} 条保留行落成提示 |
| 33 | `ppo-and-the-kl-leash` | 手算截断与 KL 的玩具；内存里四份模型（{{num:ppo.four.mib}} MiB）；包里没有一处匹配 PPO、奖励、评论者、优势 | `— (literature)`；`kind: demo` | 策略、冻结参考、奖励模型、评论者；任何 RL 循环；偏好对 |
| 35 | `grpo-and-verifiable-rewards` | 手算组均值与离差、两种标准差约定下的优势、平坦的组；内存里三份模型（{{num:grpo.three.mib}} MiB）；仓库里没有验证器 | `— (literature)`；`kind: demo` | rollout 循环、验证程序、训练器——这里最便宜的缺口是一个 `checker`，不是模型 |
| 36 | `the-post-training-map` | 一个损失加一个层项；掩码决定数哪些位置（E6 的比值 {{num:e6.ratio}}）；每一层的内存代价用模型份数算；蒸馏在第一层进来 | `— (literature)`；`kind: demo` | SFT 之上每一层都缺：没有 `sft.py`，没有奖励模型，没有验证器，没有蒸馏代码 |
| 37 | `failure-modes-and-safety` | 一个既没有真伪项也没有服从项的损失，生出整张失败清单；E4 的下降 {{num:fm.e4.drop}} 与上升 {{num:fm.e4.rise}}；九行失败、今天能探的四行；验证与一次性测试 bpb 的差 | `— (literature)`；`kind: demo` | 一个会失败的后训练模型；奖励黑客、谄媚、啰嗦、过度拒答各自的探针 |
| 38 | `tinyllm-phase-2-route` | 路线本身，照计划写下的：用 `--init-from` 从 C-11M 起步，从语料派生的模板对，提示上的标签掩码，在保留行上评估，清单里加 `sft` 块；纯加法，不动第一阶段 | `TinyLLM-plan` v1.10 §6；`kind: route` | 三个文件（`sft.py`、`build_sft_data.py`、`sft-c11m.yaml`）全缺，以及那次让另外八章变成可测的运行 |

证据下限那一列是从计划的章表里抄来的：在工件存在之前，每一章 R 的格子里只有「文献」一个词。这就是台账的全部契约：R 章是证据下限格为空的那一章，格子在某份报告落地的那天被填上。计划写下的下限和这一列印的东西如果有一天不一致，改的应该是台账，不是把下限改小了。

## 动手环节

先是从 TinyLLM 检出里跑的三条只读命令，再从本书目录里跑一条。第一条数一数后训练各章讲的那些词在包里出现过几次：

```bash
grep -rnEi '\b(sft|reward|preference|checker|verifier|ppo|dpo|grpo|lora|adapter|critic|advantage)\b' tinyllm/ configs/ tests/ --include='*.py' --include='*.yaml' | wc -l
```

它印出 `0`。第二条问台账说缺的那三个文件在不在：

```bash
for f in tinyllm/sft.py scripts/build_sft_data.py configs/sft-c11m.yaml; do test -e "$f" && echo "present $f" || echo "absent $f"; done
```

它印出三行：

```text
absent tinyllm/sft.py
absent scripts/build_sft_data.py
absent configs/sft-c11m.yaml
```

第三条读清单，报出模式、有没有 `sft` 块、保留区间和跳过数：

```bash
python3 -c "import json; m=json.load(open('data/manifest.json')); print(m['schema'], 'sft' in m, m['row_splits']['reserved'], m['reserved_rows_skipped'])"
```

```text
1 False [5000, 10000] 5000
```

现在把台账从书本身重建一遍。这条命令读九个 slug 里已经存在的每一个的前置块，并数它里面有多少个不同的标记落到报告记录或实验记录：

```bash
python3 -c "import re,pathlib,tomllib;s='27 29 30 31 33 35 36 37 38'.split();n={r['key']:r for r in tomllib.loads(open('facts/numbers.toml').read())['number']};[print(c, re.search(r'kind: (\w+)',t:=next(pathlib.Path('src/en').glob(c+'-*/index.md')).read_text()).group(1), sum(1 for k in set(re.findall(r'\{\{num:([^}]+)\}\}',t)) if n.get(k,{}).get('kind') in ('report','experiment'))) for c in s if next(pathlib.Path('src/en').glob(c+'-*/index.md'), None)]"
```

```text
27 demo 1
29 demo 3
30 demo 2
31 demo 10
33 demo 1
35 demo 0
36 demo 1
37 demo 13
38 route 0
```

把第三列对着 G4 读。前八章是 `demo`：其中七章至少带一个报告或实验标记，第 35 章一个也不带。第九行是第 38 章，`route` 后面跟着 `0`——这正是 G4 要的那一对，别的写法就是门禁错误，不是文风问题。练习是挑一行——比如第 31 章，检查表那章——在纸上写出能把它那格填上的报告的头：配置哈希、清单 sha256、分词器 sha256、检查点 sha256、它打分用的切分、掩码。你填不出来的每一项，都是台账还缺的一件事实。

## 三条常见误解

**「路线章自己承认什么都没跑，所以它里面的数不用查。」** 承认正是那些数该查的理由。路线章只能印文献值和手算，别的都不能印；G4 机械地查这件事，台账点名下限。徽章买到的是在第一段里说「没有在这里跑过」的许可，不是把别章的测量当成本章结果的许可。

**「台账记的是这本书没测成的东西，写得好一点就测成了。」** 挂板上没有一条能靠写字修好。缺的那一列是并排检出里的一件工件——一个模块、一份配置、一个偏好对文件、一份报告——本书再使劲论证也造不出它。这本书该做的是把那件工件点名，好在它出现的那天，读者能核对主张，而不是相信章里的话。

**「`kind` 只是个标签，翻它改一个词就行。」** 把一章翻成 `route`，意味着它已经写着「没有在这里跑过」、并且不带报告或实验标记——而动手环节里的第三列说明九章里有七章带着。翻成 `measured` 是反方向的那次修订：报告得在，数字记录得是带 sha256 的 `report` 记录，`evidence` 行得写出报告名。徽章说的是 `facts/` 里的一条记录，不是作者有多自信。

### 自测

1. 用一句话写出 G4，并说明它的两半里，哪一半由这一页上的 slug 满足，哪一半由章自己的标记满足。
2. 第 30 章的 `evidence` 行写的是「文献」，为什么它还带报告类的标记？举出其中一个标记和它印出的数。
3. 第 35 章今天不带任何报告或实验标记。是什么拦住了后来的版本把它写成 `route`？那次修改之后，TinyLLM 里仍然缺什么？
4. 计划里某章的证据下限格写着 `— (literature)`。在格子能被换掉之前，`reports/` 里必须先出现什么？那天前置块里要写什么？
5. 说出第二阶段契约新加的三个文件，以及 TinyLLM 已经有、第二阶段要依赖的两个机制。

## 本篇用到的证据

| 数量 | 值 | 来源 |
|---|---|---|
| LIMA 的例子数 | {{num:lit.lima.examples}} | Zhou et al. 2023；第 27 章 |
| smol-smoltalk 总行数 / 训练行数 | {{num:lit.smoltalk.rows}} / {{num:lit.smoltalk.train}} | HuggingFaceTB/smol-smoltalk 数据集卡；第 27 章 |
| 留给第二阶段的保留行 | {{num:splits.reserved.stories}} | `reports/2026-03-21-splits.md`；第 13 章 |
| C-11M 参数数 | {{num:era_b.c11m.params}} | `reports/2026-04-25-c11m.md`；第 20 章 |
| LoRA 秩 8 适配器参数 / 占比 | {{num:lora.c11m.params}} / {{num:lora.c11m.share}}% | `facts/handcalc.toml`；第 30 章 |
| 适配器状态 / 全量微调状态 | {{num:lora.c11m.total_mb}} MB / {{num:lora.full.total_mb}} MB | `facts/handcalc.toml`；第 30 章 |
| 检查表条数（格式 / 指令 / 拒答） | {{num:eval.checklist.prompts}}（{{num:eval.checklist.format}} / {{num:eval.checklist.instruction}} / {{num:eval.checklist.refusal}}） | `facts/handcalc.toml`；第 31 章 |
| E6 掩码均值之比 | {{num:e6.ratio}} | `facts/handcalc.toml`；第 28 章 |
| C-11M 四份 / 三份拷贝 | {{num:ppo.four.mib}} / {{num:grpo.three.mib}} MiB | `facts/handcalc.toml`；第 33、35 章 |
| E4 下降 / 上升 | {{num:fm.e4.drop}} / {{num:fm.e4.rise}} | `facts/handcalc.toml`；第 37 章 |
| 一次性验证/测试之差 | {{num:test.c11m.bpb_delta}} | `reports/2026-11-07-test-once.md`；第 31 章 |