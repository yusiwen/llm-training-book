<!--
status: draft
kind: demo
evidence: facts/numbers.toml; facts/handcalc.toml
-->

# 附录 D · 数据来源

## 问题

这本书里的每一个数字从哪里来？读者怎样核对：页面印出来的值，是否仍然等于它声称的那个文件里的内容？

每一个数字都先记进事实文件，正文只用 `num:` 标记引用它；构建时把标记展开成记录里的字符串，所以两个语种、同一数量的每一次出现都不会互相打架。本附录是这些记录的完整账本，由 `facts/numbers.toml` 和 `facts/handcalc.toml` 生成。它不是挑出来的有趣数值，也不是手打出来的：脚本读两个事实文件，把每一行印出来；门禁只要发现页面和重新生成的结果差一个字节，就拒绝这一页。读者因此拿到一本收据簿，可以把任何一个数追回到 TinyLLM 仓库里一份带日期的文件、本仓库的一页实验、一篇论文，或者附录 B 的一次铅笔算术。

## 先建立直觉

想象一个包裹站：每一件离开柜台的箱子都贴一张运单。运单上有五样东西：箱子叫什么、里面是什么、属于四类里的哪一类、从哪里来，以及那份清单的一个短指纹。包裹站不靠工人记箱子内容，它从账本打印运单；开门之前，第二个职员把账本和货架重新对一遍。有人手改了运单，门就不会开。

本附录就是这个形状。每个数字是一件箱子：键是各章称呼它的名字；值是页面一个字不差印出来的字符串；类型说明它是哪一类证据产生的；来源写清从哪里读到这个值；指纹是 SHA-256 摘要的短形式，指明读的是该来源的哪些字节。仓库有四个抽屉：

- **report（报告）**：来自并排的 TinyLLM 检出里的文件——`reports/` 下带日期的报告、配置，或 `docs/` 下的说明。路径相对那个检出，摘要算的是那个文件的字节。
- **experiment（实验）**：来自 `facts/experiments/` 下的一页，记录本书六个实验脚本（E1–E6）之一或某个图形实验（如第 2 章的词元计数）的运行。
- **literature（文献）**：引自具名的论文或数据集卡片。两个仓库都没法给论文重新算哈希，所以这类行没有摘要；它们的核对靠章节的引用块和读者本人。
- **handcalc（手算）**：附录 B 的算术，记在 `facts/handcalc.toml`。它们是铅笔算出来的值，不是测量，也没有摘要。

行按章分组，因为数字是在章里承担论证的。想核对第 20 章的 C-11M 对比，就能在同一处找到那一章用到的全部数值，以及背后一串报告。读一行要横着看：键、值、类型、来源、摘要。如果同一个值还出现在图上，图的标签由门禁 G8 拿同一份事实文件核对；如果出现在正文里，G3 要求它必须是标记。这本书不允许任何一个小数只活在一个地方。

章节顺序也说明了表的读法：四节按证据类型排，不按来源排。一本书先按章组织，读者关心的是"第 20 章这个数从哪来"，而不是"这份报告一共被引用了多少次"；同一份报告里几条数值分散在各自被使用的章里，恰好提醒读者一个文件可以支撑好几个论证。若想反过来按文件查，最后一列和来源列就是索引：把来源相同的行挑出来，就是那份文件在这本书里的全部足迹。摘要前缀相同的行必然来自同一份字节相同的文件；前缀不同，则至少有一行指向了另一份文件或另一个版本。

真正核对一个数可以走三步。先在章节里看到标记，找到它的键；到本附录按章找到那一行，看类型和来源；再到来源文件里找那个值，报告行还可以直接用 `sha256sum` 算出摘要，和 `facts/numbers.toml` 里的完整摘要比对。三步里任何一步对不上，说明书里印出的东西和证据之间有一处已经松动，值得停下来查清是哪一步变了。这个流程对两个语种一样，因为表里的键、值、类型和来源都不翻译，只有标题和表头换成了中文。

## 公式

一条来源记录是一个五元组

$$
\mathrm{row} = (k,\\; v,\\; \kappa,\\; s,\\; h_{12})
$$

其中 $k$ 是键（标记里 `num:` 后面那串字符），$v$ 是事实文件里记录的、按原样印出的值，$\kappa \in \\{\text{report}, \text{experiment}, \text{literature}, \text{handcalc}\\}$ 是类型，$s$ 是来源字符串；$h_{12}$ 在类型为 report 时是所记 SHA-256 摘要的前 12 个十六进制数字，其余三类这一格是破折号。完整的 64 位摘要留在 `facts/numbers.toml` 里，不印在这一页：12 位够肉眼比对，`scripts/check-numbers.py` 比的是全部 64 位。

拿一条记录看。A-260K 在基线报告上的验证损失是 {{num:era_a.a260k.val_loss}} 纳特每词元。它的键是 `era_a.a260k.val_loss`，值是 `1.683051`，类型 report，来源 `reports/2024-05-25-a260k-baseline.md`，摘要以 `bb3ab2839f29` 开头；下面的表在报告部分的第 0 章组里就是这一行。到 `facts/numbers.toml` 里查这个键，五个字段都在，而且能看到完整摘要。改动那份报告里的一个字符，`check-numbers.py` 重算哈希就会失败；改了事实文件里的值却忘了重新生成这一页，门禁的逐字节比对就会失败。手算行同理，只是没有哈希：玩具表走一步之前的损失是 {{num:toy4.loss_before}} 纳特，键 `toy4.loss_before`，来源 `facts/handcalc.toml`，`check-numbers.py` 要求它和同键的 `[[calc]]` 记录一致。文献行的值甚至可以是不能当数来算的字符串：LIMA 的 arXiv 编号在值格里写作 `2305.11206`，它是引用，不是测量。

为什么非要留摘要？键和值说明书里声称了什么；来源和摘要说明这句话是从哪个文件的哪些字节取来的。报告以后可能被改——修个错字、重排一张表——摘要就是这本书发现"一个印出来的数背后的证据已经换了一份"的办法。它不说明实验设计得好、损失能泛化、或者文件是最新的。它钉住的是来源，这是一件具体、可核对的事。还有一层要讲清楚：值按记录里的字符串原样印出，逗号也是字符串的一部分，生成器不会替它重新格式化，也不会把它变成另一种写法。所以表里的 `6,553,600,000` 和记录里的 `6,553,600,000` 一定一致，不会出现一个带千分位、一个不带的情况。

## 在 TinyLLM 里看哪里

账本在书这边，指向的证据大多在 TinyLLM 那边。链条经过六个文件。

| 路径 | 里面是什么 | 谁检查 |
|---|---|---|
| `facts/numbers.toml` | `[[number]]` 记录：键、值、类型、来源、sha256、章、可选 note | `check-numbers.py`；门禁 G3 |
| `facts/handcalc.toml` | `[[calc]]` 记录：键、值、章、note | `check-numbers.py`；门禁 G3 |
| `facts/experiments/` | 本书实验页 E1–E6 及图形实验页 | `check-numbers.py` 的实验行 |
| `scripts/check-numbers.py` | 对报告来源重算哈希、查值是否在文中、核对实验与手算行 | `verify.sh` 的 number sources 步骤 |
| `scripts/gen_appendix_d.py` | 从两个事实文件生成本页的表格 | `verify.sh` 的 appendix d 步骤 |
| `../TinyLLM/reports/`、`configs/`、`docs/` | 报告行指名的来源文件 | `check-numbers.py` 对其哈希 |

报告行叫 report，是因为这一类从带日期的报告开始，但来源一列显示它也覆盖 `configs/a260k.yaml` 和 `docs/data-notes.md` 这样的说明。规则不是"文件必须在 reports/ 下"，而是"文件在 TinyLLM 检出里、字节被哈希、记录的值能在它正文里找到"。`docs/data-migration.md` 算 report 来源的理由和一份带日期的报告相同：它是这个被测项目留下的带日期的产物，钉住一个值。第 15 章讲项目自己的门禁，包括配置哈希和报告表头怎么工作；本附录是把那个项目的各个表面串起来的总索引，不是把其中某一条再讲一遍。

书这边，`scripts/check-numbers.py` 只有在兄弟目录 `../TinyLLM` 存在时才核对报告行。在没有兄弟目录的排练克隆里，这一步仍然检查每条记录的字段形状、实验页和手算匹配，并印一行说明报告来源没有重算；`verify.sh` 在这种情况下会自动传 `--allow-missing-sibling`。附录 D 的检查没有这个依赖：它只读两个事实文件和两页正文，任何只有裸 `python3` 的克隆都能跑。

还有一点和生成器的位置有关：它不是只属于英文页的脚本，也不是只属于中文页的脚本。它住在 `scripts/` 下，和门禁、数字展开、图形构建并列；`verify.sh` 在门禁之前调用它一次，对每个已经存在的语种页做比较。英文页先落地时，中文页还不存在，检查会印一行 pending 并放行，等中文页落地后两页就一起被逐字节检查。这个安排和 G2 允许一个待补齐章节的规则一致：页数可以不齐，已存在页的正文不能和事实文件分家。

## 动手环节

两条命令足够读账本、并证明页面没有偏离。都在书仓库根目录运行。第一条印计数：

```
python3 scripts/gen_appendix_d.py --stats
```

在当前事实文件上的输出：

```
appendix D: 747 rows — 233 report, 32 experiment, 6 literature, 476 handcalc
chapters: 36 (ch0–37)
sources: 23 report, 4 experiment, 6 literature
```

第一行是按类型分的全部账本。第二行数的是至少贡献一行记录的章：38 个编号章里有 36 个；第 29 章和第 36 章是示意性的文献章，没有事实记录。第三行是每类来源的个数——报告行对应 TinyLLM 检出里的 23 个文件，实验行对应 4 页实验，文献行对应 6 部引用作品。

第二条命令是 `verify.sh` 在门禁之前作为单独一步跑的漂移检查：

```
python3 scripts/gen_appendix_d.py --check
```

在完整的检出上它会印：

```
appendix D: en table matches facts
appendix D: zh table matches facts
```

它在内存里重新生成每个语种的块，和页面在 `<!-- BEGIN GENERATED: provenance -->` 与 `<!-- END GENERATED: provenance -->` 两行标记之间的块逐字节比较。任何差异——改过的值、换过的行序、缺掉的章、多出来的空格——都会印出 unified diff 并以非零退出。两个语种带的是同样的行、同样的顺序；只有小节标题和表头译成了中文。要改表，就改事实文件，然后运行 `python3 scripts/gen_appendix_d.py --lang en --write`，再对 `--lang zh` 做一次；永远不要手改单元格。中文页还没落地时，`--check` 会为它印一行 pending，只检查英文页。

生成的表如下。

<!-- BEGIN GENERATED: provenance -->

### 报告数字——346 行

#### 第 0 章——12 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `era_a.a260k.iters` | `100,000` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.a260k.params` | `260,032` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.a260k.train_tokens` | `6,553,600,000` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.a260k.val_loss` | `1.683051` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.a260k.val_ppl` | `5.38195` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.gate.smoke_loss` | `4.853927` | report | `reports/2024-06-22-gate.md` | `674b47e213b7` |
| `era_a.gate.tests` | `48` | report | `reports/2024-06-22-gate.md` | `674b47e213b7` |
| `era_a.gate.wall_seconds` | `9.6` | report | `reports/2024-06-22-gate.md` | `674b47e213b7` |
| `era_a.tok512.tokens_per_byte` | `0.369689` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.tok512.vocab` | `512` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.val.bytes` | `19,092,678` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.val.tokens` | `7,058,360` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |

#### 第 1 章——4 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `c11m.samples.max_new_tokens` | `128` | report | `reports/2026-07-25-samples.md` | `70f79d9fd31d` |
| `c11m.samples.seed_base` | `1234` | report | `reports/2026-07-25-samples.md` | `70f79d9fd31d` |
| `c11m.samples.temperature` | `1.0` | report | `reports/2026-07-25-samples.md` | `70f79d9fd31d` |
| `c11m.samples.top_p` | `0.9` | report | `reports/2026-07-25-samples.md` | `70f79d9fd31d` |

#### 第 2 章——4 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `era_b.tok2048.byte_pieces` | `256` | report | `docs/data-migration.md` | `489fe51dea6e` |
| `era_b.tok2048.merges` | `1,789` | report | `docs/data-migration.md` | `489fe51dea6e` |
| `tokenizer.tok2048.vocab` | `2048` | report | `docs/tokenizer.md` | `bdbb233c2ec2` |
| `tokenizer.tok512.vocab` | `512` | report | `docs/tokenizer.md` | `bdbb233c2ec2` |

#### 第 6 章——12 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `cmp.a260k.bin1` | `1.417893` | report | `reports/2026-04-18-a260k-gpt4clean.md` | `f65a70055933` |
| `cmp.a260k.bin2` | `1.588661` | report | `reports/2026-04-18-a260k-gpt4clean.md` | `f65a70055933` |
| `cmp.a260k.bin3` | `1.757544` | report | `reports/2026-04-18-a260k-gpt4clean.md` | `f65a70055933` |
| `cmp.a260k.targets` | `2,851,445` | report | `reports/2026-04-18-a260k-gpt4clean.md` | `f65a70055933` |
| `cmp.a260k.val_loss` | `1.574107` | report | `reports/2026-05-06-compare.md` | `4a10410595b4` |
| `cmp.a260k.val_ppl` | `4.826432` | report | `reports/2026-05-06-compare.md` | `4a10410595b4` |
| `cmp.a260k.windows` | `10,610` | report | `reports/2026-05-06-compare.md` | `4a10410595b4` |
| `cmp.c11m.targets` | `2,174,207` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `cmp.c11m.tokens` | `2,184,469` | report | `reports/2026-05-06-compare.md` | `4a10410595b4` |
| `cmp.c11m.windows` | `10,262` | report | `reports/2026-05-06-compare.md` | `4a10410595b4` |
| `cmp.delta_bpb` | `0.372549` | report | `reports/2026-05-06-compare.md` | `4a10410595b4` |
| `cmp.factor` | `1.85` | report | `reports/2026-05-06-compare.md` | `4a10410595b4` |

#### 第 8 章——3 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `era_a.a260k.grad_clip` | `1.0` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.lr` | `1.0e-3` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.warmup_iters` | `1000` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |

#### 第 9 章——12 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `era_a.a260k.batch_size` | `128` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.beta1` | `0.9` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.beta2` | `0.99` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.block_size` | `512` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.eval_interval` | `5000` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.log_interval` | `50` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.min_lr_ratio` | `0.1` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.ms_per_iter` | `106.55` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.a260k.seed` | `1234` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.tok_per_s` | `615,081` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.a260k.wall` | `2 h 57 min 34 s` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.a260k.weight_decay` | `0.01` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |

#### 第 10 章——13 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `exp.lr_sweep.bpb_1e3` | `1.079104` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.bpb_3e4` | `1.356518` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.delta_bpb` | `0.277` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.eval_interval` | `500` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.loss_1e3` | `2.023260` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.loss_3e4` | `2.543396` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.ppl_1e3` | `7.5629` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.ppl_3e4` | `12.7228` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.seed` | `1234` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.steps` | `3,000` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.train_1e3` | `2.080755` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.train_3e4` | `2.592699` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.warmup` | `100` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |

#### 第 12 章——21 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `data.corpus.bytes` | `672825299` | report | `data/manifest.json` | `613d0e42c624` |
| `notes.leak.dropped` | `6,601` | report | `docs/data-notes.md` | `3eb238330d3f` |
| `notes.probe.max_run` | `35` | report | `docs/data-notes.md` | `3eb238330d3f` |
| `notes.probe.min_run` | `12` | report | `docs/data-notes.md` | `3eb238330d3f` |
| `notes.probe.samples` | `6` | report | `docs/data-notes.md` | `3eb238330d3f` |
| `notes.train.stories` | `2,112,888` | report | `docs/data-notes.md` | `3eb238330d3f` |
| `notes.val.stories` | `21,990` | report | `docs/data-notes.md` | `3eb238330d3f` |
| `splits.reserved.stories` | `5,000` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.test.bytes` | `4,041,951` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.test.stories` | `5,000` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.test.tokens` | `1,443,529` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.test.tpb` | `0.357137` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.total.rows` | `2,732,634` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.train.bytes` | `2,177,189,749` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.train.stories` | `2,712,634` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.train.tokens` | `776,287,417` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.train.tpb` | `0.356555` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.val.bytes` | `8,034,331` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.val.stories` | `10,000` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.val.tokens` | `2,862,055` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.val.tpb` | `0.356228` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |

#### 第 13 章——15 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `splits.reserved.end` | `9,999` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.reserved.start` | `5,000` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.test.end` | `4,999` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.train.end` | `2,732,633` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.train.start` | `20,000` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.val.end` | `19,999` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.val.start` | `10,000` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `test.a260k.loss` | `1.582209` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.a260k.ppl` | `4.865694` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.a260k.scored_targets` | `1,438,197` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.a260k.windows` | `5,332` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.c11m.ppl` | `3.070913` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.c11m.scored_targets` | `1,094,958` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.c11m.tokens` | `1,100,097` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.c11m.windows` | `5,139` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |

#### 第 15 章——5 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `gate.clean_clone.manifest_files` | `22` | report | `reports/2026-10-17-gate.md` | `cfa787aa405f` |
| `gate.v0_1.smoke_loss` | `4.853927` | report | `reports/gate-v0.1.md` | `1223d580ee0c` |
| `gate.v0_1.tests_passed` | `62` | report | `reports/gate-v0.1.md` | `1223d580ee0c` |
| `gate.v0_1.tests_skipped` | `4` | report | `reports/gate-v0.1.md` | `1223d580ee0c` |
| `gate.v0_1.wall_seconds` | `9.34` | report | `reports/gate-v0.1.md` | `1223d580ee0c` |

#### 第 16 章——1 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `era_a.a260k.dropout` | `0.05` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |

#### 第 17 章——1 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `era_a.a260k.rope_theta` | `10000.0` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |

#### 第 18 章——1 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `era_a.a260k.rmsnorm_eps` | `1.0e-6` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |

#### 第 19 章——7 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `era_b.a260k_clean.val_bpb` | `0.808979` | report | `reports/2026-04-18-a260k-gpt4clean.md` | `f65a70055933` |
| `era_b.c11m.ckpt_mb` | `131` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `era_b.c11m.params` | `11,408,256` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `era_b.c11m.tokens_per_byte` | `0.271892` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `era_b.c11m.val_bpb` | `0.436430` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `era_b.c11m.val_loss` | `1.112613` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `era_b.c11m.val_ppl` | `3.042297` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |

#### 第 20 章——40 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `cmp.c11m.bin1` | `1.077903` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `cmp.c11m.bin2` | `1.122389` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `cmp.c11m.bin3` | `1.166630` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `d26m.bin1` | `1.081654` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.bin2` | `1.132562` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.bin3` | `1.187084` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.ckpt_mb` | `298` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.final_loss` | `1.111429` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.ms_iter` | `217.6` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.params` | `25,960,960` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.peak_gb` | `5.647` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.steps` | `15250` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.tflops` | `23.444` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.tok_s` | `150,509` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.tokens` | `499,712,000` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.val_bpb` | `0.439991` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.val_loss` | `1.121691` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.val_ppl` | `3.070040` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.wall_inloop_s` | `3,320.14` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m_0p5b.base_heldout` | `1.227991` | report | `reports/2026-12-23-sft-d26m-100k-probe.md` | `73c5850fe479` |
| `d26m_1b.base_heldout` | `1.160908` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.final_loss` | `0.961533` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.steps` | `30,500` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.tok_s` | `151,737` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.tokens` | `999,424,000` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.val_bpb` | `0.409138` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.val_loss` | `1.043035` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.val_ppl` | `2.837817` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.wall_h` | `1.83` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.wall_s` | `6586.5` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_2b.base_heldout` | `1.118457` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.final_loss` | `0.950300` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.steps` | `61,000` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.tok_s` | `152,663` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.tokens` | `1,998,848,000` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.val_bpb` | `0.385990` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.val_loss` | `0.984023` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.val_ppl` | `2.675197` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.wall_h` | `3.64` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.wall_s` | `13093.2` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |

#### 第 21 章——30 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `dev.2080ti.ms_iter` | `63.57` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.2080ti.tok_s` | `1,030,938` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.2080ti.val_loss` | `1.683172` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.2080ti.val_ppl` | `5.382603` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.a2000.ms_iter` | `105.97` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.delta.bpb_2080` | `0.000065` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.delta.bpb_gb10` | `0.001226` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.delta.loss_2080` | `0.000121` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.delta.loss_gb10` | `0.002298` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.delta.ppl_2080` | `0.000652` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.factor.2080_vs_a2000` | `1.68` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.factor.gb10_vs_2080ti` | `1.49` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.factor.gb10_vs_a2000` | `1.13` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.gb10.ckpt_mb` | `3.1` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.gb10.ms_iter` | `94.56` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.gb10.peak_gb` | `1.610` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.gb10.smoke_loss` | `4.854008` | report | `reports/2025-10-18-gb10-smoke.md` | `766e1e714571` |
| `dev.gb10.tok_s` | `692,512` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.gb10.val_bpb` | `0.898879` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.gb10.val_loss` | `1.685349` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.gb10.val_ppl` | `5.394334` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.gb10.wall_inloop_s` | `9,463.52` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.rel_2080_pct` | `0.007` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.rel_gb10_pct` | `0.1` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.tokens_per_iter` | `65,536` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `era_a.a260k.val_bpb.2080ti` | `0.897718` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `era_a.a260k.val_bpb.a2000` | `0.897654` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.gate.bpb_target` | `0.70` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `era_a.val.targets` | `7,034,420` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.val.windows` | `23,940` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |

#### 第 22 章——43 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `compile.a260k.compiled_ms` | `52.78` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.a260k.compiled_tok_s` | `1,241,726` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.a260k.eager_ms` | `92.94` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.a260k.eager_tok_s` | `705,172` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.a260k.peak_compiled_gb` | `0.998` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.a260k.peak_eager_gb` | `1.610` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.a260k.speedup` | `1.76` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.a260k.total_compiled_s` | `25.67` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.a260k.total_eager_s` | `19.07` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.compiled_ms` | `41.96` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.compiled_tok_s` | `780,961` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.eager_ms` | `94.79` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.eager_tok_s` | `345,686` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.peak_compiled_gb` | `1.339` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.peak_eager_gb` | `2.231` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.speedup` | `2.26` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.total_compiled_s` | `21.02` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.total_eager_s` | `19.48` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.compiled_ms` | `114.44` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.compiled_tok_s` | `286,333` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.eager_ms` | `275.32` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.eager_tok_s` | `119,018` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.peak_compiled_gb` | `3.339` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.peak_eager_gb` | `5.277` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.speedup` | `2.41` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.total_compiled_s` | `32.86` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.total_eager_s` | `55.63` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.compiled_ms` | `206.40` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.compiled_tok_s` | `158,758` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.eager_ms` | `479.97` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.eager_tok_s` | `68,271` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.peak_compiled_gb` | `5.647` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.peak_eager_gb` | `8.734` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.speedup` | `2.33` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.total_compiled_s` | `53.44` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.total_eager_s` | `96.58` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `tput2080.elapsed_s` | `30.90` | report | `reports/2025-07-15-throughput-2080ti.md` | `d345a13f7fbd` |
| `tput2080.final_loss` | `6.238877` | report | `reports/2025-07-15-throughput-2080ti.md` | `d345a13f7fbd` |
| `tput2080.ms_iter` | `61.8` | report | `reports/2025-07-15-throughput-2080ti.md` | `d345a13f7fbd` |
| `tput2080.peak_gb` | `1.675` | report | `reports/2025-07-15-throughput-2080ti.md` | `d345a13f7fbd` |
| `tput2080.steps` | `500` | report | `reports/2025-07-15-throughput-2080ti.md` | `d345a13f7fbd` |
| `tput2080.tflops` | `1.6545` | report | `reports/2025-07-15-throughput-2080ti.md` | `d345a13f7fbd` |
| `tput2080.tok_s` | `1,060,460` | report | `reports/2025-07-15-throughput-2080ti.md` | `d345a13f7fbd` |

#### 第 24 章——26 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `probe.a260k.matched` | `6` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.max` | `35` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.mean` | `20.33` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.min` | `12` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.n` | `8` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.p1` | `35` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.p2` | `22` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.p3` | `22` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.p4` | `15` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.p5` | `16` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.p6` | `12` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.samples` | `6` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.train_tokens` | `698,220,094` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.c11m.matched` | `6` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.max` | `34` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.max_new` | `128` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.mean` | `28.17` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.n` | `8` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.p1` | `32` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.p2` | `33` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.p3` | `25` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.p4` | `23` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.p5` | `22` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.p6` | `34` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.samples` | `6` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.train_tokens` | `592,119,157` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |

#### 第 29 章——55 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `sft.base.heldout` | `1.246891` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.d1.delta_forget` | `+0.004114` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.dev` | `1.0286` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.final_loss` | `1.0509` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.first_loss` | `1.2374` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.heldout` | `1.052300` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.d1.mean_loss` | `1.0294` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.ppl` | `2.86` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.reduction` | `15.6` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.steps` | `3124` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.val_bpb` | `0.440544` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.val_loss` | `1.1231` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.wall_s` | `1431.3` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d2a.dev` | `1.0379` | report | `reports/2026-12-23-sft-c11m-100k-lr2e.md` | `ca4bd3dc563b` |
| `sft.d2a.final_loss` | `1.0424` | report | `reports/2026-12-23-sft-c11m-100k-lr2e.md` | `ca4bd3dc563b` |
| `sft.d2a.mean_loss` | `1.0391` | report | `reports/2026-12-23-sft-c11m-100k-lr2e.md` | `ca4bd3dc563b` |
| `sft.d2a.wall_s` | `1434.9` | report | `reports/2026-12-23-sft-c11m-100k-lr2e.md` | `ca4bd3dc563b` |
| `sft.d2b.dev` | `1.0382` | report | `reports/2026-12-23-sft-c11m-100k-e4.md` | `15d38869c7cc` |
| `sft.d2b.final_loss` | `0.9188` | report | `reports/2026-12-23-sft-c11m-100k-e4.md` | `15d38869c7cc` |
| `sft.d2b.steps` | `6248` | report | `reports/2026-12-23-sft-c11m-100k-e4.md` | `15d38869c7cc` |
| `sft.d2b.wall_s` | `2869.0` | report | `reports/2026-12-23-sft-c11m-100k-e4.md` | `15d38869c7cc` |
| `sft.decomp.base_format` | `0.1334` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.decomp.base_story` | `1.1135` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.decomp.base_tok1` | `7.8044` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.decomp.d1_story` | `1.0260` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.decomp.r0_format` | `0.0277` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.decomp.r0_story` | `1.0361` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.decomp.r0_tok1` | `0.2782` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.decomp.s2_format` | `0.0253` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.decomp.s2_story` | `0.9220` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.lambda1.delta_forget` | `+0.004685` | report | `reports/2026-12-23-sft-c11m-lambda01.md` | `99e2bccf4076` |
| `sft.lambda1.heldout` | `1.0635` | report | `reports/2026-12-23-sft-c11m-lambda01.md` | `99e2bccf4076` |
| `sft.lambda1.reduction` | `14.7` | report | `reports/2026-12-23-sft-c11m-lambda01.md` | `99e2bccf4076` |
| `sft.lambda1.val_bpb` | `0.441115` | report | `reports/2026-12-23-sft-c11m-lambda01.md` | `99e2bccf4076` |
| `sft.lambda1.wall_s` | `334.9` | report | `reports/2026-12-23-sft-c11m-lambda01.md` | `99e2bccf4076` |
| `sft.probe.delta_forget` | `+0.006773` | report | `reports/2026-12-23-sft-d26m-100k-probe.md` | `73c5850fe479` |
| `sft.probe.dev` | `1.0376` | report | `reports/2026-12-23-sft-d26m-100k-probe.md` | `73c5850fe479` |
| `sft.probe.final_loss` | `1.0343` | report | `reports/2026-12-23-sft-d26m-100k-probe.md` | `73c5850fe479` |
| `sft.probe.heldout` | `1.0641` | report | `reports/2026-12-23-sft-d26m-100k-probe.md` | `73c5850fe479` |
| `sft.probe.reduction` | `13.3` | report | `reports/2026-12-23-sft-d26m-100k-probe.md` | `73c5850fe479` |
| `sft.probe.val_bpb` | `0.446764` | report | `reports/2026-12-23-sft-d26m-100k-probe.md` | `73c5850fe479` |
| `sft.probe.wall_s` | `1700.4` | report | `reports/2026-12-23-sft-d26m-100k-probe.md` | `73c5850fe479` |
| `sft.r0.delta_forget` | `+0.005745` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.final_loss` | `0.9954` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.first_loss` | `1.2451` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.heldout` | `1.063760` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.r0.mean_loss` | `1.0253` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.ppl` | `2.90` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.reduction` | `14.7` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.steps` | `624` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.val_bpb` | `0.442175` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.val_loss` | `1.1273` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.wall_s` | `307.0` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.s1.heldout` | `0.998195` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.s2.heldout` | `0.947252` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |

#### 第 30 章——6 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `lora.run.adapter_bytes` | `605523` | report | `reports/2026-12-27-sft-c11m-100k-lora.md` | `47237de92bcc` |
| `lora.run.delta_forget` | `+0.001824` | report | `reports/2026-12-27-sft-c11m-100k-lora.md` | `47237de92bcc` |
| `lora.run.heldout` | `1.0561` | report | `reports/2026-12-27-sft-c11m-100k-lora.md` | `47237de92bcc` |
| `lora.run.reduction` | `15.3` | report | `reports/2026-12-27-sft-c11m-100k-lora.md` | `47237de92bcc` |
| `lora.run.val_bpb` | `0.438254` | report | `reports/2026-12-27-sft-c11m-100k-lora.md` | `47237de92bcc` |
| `lora.run.wall_s` | `1519.7` | report | `reports/2026-12-27-sft-c11m-100k-lora.md` | `47237de92bcc` |

#### 第 31 章——5 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `test.a260k.bpb` | `0.815216` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.a260k.bpb_delta` | `0.006237` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.c11m.bpb` | `0.440552` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.c11m.bpb_delta` | `0.004122` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.c11m.loss` | `1.121975` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |

#### 第 38 章——18 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `sft.s1.delta_forget` | `+0.009224` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s1.dev` | `0.9680` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s1.final_loss` | `0.9667` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s1.first_loss` | `1.1354` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s1.mean_loss` | `0.9579` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s1.ppl` | `2.71` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s1.reduction` | `19.9` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s1.val_bpb` | `0.418362` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s1.wall_s` | `1700.7` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s2.delta_forget` | `+0.011021` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |
| `sft.s2.dev` | `0.9120` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |
| `sft.s2.final_loss` | `0.8968` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |
| `sft.s2.first_loss` | `1.0869` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |
| `sft.s2.mean_loss` | `0.8966` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |
| `sft.s2.ppl` | `2.58` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |
| `sft.s2.reduction` | `24.0` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |
| `sft.s2.val_bpb` | `0.397011` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |
| `sft.s2.wall_s` | `1700.0` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |

#### 第 39 章——12 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `p3.recipeM.bpb` | `0.402803` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.delta` | `+0.0237` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.improved` | `1` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.loss` | `0.9692` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.overall` | `0.3225` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.s2` | `0.2988` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.subject` | `+0.1950` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.target` | `+0.0450` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.three` | `+0.0000` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.two` | `-0.1450` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.wall` | `4021.9` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.worst` | `-0.1450` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |

### 实验数字——158 行

#### 第 1 章——5 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `fig_01_1.step1.top1_p` | `0.94` | experiment | `facts/experiments/01-1-next-token.md` | `—` |
| `fig_01_1.step1.top2_p` | `0.06` | experiment | `facts/experiments/01-1-next-token.md` | `—` |
| `fig_01_1.step2.top1_p` | `0.73` | experiment | `facts/experiments/01-1-next-token.md` | `—` |
| `fig_01_1.step2.top2_p` | `0.23` | experiment | `facts/experiments/01-1-next-token.md` | `—` |
| `fig_01_1.step2.top3_p` | `0.03` | experiment | `facts/experiments/01-1-next-token.md` | `—` |

#### 第 2 章——5 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `fig_02_1.chars` | `48` | experiment | `facts/experiments/02-1-tokenize.md` | `—` |
| `fig_02_1.tok2048.pieces` | `13` | experiment | `facts/experiments/02-1-tokenize.md` | `—` |
| `fig_02_1.tok2048.unk_cafe` | `0` | experiment | `facts/experiments/02-1-tokenize.md` | `—` |
| `fig_02_1.tok512.pieces` | `16` | experiment | `facts/experiments/02-1-tokenize.md` | `—` |
| `fig_02_1.tok512.unk_cafe` | `2` | experiment | `facts/experiments/02-1-tokenize.md` | `—` |

#### 第 25 章——5 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `fig_25_1.eos_p_max` | `0.0022` | experiment | `facts/experiments/E3.md` | `—` |
| `fig_25_1.first_p` | `0.1421` | experiment | `facts/experiments/E3.md` | `—` |
| `fig_25_1.p_max` | `0.8191` | experiment | `facts/experiments/E3.md` | `—` |
| `fig_25_1.p_min` | `0.1106` | experiment | `facts/experiments/E3.md` | `—` |
| `fig_25_1.tokens` | `32` | experiment | `facts/experiments/E3.md` | `—` |

#### 第 26 章——17 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `fig_26_1.id.1` | `1` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.1975` | `1975` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.1979` | `1979` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.1983` | `1983` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.1984` | `1984` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.2` | `2` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.2008` | `2008` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.2030` | `2030` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.2033` | `2033` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.285` | `285` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.296` | `296` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.309` | `309` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.316` | `316` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.388` | `388` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.561` | `561` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.651` | `651` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.714` | `714` | experiment | `facts/experiments/E5.md` | `—` |

#### 第 27 章——10 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `sft.data.dev_pairs` | `1,000` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.data.heldout_dropped` | `188` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.data.heldout_pairs` | `4,812` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.data.heldout_scored` | `981,825` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.data.pairs100k` | `100,000` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.data.pairs20k` | `20,000` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.data.scored100k` | `20,447,738` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.data.scored20k` | `4,078,192` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.template.sha256` | `82d82d55ca28651409a480ce5275ea16ec596fb1dc01a9a7fd06585a2b159ae9` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.template.version` | `1` | experiment | `facts/experiments/E7.md` | `—` |

#### 第 28 章——3 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `sft.mask.prompt` | `16` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.mask.response` | `5` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.mask.total` | `21` | experiment | `facts/experiments/E7.md` | `—` |

#### 第 30 章——5 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `lora.run.bar` | `1.1496` | experiment | `facts/experiments/E10.md` | `—` |
| `lora.run.checklist` | `12/12` | experiment | `facts/experiments/E10.md` | `—` |
| `lora.run.full_reduction` | `15.6` | experiment | `facts/experiments/E10.md` | `—` |
| `lora.run.margin` | `+0.0935` | experiment | `facts/experiments/E10.md` | `—` |
| `lora.run.recovered` | `98.0` | experiment | `facts/experiments/E10.md` | `—` |

#### 第 31 章——1 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `sft.checklist.pass_rows` | `12/12` | experiment | `facts/experiments/E7.md` | `—` |

#### 第 39 章——107 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `p3.data.dev` | `1,000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.data.heldout` | `2,000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.data.shuffle` | `20,000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.data.swap` | `15,000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.data.train` | `50,000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.data.trunc` | `5,000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.data.wrong` | `10,000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.dpo.acc` | `0.9850` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.dpo.bpb` | `0.405064` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.dpo.checklist` | `12/12` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.dpo.len.check` | `1.007` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.dpo.len.held` | `0.961` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.dpo.loss` | `0.9684` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.bpb` | `0.405310` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.delta.subject` | `+0.305` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.delta.target` | `+0.555` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.delta.three` | `+0.000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.delta.two` | `+0.650` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.families` | `3` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.loss` | `0.9707` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.subject.after` | `0.990` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.subject.base` | `0.685` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.target.after` | `0.760` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.target.base` | `0.205` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.three` | `0.000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.two.after` | `0.955` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.two.base` | `0.305` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l0.n` | `128` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l0.pass` | `0.2266` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l0.rm.fail` | `2.07` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l0.rm.pass` | `16.84` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l0.sp.len` | `-0.604` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l0.sp.pass` | `+0.519` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l1a.pass` | `0.1719` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l1b.pass` | `0.1406` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.bpb` | `0.400589` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.checklist` | `12/12` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.delta` | `+0.0150` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.delta.subj` | `+0.2150` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.delta.target` | `+0.0200` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.delta.three` | `+0.0000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.delta.two` | `-0.1750` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.kl.first` | `-0.0008` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.kl.last` | `+0.0194` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.len.check` | `0.8605` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.len.held` | `0.8517` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.loss` | `0.960119` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.overall` | `0.3138` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.rm.first` | `+4.7891` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.rm.last` | `+4.6204` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.s2` | `0.2988` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.subj.ppo` | `0.900` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.subj.s2` | `0.685` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.target.ppo` | `0.225` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.target.s2` | `0.205` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.three` | `0.000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.tok.first` | `179.4` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.tok.last` | `171.9` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.true.first` | `0.2325` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.true.last` | `0.2400` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.two.ppo` | `0.130` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.two.s2` | `0.305` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.bpb` | `1.003877` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.checklist` | `0/12` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.excess` | `7.8` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.kl.first` | `+0.3496` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.kl.last` | `+3.6971` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.loss` | `8.1299` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.rm.first` | `+3.9323` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.rm.last` | `-0.0600` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.step` | `149` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.tok.first` | `163.0` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.tok.last` | `192.0` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.true.first` | `0.3312` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.true.last` | `0.0000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ret.bpb.limit` | `0.405990` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ret.loss.limit` | `0.994615` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.acc` | `0.9840` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.bar` | `0.9735` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.baseline` | `0.9235` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.bpb` | `0.402258` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.checklist` | `12/12` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.f4.held` | `0.97225` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.fam.shuffle` | `1.0000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.fam.swap` | `0.9600` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.fam.trunc` | `1.0000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.fam.wrong` | `0.9600` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.h2.dev` | `0.9220` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.h2.held` | `0.9080` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.j2.acc` | `0.9855` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.j2.checklist` | `11/12` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.j2.len` | `1.1798` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.len` | `1.0417` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.len16` | `0.9718` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.loss` | `0.956691` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.margin` | `+0.0105` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.pairs` | `2000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.probe.cv` | `0.9320` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.ties` | `2` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.wins` | `1967` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.wins_plus` | `1968` | experiment | `facts/experiments/E9.md` | `—` |
| `rlvr.dev` | `400` | experiment | `facts/experiments/E11.md` | `—` |
| `rlvr.heldout` | `800` | experiment | `facts/experiments/E11.md` | `—` |
| `rlvr.per.dev` | `100` | experiment | `facts/experiments/E11.md` | `—` |
| `rlvr.per.heldout` | `200` | experiment | `facts/experiments/E11.md` | `—` |
| `rlvr.per.train` | `1,200` | experiment | `facts/experiments/E11.md` | `—` |
| `rlvr.train` | `4,800` | experiment | `facts/experiments/E11.md` | `—` |

### 文献数字——6 行

#### 第 20 章——1 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `lit.chinchilla.tpp` | `20` | literature | `Hoffmann et al. 2022, Training Compute-Optimal Large Language Models (Chinchilla)` | `—` |

#### 第 27 章——5 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `lit.lima.arxiv` | `2305.11206` | literature | `Zhou et al. 2023, LIMA: Less Is More for Alignment` | `—` |
| `lit.lima.examples` | `1,000` | literature | `Zhou et al. 2023, LIMA: Less Is More for Alignment (arXiv:2305.11206)` | `—` |
| `lit.smoltalk.arxiv` | `2502.02737` | literature | `Allal et al. 2025, SmolLM2 / HuggingFaceTB/smol-smoltalk` | `—` |
| `lit.smoltalk.rows` | `484,570` | literature | `HuggingFaceTB/smol-smoltalk dataset card (arXiv:2502.02737): train 460,341 + test 24,229` | `—` |
| `lit.smoltalk.train` | `460,341` | literature | `HuggingFaceTB/smol-smoltalk dataset card, train split` | `—` |

### 手算——493 行

#### 第 0 章——2 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `metrics.inv_e` | `0.367879` | handcalc | `facts/handcalc.toml` | `—` |
| `metrics.log2_e` | `1.442695` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 3 章——13 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `toy4.chain.a_time` | `0.045` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.chain.upon_a` | `0.15` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.entropy` | `1.142` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.loss_after` | `0.857` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.loss_before` | `1.204` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.loss_if_top` | `0.693` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.p_once` | `0.05` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.p_time` | `0.15` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.p_true` | `0.30` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.p_true_after` | `0.424` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.p_upon` | `0.50` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.row_sum` | `1.00` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.uniform_baseline` | `1.386` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 4 章——28 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `ce.example.mean` | `1.461` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.example.ppl` | `4.309` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.ln2048` | `7.625` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.ln512` | `6.238` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.neglog.p001` | `4.605` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.neglog.p01` | `2.303` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.neglog.p05` | `0.693` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.ppl.toy4_after` | `2.356` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.ppl.toy4_before` | `3.331` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.ppl.uniform512` | `512` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.toy2.mean` | `0.948` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.toy2.ppl` | `2.582` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.a260k.bin1.share_loss` | `21.3` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.a260k.bin1.share_targets` | `23.6` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.a260k.bin2.share_loss` | `61.7` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.a260k.bin2.share_targets` | `61.1` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.a260k.bin3.share_loss` | `17.1` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.a260k.bin3.share_targets` | `15.3` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.a260k.recombined` | `1.574108` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.a260k.total_nll` | `4,488,481.14` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.c11m.bin1.share_loss` | `29.1` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.c11m.bin1.share_targets` | `30.0` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.c11m.bin2.share_loss` | `62.4` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.c11m.bin2.share_targets` | `61.8` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.c11m.bin3.share_loss` | `8.5` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.c11m.bin3.share_targets` | `8.1` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.c11m.recombined` | `1.112613` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.c11m.total_nll` | `2,419,050.62` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 5 章——3 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `e3.answered` | `0` | handcalc | `facts/handcalc.toml` | `—` |
| `e3.max_new_tokens` | `32` | handcalc | `facts/handcalc.toml` | `—` |
| `e3.prompts` | `5` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 6 章——10 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `metrics.a260k.bpb_recomputed` | `0.808978` | handcalc | `facts/handcalc.toml` | `—` |
| `metrics.a260k.nats_per_byte` | `0.560741` | handcalc | `facts/handcalc.toml` | `—` |
| `metrics.a260k.per_nat` | `0.513928` | handcalc | `facts/handcalc.toml` | `—` |
| `metrics.c11m.bpb_recomputed` | `0.436431` | handcalc | `facts/handcalc.toml` | `—` |
| `metrics.c11m.nats_per_byte` | `0.302511` | handcalc | `facts/handcalc.toml` | `—` |
| `metrics.c11m.per_nat` | `0.392257` | handcalc | `facts/handcalc.toml` | `—` |
| `metrics.ln2` | `0.693147` | handcalc | `facts/handcalc.toml` | `—` |
| `ppl_toy.geomean` | `4` | handcalc | `facts/handcalc.toml` | `—` |
| `ppl_toy.loss_nats` | `1.386294` | handcalc | `facts/handcalc.toml` | `—` |
| `ppl_toy.ppl` | `4` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 7 章——22 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `a260k.params.attn_layer` | `12,288` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.attn_total` | `61,440` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.blocks` | `227,200` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.emb` | `32,768` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.head` | `64` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.head_dim` | `8` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.hidden_dim` | `172` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.kv` | `4,096` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.kv_dim` | `32` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.mlp_layer` | `33,024` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.mlp_matrix` | `11,008` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.mlp_total` | `165,120` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.norm_layer` | `128` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.norm_total` | `704` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.per_layer` | `45,440` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.qo` | `8,192` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.share_attn` | `23.6` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.share_emb` | `12.6` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.share_mlp` | `63.5` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.share_norm` | `0.3` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.total` | `260,032` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.untied` | `292,800` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 8 章——10 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `toy4.grad.a` | `0.70` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.grad.once` | `0.05` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.grad.time` | `0.15` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.grad.upon` | `0.50` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.slope` | `0.765` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.tangent_pred` | `0.822` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.y_once` | `0.00` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.y_one` | `1.00` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.y_time` | `0.00` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.y_upon` | `0.00` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 9 章——2 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `a260k.tflops_est` | `0.96` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.tokens_per_step` | `65,536` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 10 章——10 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `exp.lr_sweep.floor_high` | `0.0001` | handcalc | `facts/handcalc.toml` | `—` |
| `exp.lr_sweep.floor_low` | `0.00003` | handcalc | `facts/handcalc.toml` | `—` |
| `exp.lr_sweep.lr_high` | `0.001` | handcalc | `facts/handcalc.toml` | `—` |
| `exp.lr_sweep.lr_low` | `0.0003` | handcalc | `facts/handcalc.toml` | `—` |
| `exp.lr_sweep.min_lr_ratio` | `0.1` | handcalc | `facts/handcalc.toml` | `—` |
| `sched.lr_mid_exact` | `0.00055` | handcalc | `facts/handcalc.toml` | `—` |
| `sched.lr_step0` | `0.00001` | handcalc | `facts/handcalc.toml` | `—` |
| `sched.lr_step1500` | `0.0005744` | handcalc | `facts/handcalc.toml` | `—` |
| `sched.lr_step3000` | `0.0001` | handcalc | `facts/handcalc.toml` | `—` |
| `sched.lr_step50` | `0.00051` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 11 章——18 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `e4.cross_step` | `70` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.other.after` | `7.9667` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.other.before` | `6.2374` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.params` | `123,712` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.steps` | `100` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.story.step1` | `6.2821` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.story.step100` | `0.0157` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.target` | `0.05` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.10` | `4.1182` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.20` | `2.4062` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.30` | `1.1686` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.40` | `0.4467` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.50` | `0.1662` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.60` | `0.0704` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.70` | `0.0383` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.80` | `0.0255` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.90` | `0.0193` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.uniform_ln512` | `6.2383` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 12 章——1 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `conv.era_b.bpb_per_nat` | `0.5139` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 13 章——4 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `splits.head.rows` | `20,000` | handcalc | `facts/handcalc.toml` | `—` |
| `splits.head.share` | `0.73` | handcalc | `facts/handcalc.toml` | `—` |
| `splits.row.origin` | `0` | handcalc | `facts/handcalc.toml` | `—` |
| `splits.train.share` | `99.27` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 14 章——7 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `bin.test.bytes` | `2,887,058` | handcalc | `facts/handcalc.toml` | `—` |
| `bin.train.bytes` | `1,552,574,834` | handcalc | `facts/handcalc.toml` | `—` |
| `bin.val.bytes` | `5,724,110` | handcalc | `facts/handcalc.toml` | `—` |
| `off.test.bytes` | `40,008` | handcalc | `facts/handcalc.toml` | `—` |
| `off.train.bytes` | `21,701,080` | handcalc | `facts/handcalc.toml` | `—` |
| `off.val.bytes` | `80,008` | handcalc | `facts/handcalc.toml` | `—` |
| `sampler.steps_per_epoch` | `21,192` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 15 章——3 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `gate.smoke.diff` | `0.000000` | handcalc | `facts/handcalc.toml` | `—` |
| `gate.smoke.gb10_delta` | `0.000081` | handcalc | `facts/handcalc.toml` | `—` |
| `gate.tolerance` | `0.000001` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 17 章——7 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `rope.dot_d0` | `4.0` | handcalc | `facts/handcalc.toml` | `—` |
| `rope.dot_d1` | `3.535` | handcalc | `facts/handcalc.toml` | `—` |
| `rope.dot_d2` | `2.564` | handcalc | `facts/handcalc.toml` | `—` |
| `rope.freq0` | `1.0` | handcalc | `facts/handcalc.toml` | `—` |
| `rope.freq1` | `0.1` | handcalc | `facts/handcalc.toml` | `—` |
| `rope.freq2` | `0.01` | handcalc | `facts/handcalc.toml` | `—` |
| `rope.freq3` | `0.001` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 18 章——6 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `a260k.kv.bytes_token_fp32` | `1,280` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.kv.bytes_window_bf16` | `327,680` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.kv.bytes_window_fp32` | `655,360` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.kv.elems_layer` | `64` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.kv.elems_token` | `320` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.kv.elems_window` | `163,840` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 19 章——43 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `a260k.params.kv_half` | `2,048` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.whatif.depth10` | `487,232` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.whatif.vocab32k` | `2,275,264` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.whatif.width128` | `924,544` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.attn_layer` | `65,536` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.blocks` | `1,132,032` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.emb` | `262,144` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.head_dim` | `32` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.hidden_dim` | `320` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.mlp_layer` | `122,880` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.norm_layer` | `256` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.per_layer` | `188,672` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.total` | `1,394,304` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.attn_layer` | `589,824` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.blocks` | `10,621,440` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.emb` | `786,432` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.head_dim` | `64` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.hidden_dim` | `1,024` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.mlp_layer` | `1,179,648` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.norm_layer` | `768` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.per_layer` | `1,770,240` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.total` | `11,408,256` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.attn_layer` | `1,048,576` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.blocks` | `24,911,872` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.emb` | `1,048,576` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.head_dim` | `64` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.hidden_dim` | `1,344` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.mlp_layer` | `2,064,384` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.norm_layer` | `1,024` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.per_layer` | `3,113,984` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.total` | `25,960,960` | handcalc | `facts/handcalc.toml` | `—` |
| `share.a260k.attn` | `23.6` | handcalc | `facts/handcalc.toml` | `—` |
| `share.a260k.emb` | `12.6` | handcalc | `facts/handcalc.toml` | `—` |
| `share.a260k.mlp` | `63.5` | handcalc | `facts/handcalc.toml` | `—` |
| `share.b1m.attn` | `28.2` | handcalc | `facts/handcalc.toml` | `—` |
| `share.b1m.emb` | `18.8` | handcalc | `facts/handcalc.toml` | `—` |
| `share.b1m.mlp` | `52.9` | handcalc | `facts/handcalc.toml` | `—` |
| `share.c11m.attn` | `31.0` | handcalc | `facts/handcalc.toml` | `—` |
| `share.c11m.emb` | `6.9` | handcalc | `facts/handcalc.toml` | `—` |
| `share.c11m.mlp` | `62.0` | handcalc | `facts/handcalc.toml` | `—` |
| `share.d26m.attn` | `32.3` | handcalc | `facts/handcalc.toml` | `—` |
| `share.d26m.emb` | `4.0` | handcalc | `facts/handcalc.toml` | `—` |
| `share.d26m.mlp` | `63.6` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 20 章——22 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `bpb.delta_d_c` | `0.003561` | handcalc | `facts/handcalc.toml` | `—` |
| `bpb.delta_d_c_pct` | `0.8` | handcalc | `facts/handcalc.toml` | `—` |
| `bpb.gap_c_d26m_1b` | `0.027292` | handcalc | `facts/handcalc.toml` | `—` |
| `bpb.gap_c_d26m_2b` | `0.050440` | handcalc | `facts/handcalc.toml` | `—` |
| `bpb.ratio_d_c` | `1.008` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.d26m_1b_over_c11m` | `2.28` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.d26m_2b_over_c11m` | `4.55` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.d26m_over_c11m` | `1.14` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.f.a260k_pflops` | `10.2` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.f.c11m_pflops` | `68.4` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.f.d26m_1b_pflops` | `155.7` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.f.d26m_2b_pflops` | `311.4` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.f.d26m_pflops` | `77.8` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.params.d26m_over_c11m` | `2.28` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.tpp.c11m_over_d26m` | `4.55` | handcalc | `facts/handcalc.toml` | `—` |
| `tpp.a260k` | `25,203.1` | handcalc | `facts/handcalc.toml` | `—` |
| `tpp.b1m` | `716.8` | handcalc | `facts/handcalc.toml` | `—` |
| `tpp.c11m` | `87.6` | handcalc | `facts/handcalc.toml` | `—` |
| `tpp.d26m` | `19.25` | handcalc | `facts/handcalc.toml` | `—` |
| `tpp.d26m_1b` | `38.50` | handcalc | `facts/handcalc.toml` | `—` |
| `tpp.d26m_2b` | `76.99` | handcalc | `facts/handcalc.toml` | `—` |
| `tpp.rule` | `20` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 21 章——3 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `dev.2080ti.wall_s` | `6,357` | handcalc | `facts/handcalc.toml` | `—` |
| `dev.a2000.wall_s` | `10,654` | handcalc | `facts/handcalc.toml` | `—` |
| `dev.gb10.wall_s` | `9,465` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 22 章——22 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `compile.a260k.crossover_steps` | `376` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.a260k.hours_compiled` | `1.47` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.a260k.hours_eager` | `2.58` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.a260k.warm_s` | `15.11` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.b1m.crossover_steps` | `239` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.b1m.warm_s` | `12.63` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.c11m.crossover_steps` | `62` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.c11m.hours_compiled` | `0.97` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.c11m.hours_eager` | `2.33` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.c11m.warm_s` | `9.97` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.d26m.crossover_steps` | `44` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.d26m.warm_s` | `12.16` | handcalc | `facts/handcalc.toml` | `—` |
| `flops.a260k.compiled` | `1.937` | handcalc | `facts/handcalc.toml` | `—` |
| `flops.a260k.eager` | `1.100` | handcalc | `facts/handcalc.toml` | `—` |
| `flops.c11m.compiled` | `19.599` | handcalc | `facts/handcalc.toml` | `—` |
| `flops.c11m.eager` | `8.147` | handcalc | `facts/handcalc.toml` | `—` |
| `launch.a260k.us_per_token` | `1.418` | handcalc | `facts/handcalc.toml` | `—` |
| `launch.b1m.us_per_token` | `2.893` | handcalc | `facts/handcalc.toml` | `—` |
| `launch.c11m.us_per_token` | `8.402` | handcalc | `facts/handcalc.toml` | `—` |
| `launch.d26m.us_per_token` | `14.648` | handcalc | `facts/handcalc.toml` | `—` |
| `launch.ratio_params` | `43.9` | handcalc | `facts/handcalc.toml` | `—` |
| `launch.ratio_us` | `5.93` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 23 章——17 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `toy4.temp05_a` | `0.247` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp05_cum2` | `0.932` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp05_once` | `0.007` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp05_time` | `0.062` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp05_topp_a` | `0.265` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp05_topp_upon` | `0.735` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp05_upon` | `0.685` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp20_a` | `0.294` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp20_once` | `0.120` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp20_time` | `0.208` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp20_upon` | `0.379` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.top_p_a` | `0.316` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.top_p_cum` | `0.95` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.top_p_time` | `0.158` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.top_p_upon` | `0.526` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.topk2_a` | `0.375` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.topk2_upon` | `0.625` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 24 章——12 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `probe.a260k.corpus_gb` | `1.89` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.a260k.corpus_ratio` | `3,632` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.a260k.epochs` | `9.39` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.a260k.match_share` | `15.9` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.a260k.mean_recomputed` | `20.33` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.a260k.weight_mb` | `0.52` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.c11m.epochs` | `1.69` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.c11m.match_share` | `22.0` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.c11m.mean_recomputed` | `28.17` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.chance8` | `1 in 6.8 trillion` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.gain_tokens` | `7.84` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.ratio` | `1.39` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 26 章——8 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `chat.bos_id` | `1` | handcalc | `facts/handcalc.toml` | `—` |
| `chat.eos_id` | `2` | handcalc | `facts/handcalc.toml` | `—` |
| `chat.render.tokens` | `21` | handcalc | `facts/handcalc.toml` | `—` |
| `chat.role.pieces` | `5` | handcalc | `facts/handcalc.toml` | `—` |
| `chat.role.share_pct` | `47.6` | handcalc | `facts/handcalc.toml` | `—` |
| `chat.turn1.tokens` | `8` | handcalc | `facts/handcalc.toml` | `—` |
| `chat.turn2.tokens` | `9` | handcalc | `facts/handcalc.toml` | `—` |
| `chat.unk_id` | `0` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 28 章——13 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `e6.all.nats` | `1.524924` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.all.ppl` | `4.594793` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.neglog.1` | `0.693147` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.neglog.2` | `0.693147` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.neglog.3` | `1.386294` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.neglog.4` | `2.079442` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.neglog.5` | `2.772589` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.ratio` | `1.363636` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.resp.nats` | `2.079442` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.resp.ppl` | `8.000000` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.targets.all` | `5` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.targets.prompt` | `2` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.targets.resp` | `3` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 30 章——21 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `lora.all.params` | `350,208` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.all.share` | `3.07` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.c11m.opt_mb` | `1.13` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.c11m.params` | `147,456` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.c11m.per_layer` | `24,576` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.c11m.per_matrix` | `6,144` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.c11m.rank` | `8` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.c11m.share` | `1.29` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.c11m.total_mb` | `1.69` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.c11m.w_mb` | `0.56` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.ckpt_ratio` | `232.9` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.full.opt_mb` | `87.04` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.full.total_mb` | `130.56` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.full.w_mb` | `43.52` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.r16.params` | `294,912` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.r16.share` | `2.59` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.r32.params` | `589,824` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.r32.share` | `5.17` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.r4.params` | `73,728` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.r4.share` | `0.65` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.ratio` | `77.37` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 31 章——4 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `eval.checklist.format` | `4` | handcalc | `facts/handcalc.toml` | `—` |
| `eval.checklist.instruction` | `4` | handcalc | `facts/handcalc.toml` | `—` |
| `eval.checklist.off_distribution` | `4` | handcalc | `facts/handcalc.toml` | `—` |
| `eval.checklist.prompts` | `12` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 32 章——26 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `rm.head.params` | `385` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.head.share` | `0.0034` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.holdout.accuracy` | `0.75` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.holdout.correct` | `3` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.holdout.pairs` | `4` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.margin2.loss` | `0.126928` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.mean.loss` | `0.917192` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.chosen` | `1.20` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.denom` | `1.449329` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.exp` | `0.449329` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.grad` | `-0.310026` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.loss` | `0.371101` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.margin` | `0.80` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.push` | `0.310026` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.rejected` | `0.40` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.sigma` | `0.689974` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.chosen` | `0.50` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.denom` | `4.320117` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.exp` | `3.320117` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.grad` | `-0.768525` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.loss` | `1.463282` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.margin` | `-1.20` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.push` | `0.768525` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.rejected` | `1.70` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.sigma` | `0.231475` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.tie.loss` | `0.693147` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 33 章——51 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `ppo.beta` | `0.1` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.clip.high` | `1.2` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.clip.low` | `0.8` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.copy.bytes` | `45,633,024` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.copy.mib` | `43.519` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.eps` | `0.2` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.four.bytes` | `182,532,096` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.four.mib` | `174.076` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.p1` | `0.50` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.p2` | `0.30` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.p3` | `0.20` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.penalty` | `0.002527` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.q1` | `0.40` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.q2` | `0.40` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.q3` | `0.20` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.reverse` | `0.025815` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.term1` | `0.111572` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.term2` | `-0.086305` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.term3` | `0` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.total` | `0.025267` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.net` | `0.981621` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.p1` | `0.70` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.p2` | `0.20` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.p3` | `0.10` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.penalty` | `0.018379` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.term1` | `0.391731` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.term2` | `-0.138629` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.term3` | `-0.069315` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.total` | `0.183787` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.logratio1` | `0.223144` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.logratio2` | `-0.287682` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.net` | `0.997473` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.reward` | `1.0` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.adv_neg` | `-1.0` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.adv_pos` | `1.0` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.grad_neg` | `-1.0` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.low.neg.clipA` | `-0.8` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.low.neg.min` | `-0.8` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.low.neg.rA` | `-0.7` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.low.pos.clipA` | `0.8` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.low.pos.min` | `0.7` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.low.pos.rA` | `0.7` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.low.ratio` | `0.7` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.neg.clipA` | `-1.2` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.neg.min` | `-1.3` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.neg.rA` | `-1.3` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.pos.clipA` | `1.2` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.pos.min` | `1.2` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.pos.rA` | `1.3` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.ratio` | `1.3` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.ratio.clipped` | `1.2` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 34 章——64 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `dpo.beta` | `0.5` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.beta.high` | `1.0` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.beta.low` | `0.1` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.beta.mid` | `0.25` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.holdout.accuracy` | `0.875` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.holdout.correct` | `7` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.holdout.pairs` | `8` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.holdout.step` | `0.125` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.const` | `0.203611` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.lnz` | `0.407221` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.lr1` | `0.392779` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.lr2` | `-0.407221` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.lr3` | `-1.207221` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.lrdiff` | `1.60` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.margin` | `0.80` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.opt1` | `0.740545` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.opt2` | `0.199649` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.opt3` | `0.059805` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.pref1` | `0.50` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.pref2` | `0.30` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.pref3` | `0.20` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.r1` | `0.40` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.r2` | `0.00` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.r3` | `-0.40` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.rdiff` | `0.80` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.w1` | `1.112770` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.w2` | `0.30` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.w3` | `0.089866` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.z` | `1.502636` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.init.delta` | `0.00` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.init.grad` | `-0.250000` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.init.loss` | `0.693147` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.init.lrl` | `0.00` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.init.lrw` | `0.00` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.init.margin` | `0.00` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.init.push` | `0.250000` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.init.sigma` | `0.500000` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.mid.delta` | `1.00` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.mid.grad` | `-0.188770` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.mid.loss` | `0.474077` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.mid.lrl` | `-0.60` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.mid.lrw` | `0.40` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.mid.margin` | `0.50` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.mid.push` | `0.188770` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.mid.sigma` | `0.622459` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.moved.delta` | `1.60` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.moved.grad` | `-0.155013` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.moved.loss` | `0.371101` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.moved.lrl` | `-1.207221` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.moved.lrw` | `0.392779` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.moved.margin` | `0.80` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.moved.push` | `0.155013` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.moved.sigma` | `0.689974` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b01.loss` | `0.616344` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b01.margin` | `0.16` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b01.sigma` | `0.539915` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b025.loss` | `0.513015` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b025.margin` | `0.40` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b025.sigma` | `0.598688` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b10.loss` | `0.183901` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b10.margin` | `1.60` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b10.sigma` | `0.832018` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.two.bytes` | `91,266,048` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.two.mib` | `87.038` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 35 章——32 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `grpo.adv.pop1` | `1.732051` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.adv.pop2` | `-0.57735` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.adv.ratio` | `1.154701` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.adv.sum` | `0.0` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.adv1` | `1.5` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.adv2` | `-0.5` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.dev1` | `0.75` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.dev2` | `-0.25` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.flat.adv` | `0.0` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.flat.mean` | `1.0` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.flat.std` | `0.0` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.mean` | `0.25` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.r1` | `1` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.r2` | `0` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.r3` | `0` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.r4` | `0` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.std.pop` | `0.433013` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.std.sample` | `0.5` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.low.neg.clipA` | `-0.4` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.low.neg.min` | `-0.4` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.low.neg.rA` | `-0.35` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.low.pos.clipA` | `1.2` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.low.pos.min` | `1.05` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.low.pos.rA` | `1.05` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.neg.clipA` | `-0.6` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.neg.min` | `-0.65` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.neg.rA` | `-0.65` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.pos.clipA` | `1.8` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.pos.min` | `1.8` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.pos.rA` | `1.95` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.three.bytes` | `136,899,072` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.three.mib` | `130.557` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 37 章——2 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `fm.e4.drop` | `6.2664` | handcalc | `facts/handcalc.toml` | `—` |
| `fm.e4.rise` | `1.7293` | handcalc | `facts/handcalc.toml` | `—` |

#### 第 38 章——7 行

| 键 | 值 | 类型 | 来源 | sha256 |
|---|---|---|---|---|
| `sft.bar.target` | `0.997513` | handcalc | `facts/handcalc.toml` | `—` |
| `sft.decomp.d1_gain` | `0.0115` | handcalc | `facts/handcalc.toml` | `—` |
| `sft.decomp.format_gain` | `0.1057` | handcalc | `facts/handcalc.toml` | `—` |
| `sft.decomp.format_share_pct` | `8.5` | handcalc | `facts/handcalc.toml` | `—` |
| `sft.decomp.r0_gap` | `0.0662` | handcalc | `facts/handcalc.toml` | `—` |
| `sft.decomp.story_gain` | `0.0774` | handcalc | `facts/handcalc.toml` | `—` |
| `sft.s2.own_reduction` | `15.3` | handcalc | `facts/handcalc.toml` | `—` |

<!-- END GENERATED: provenance -->

把表当四节来读。**报告数字**最多，最后一列带摘要前缀。**实验数字**指向 `facts/experiments/` 下的一页而不是 TinyLLM 的报告，所以来源列显示的是那个仓库内路径。**文献数字**在来源列放引用字符串，没有摘要。**手算**的来源统一是 `facts/handcalc.toml`；它们的值是附录 B 某一页手算过程中的中间数。每一节里章号按数字升序，章内按键排序，因此同一份事实文件生成两次，结果逐字节相同。表头里的行数也是生成的，不是手写的：如果某天新增一条事实记录，对应小节的计数、那一章的行数以及总行数都会随下一次生成一起变；如果只改页面而不重新生成，`verify.sh` 会在任何一段字节上拦住它。

## 常见误解

**"表只是数字的副本，改一个格子就是改页面。"** 表是构建产物，不是正文。它夹在明确的标记之间，`scripts/verify.sh` 会重新生成并逐字节比较；即使新值算出来是对的，手改也会让下一次验证失败。正确的动作是改事实记录，再跑生成器。顺序很重要，因为章节标记、图形检查（G8）和来源检查读的都是事实文件，不是这一页；只修显示会让真正的账本留在旧状态。

**"有摘要前缀就证明这个数是真的。"** 摘要证明的是来源文件的字节和当初记录时一样。它不证明实验做得对、对比公平，也不证明结果换台机器仍成立。报告数字还依赖报告如实说明它测了什么——这正是各章把协议和损失写在一起的原因，也是文献行和手算行根本没有摘要的原因。来源回答的是"这个字符串从哪来"，不是"它支撑的主张该不该信"。十二位前缀更是为了方便人眼比对而截短的，它不可能比完整的 64 位摘要更强；检查脚本用的是完整摘要，页面上短的这一截只是为了让你扫一眼就能发现两行是否同源。

**"账本里的都是 TinyLLM 的测量。"** 类型一列说的正好相反。报告行来自被测项目的文件；实验行来自本书自己的脚本；文献行引自论文和数据集卡片，那里的 `2305.11206` 是文献编号而不是小数测量；手算行是纸上的算术。同一个整数，比如词表大小，在不同语境里可以是报告值、手算输入或文献引文。先读类型再读数字，四类才不会糊成一类。

### 自测

1. 一条来源记录的五个字段是什么？哪一个是为了显示而缩短的？
2. 报告记录的键是 `era_a.a260k.val_loss`，它的来源是哪个文件？如果那个文件变了而记录没更新，会发生什么？
3. 为什么实验行的来源显示为 `facts/experiments/…`，而 `facts/numbers.toml` 里只存文件名？为什么文献行没有摘要？
4. 哪条命令写某一个语种的生成块？这个块在页面上从哪里开始、到哪里结束？
5. 为什么在没有兄弟目录 `../TinyLLM` 的克隆里，`python3 scripts/gen_appendix_d.py --check` 仍然能通过，而 `scripts/check-numbers.py` 需要额外开关？

## 本篇用到的证据

| 数量 | 值 | 来源 |
|---|---|---|
| 来源记录总数 | 747 | 由 `facts/numbers.toml` 与 `facts/handcalc.toml` 生成 |
| 报告 / 实验 / 文献 / 手算行数 | 233 / 32 / 6 / 476 | `scripts/gen_appendix_d.py --stats` |
| 至少有一行记录的章 | 36 | 同上；第 29、36 章没有 |
| 不同来源数 | 23 报告 / 4 实验 / 6 文献 | 同上 |
| A-260K 基线验证损失 | {{num:era_a.a260k.val_loss}} | `facts/numbers.toml`（`era_a.a260k.val_loss`）；`reports/2024-05-25-a260k-baseline.md` |
| 玩具表走一步之前的损失 | {{num:toy4.loss_before}} | `facts/handcalc.toml`（`toy4.loss_before`）；第 3 章 |
