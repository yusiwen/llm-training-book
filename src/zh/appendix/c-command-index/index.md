<!--
status: draft
kind: demo
evidence: scripts/verify.sh; experiments/E1_loss_decomposition.py; experiments/E2_gradient_step.py; experiments/E6_mask_loss.py
-->

# 附录 C · 命令索引

## 问题

这本书里真正用到的命令有哪些——每一条读什么、印出什么、又默认了哪些东西？

第 0 章到第 40 章，每一章的「动手环节」最后都落在一条命令或一次铅笔算术上。铅笔那一类收在附录 B；命令这一类来自两个并排的仓库：书仓库负责门禁、图和实验，TinyLLM 仓库负责模型、语料流水线和训练循环。本附录按任务给这些命令编索引，列出准确的命令行、它读什么、它印出或写出什么，以及哪一章解释它。有一个事实要放在最前面，因为章标题容易让人误会：TinyLLM 包里没有安装好的 `tinyllm` 可执行文件，也没有 `[project.scripts]` 那样的控制台入口。`pyproject.toml` 里没有声明任何项目脚本，所以书里说「一条 tinyllm 命令」，指的永远是 `python -m tinyllm.<模块>`。带命令行界面的模块只有四个：`train`、`evaluate`、`sample` 和 `data`。其余的命令都是 `scripts/` 或 `experiments/` 下的脚本。

## 先建立直觉

想象一间共用的大工坊，里面有两张工作台和一块规矩板。书那边的工作台放量具：一道检查文字的闸门、一个重新生成图片的渲染器、一个核对数字的脚本，还有一架小实验。TinyLLM 那边的工作台放制造工具：一条处理语料的流水线、一个训练分词器的脚本，以及训练、评估、采样这三条命令。规矩板就是这一页。每件工具挂在自己的钩子上，旁边有四张标签：在哪里跑、读什么、留下什么、代价是免费、昂贵还是需要 GPU。

这些工具分成三类。**检查**只读仓库并给出结论，不修改重要的东西：`scripts/gate.py`、`scripts/check-numbers.py`、`scripts/expand-numbers.py --check`、`scripts/figures/build.py --check`；TinyLLM 那边的 `scripts/verify.sh` 和 `python -m tinyllm.data check` 也属于这一类。**生成**会把文件写下来，供下一步使用：`scripts/figures/build.py` 生成图，`scripts/build.sh` 构建两个语种的整本书，`scripts/prep_corpus.py` 和 `scripts/make_tokenizer.py` 产出数据与分词器文件，`python -m tinyllm.train` 写出检查点、日志和配置副本。**实验**住在书的 `experiments/` 目录里，复算一小段算术或一次记录过的模型运行：E1、E2、E6 与 E8–E11 只用标准库；E3、E4、E5、E7 要导入 PyTorch 或 sentencepiece，所以需要 TinyLLM 的虚拟环境。

敲命令之前先看安全标签。完整的训练不是小检查：第 0 章记录 A-260K 基线在一张 12 GB 显卡上跑了大约三小时，所以每条训练命令都要把设备、数据目录和输出目录一起写清楚。门禁里的二十步冒烟不一样：它用合成词元在 CPU 上跑，几秒钟就结束。准备语料介于两者之间：它下载或转换文件，写到 `data/` 下。一条命令存在，并不代表你的磁盘上就有它的输入；索引把「读什么」写出来，就是为了让缺文件成为一个明明白白的答复，而不是一团迷。

读表的时候还要留意，「印出」既包括屏幕上的字，也包括写到磁盘的文件。比如 `tokenize` 子命令屏幕上印的是每个切分的行数、词元数和字节数，同时把 `train.bin`、`val.bin`、`test.bin`、偏移量数组和 `stats.json` 写进输出目录；`sample` 屏幕上印一个 JSON，给了 `--out` 以后才另外写一份 markdown。把这两件事分开看，才知道哪一步需要给输出路径、哪一步只是要读最后一行的结论。

## 公式

索引里的每条命令只有两种形状：

```
python -m tinyllm.<module> [flags]
python3 scripts/<script>.py [flags]
```

第一种形状运行 TinyLLM 包里的模块，所以要求当前目录是 TinyLLM 检出目录（或者它在 `PYTHONPATH` 上）；第二种形状运行独立脚本，在拥有它的那个仓库里执行。参数跟着任务走：训练命令要写 `--config`、`--out_dir`、`--device`，通常还有 `--data-dir`；评估命令要写 `--config`、`--ckpt`、`--split` 和 `--data-dir`；采样命令要写 `--config`、`--ckpt` 和 `--tokenizer`；准备语料用 `scripts/prep_corpus.py` 的子命令，分别是 `download`、`prep`、`tokenize`、`manifest` 和 `check`。剩下的是细化开关：`--steps` 覆盖迭代步数，`--synthetic` 用随机词元代替数据，`--compile` 把模型包进 `torch.compile`，`--report` 和 `--out` 写 markdown，`--max-new-tokens` 与 `--probe-train-bin` 控制采样和记忆化探针。

书自己的门禁是一条链，而不是单个测试。`bash scripts/verify.sh` 依次跑六步：门禁自测、图生成检查、数字标记检查、数字来源检查、门禁本身，然后调用 `scripts/build.sh` 构建两个语种，再做构建断言。某一步失败表现为非零退出码；脚本不会立刻停，而是继续跑完，让所有失败一次显示出来，最后只要有一项失败就以非零退出并印 `VERIFY FAILED`，全部通过则印 `VERIFY OK`。闸门实现的是 `AUTHORING.md` 里的 G2 到 G8；其中 G6 就是读这一页的那一条，它会找出章节正文里每一处 `python -m tinyllm.<名字>`，检查兄弟目录 `tinyllm/` 里是否存在 `<名字>.py`。它只确认模块存在，不确认某个参数今天还能被解析——所以下面的索引是对着每个脚本的参数解析器读出来的，不是凭记忆抄的。

两种形状也决定了环境。四条 `python -m` 命令需要 Torch、NumPy、PyYAML 和 sentencepiece，通常直接用 TinyLLM 的 `.venv`；书的脚本不需要第三方包，设计上就是裸 `python3` 能跑，这也让门禁在一个新克隆、断网的机器上也能执行。凡是打印数字的命令，它的数字都来自同一份事实表或同一份报告，索引不重复那些数字，只告诉你去哪一章读。

## 在 TinyLLM 里看哪里

四个可执行模块加四个支持脚本，就是 TinyLLM 命令面的全部：

| 入口 | 作用 | 看什么 |
|---|---|---|
| `tinyllm/train.py` | 训练循环与检查点写入 | `main` 和它的 `argparse`；印 `SDPA_BACKEND`、`CONFIG_HASH`、`FINAL_LOSS` |
| `tinyllm/evaluate.py` | 固定窗口的验证与测试计分 | `main`；`evaluate_tokens` 和 `add_bpb`；印一个 JSON 指标对象 |
| `tinyllm/sample.py` | 提示包与记忆化探针 | `main`；`generate_samples`、`memorization_probe`；印 JSON |
| `tinyllm/data.py` | 核对数据清单的哈希 | `main`；`verify_manifest`；印一行总结或若干 `FAIL` 行 |
| `scripts/prep_corpus.py` | 下载、切分、分词、清单、核对 | `main` 里的子命令；读写都在 `data/` 下 |
| `scripts/make_tokenizer.py` | 训练一个 sentencepiece BPE 分词器 | `main`；写 `<名字>.model`、`.vocab` 和 `.checks.json` |
| `scripts/verify.sh` | TinyLLM 自己的门禁 | shell 脚本；ruff、pytest，再把二十步 CPU 冒烟跑两遍 |
| `scripts/export_bin.py` | 可选的 llama2.c 风格 fp32 导出 | `--ckpt` 和 `--out`；不属于任何一章的动手环节 |

书的工具在这道篱笆的另一边一一对应。`scripts/verify.sh` 是核对整本书的唯一入口；`scripts/gate.py` 实现 G2 到 G8，带一个 `--selftest`，必须保证那些故意做坏的样例仍然会失败；`scripts/check-numbers.py` 核对 `facts/numbers.toml` 和 `facts/handcalc.toml`；`scripts/expand-numbers.py --check` 证明标记展开后的值没有漂移；`scripts/figures/build.py` 把每对母版与标签表渲染成两个语种的 SVG；`scripts/build.sh` 调 `scripts/md.sh`，在展开过数字的暂存副本上跑 mdBook；`experiments/E1_loss_decomposition.py` 到 `E11_pipeline_ledger.py` 是十一页实验。`scripts/sync-assets.py` 是维护随包主题资源的辅助脚本，不是章节的动手环节。两个仓库里都没有 `scripts/bench.py`：讲吞吐的章节是用带 `--synthetic` 和步数上限的 `tinyllm.train` 来做对照的，所以下面「测吞吐」那一行实际上是一条训练命令。

## 动手环节

索引按读者遇到任务的顺序排列。没有特别说明时，命令都在标题所说仓库的根目录执行。下面每一行都对着检出目录里的参数解析器或 shell 脚本体核对过，仓库里不存在的命令不会出现在这里。

### 核对这本书

```bash
bash scripts/verify.sh
```

在书仓库根目录运行。它读 `src/`、`facts/`、`figures/`、`scripts/` 和 `standards/`，把构建好的站点写到 `book/`，把暂存文件写到 `book.staging/` 和 `tmp/`。屏幕上每个步骤有一个标题（`== gate selftest ==`、`== figures ==`、`== number markers ==`、`== number sources ==`、`== gate ==`、`== build ==`），接着是门禁自测的每一行、构建断言，最后是 `VERIFY OK` 或 `VERIFY FAILED: …`。第 0 章和第 15 章讲的是 TinyLLM 的门禁；这里是书自己的门禁，它的链条就是下面这些检查。

单独的步骤也可以跑；它们读的是同一棵树，成功时要么印一行结论，要么保持安静：

| 命令 | 读什么 | 印出 / 写出 | 章节 |
|---|---|---|---|
| `python3 scripts/gate.py --selftest` | 在临时目录里搭的样例树 | `selftest: 22 failure cases + the clean fixture all behaved` | 15、附录 A |
| `python3 scripts/figures/build.py --check --quiet` | `figures/masters/`、`scripts/figures/fig_*.py`、`figures/labels/` | 成功时安静；有字节差异就退出 1 | 各图所在章 |
| `python3 scripts/expand-numbers.py --check --quiet` | `facts/*.toml` 与章节文本 | 成功时安静；有展不开的标记就失败 | 15 |
| `python3 scripts/check-numbers.py --quiet` | `facts/numbers.toml`、`facts/handcalc.toml`、`facts/experiments/`、`../TinyLLM` 里的报告文件 | 成功时安静；记录有错就印 `[FAIL]` | 4、6、15 |
| `python3 scripts/gate.py --quiet` | `src/`、`figures/`、`facts/`、`standards/glossary.toml`、`../TinyLLM/tinyllm/` | 不加 `--quiet` 时印 `gate: clean (N en / N zh chapters)` | 15 |
| `bash scripts/build.sh` | `src/`、`facts/`、`book.toml`、随包主题与 MathJax | 写出 `book/en/`、`book/zh/` 和落地页 | 0、15 |

在没有兄弟检出的克隆里，`check-numbers.py` 要加 `--allow-missing-sibling`；当 `../TinyLLM` 不在时，`verify.sh` 会自动补上这个参数。那样检查会弱一些，因为报告来源没法重新算哈希，所以任务说明要求在书的工作树里也跑一遍 `check-numbers.py`，不能只在排练克隆里跑。

### 核对 TinyLLM

```bash
./scripts/verify.sh
```

在 TinyLLM 检出目录运行。它读 `tinyllm/`、`tests/`、配置，以及 `data/processed/train.txt` 存在时的数据文件；它会写一个临时的 `runs/_smoke/` 目录，里面是生成的 `smoke.yaml` 和两份运行日志。屏幕上依次是 `== 1. ruff ==`、`== 2. pytest ==`、冒烟标题、一行 `smoke OK: final losses … / …`，最后是 `VERIFY OK`。第 0 章和第 15 章解释这三步，以及为什么冒烟要跑两遍。想单独查一个不变量时，就在同一个检出目录里跑定向测试，比如 `python -m pytest -q tests/test_lr.py`（第 10 章）、`python -m pytest -q tests/test_dataset_shapes.py`（第 14 章）、`python -m pytest -q tests/test_attention.py`（第 16 章）、`python -m pytest -q tests/test_rope.py`（第 17 章）、`python -m pytest -q tests/test_norm.py tests/test_cache.py`（第 18 章）和 `python -m pytest -q tests/test_sample.py`（第 23 章）。这些命令只读代码和夹具，印出 pytest 的通过或失败汇总。

### 准备语料

```bash
python scripts/prep_corpus.py download --out data/raw
python scripts/prep_corpus.py prep --raw data/raw/tinystories_gpt4_clean.parquet
python scripts/make_tokenizer.py --name tok512 --vocab-size 512
python scripts/make_tokenizer.py --name tok2048 --vocab-size 2048 --byte-fallback
python scripts/prep_corpus.py tokenize --tok data/tok512.model --out data/tokenized/tok512
python scripts/prep_corpus.py tokenize --tok data/tok2048.model --out data/tokenized/tok2048
python scripts/prep_corpus.py manifest
python scripts/prep_corpus.py check
```

这八行就是 README 的快速开始，在 TinyLLM 检出目录里按顺序跑。`download` 读网络，把原始 parquet 写到 `data/raw/`；`prep` 读这个 parquet，按固定行区间把故事切成 `data/processed/{train,val,test}.txt` 并写 `prep_stats.json`，印出各切分的计数行和 `total_rows=… reserved_skipped=…`。`make_tokenizer.py` 从 `data/processed/train.txt` 里按确定性的抽样读一段，写出 `<名字>.model`、`<名字>.vocab` 和 `<名字>.checks.json`，最后一行是 `wrote …`。`tokenize` 读处理好的切分文本和选定的分词器，写出 `train.bin`、`val.bin`、`test.bin`，以及 `offsets.npy` 和 `stats.json`，屏幕上印每个切分的行数、词元数、字节数和哈希字段。`manifest` 读预处理统计、分词器检查和分词统计，写 `data/manifest.json` 并印 `wrote data/manifest.json`；`check` 读清单，把里面列出的每个文件重新算哈希，印 `manifest OK: N files verified, schema 1` 或 `FAIL <路径>: …`。第 12 章和第 14 章讲切分、保留行和清单；第 27 章讲保留的那一块。

### 直接核对数据清单

```bash
python -m tinyllm.data check data/manifest.json
```

在 TinyLLM 检出目录运行。它读 `data/manifest.json`，以及清单里记下的数据集、处理后的文本、分词器、分词后的 bin 和偏移文件、还有列出的脚本，然后印 `manifest OK: N files verified, schema 1`，或者每个不一致的项印一行 `FAIL`。同一个检查也可以写成 `python scripts/prep_corpus.py check`；第 14 章展示的是模块形式。这条命令不碰模型，也不用 GPU。

### 训练、评估与采样

```bash
python -m tinyllm.train --config configs/c11m.yaml --out_dir runs/c11m --device cuda:0 --data-dir data
python -m tinyllm.evaluate --config configs/c11m.yaml --ckpt runs/c11m/ckpt.pt --split val --data-dir data
python -m tinyllm.sample --config configs/c11m.yaml --ckpt runs/c11m/ckpt.pt --tokenizer data/tok2048.model --device cuda:0
```

这三行是 README 的三个入口，在 TinyLLM 检出目录运行。`train` 读 YAML 配置、`data/manifest.json`、与配置词表匹配的分词器文件，以及分词后的 `train.bin`/`val.bin` 和偏移文件；它在 `--out_dir` 里写 `ckpt.pt`、`log.jsonl` 和一份配置副本 `config.yaml`。屏幕上印 `SDPA_BACKEND …`，带 `--compile` 时多一行 `COMPILE on`，然后是 `CONFIG_HASH …`、`FINAL_LOSS …`，有时还有 `LOSS_EXCL_WARMUP …` 和 `VAL {…}`。完整的 A-260K 训练在一张 12 GB 显卡上大约要三小时（第 0 章）；第 9 章的二十步冒烟用生成的配置、`--synthetic`、`--device cpu`，并把标准输出重定向到文件；第 20 章的 D-26M 实验额外加 `--steps 15250` 和 `--compile`。`evaluate` 读配置、检查点、选定的 `val` 或 `test` 的 bin 与偏移文件以及清单元数据；它印一个 JSON 指标对象（里面有损失、困惑度和每字节比特数等字段），加 `--report <路径>` 时把带哈希等固定信息的表头一起写进 markdown 报告。`sample` 读配置、检查点和分词器，印一个包含哈希、设备、样本和可选记忆化探针的 JSON，加 `--out <路径>` 时写出 `samples.md`；`--max-new-tokens`、`--seed`、`--probe-train-bin`、`--probe-n` 和 `--probe-samples` 是它的细化参数。第 1、23、24 章讲采样和记忆化探针；第 13 章和第 31 章讲为什么测试集只计分一次。

### 测吞吐

```bash
python -m tinyllm.train --config configs/a260k.yaml --synthetic --out_dir runs/2025-07-15-throughput --steps 500 --device cuda:0
```

没有 `scripts/bench.py`；吞吐是用训练命令本身在合成词元上测的，这样数据加载就从比较中拿掉了。报告里 b1m 和 a260k 的吞吐用 500 步；编译对比用 200 步，分别跑加与不加 `--compile` 的两种情况。这条命令只读配置，照常写 `runs/` 下的运行目录；墙钟时间从这次运行的日志里读，不另起计时器。第 21 章和第 22 章解释吞吐和编译比较能说明什么、不能说明什么。

### 跑书里的实验

```bash
python3 experiments/E1_loss_decomposition.py
python3 experiments/E2_gradient_step.py
python3 experiments/E6_mask_loss.py
../TinyLLM/.venv/bin/python experiments/E3_base_continuation.py
../TinyLLM/.venv/bin/python experiments/E4_single_story_overfit.py
../TinyLLM/.venv/bin/python experiments/E5_template_render.py
../TinyLLM/.venv/bin/python experiments/E7_sft_contract.py
python3 experiments/E8_d26m_ladder.py
python3 experiments/E9_phase3_results.py
python3 experiments/E10_lora_ledger.py
python3 experiments/E11_pipeline_ledger.py
```

十一条都在书仓库根目录运行。E1、E2、E6 只需要标准库：E1 把两个 B 时期报告的三个损失分箱重新合成，检查加总是否回到报告里的验证损失；E2 重放四词表的一步梯度，并断言手算页上的数值；E6 重放掩码损失的小表并断言同样的数值。E3、E4、E5 需要 TinyLLM 的虚拟环境：E3 加载归档的 C-11M 检查点，每个提示印出一段续写，并对照 `facts/experiments/E3.md` 里记录的输出印 `PASS` 或 `DIFF`；E4 在 CPU 上用一个故事训练一个很小的模型 100 步，读 `data/processed/train.txt` 和 `val.txt`，印出训练前后两个损失；E5 加载 `data/tok2048.model`，印出一个两轮对话模板的词元编号和分片。每个脚本都接受 `--tinyllm` 指向别的检出目录；E3 另有 `--device` 和 `--probs`，E4 有 `--trajectory`，E5 有 `--model`。第 4、8、11、25、26、28 章解释它们。E1、E2、E4、E5、E6 都不需要 GPU；E3 默认在 CPU 上跑，只有你显式传设备时才会用它。E7 读清单与检查清单配置，核对模板、掩码与验收线；E8–E11 只用标准库：E8 算 D-26M 的三档规模账，E9 复算第三阶段四条臂的选中结果，E10 复算 LoRA 适配器的账本，E11 复算整条后训练流水线的数据与产物账。第 20、22、29、30、31、39、40 章是它们的说明页。

### 生成图

```bash
python3 scripts/figures/build.py
python3 scripts/figures/build.py --check --quiet
```

在书仓库根目录运行。`build.py` 读 `figures/masters/*.svg` 或 `scripts/figures/fig_NN_k.py`，配上 `figures/labels/NN-k-slug.toml`，写出已提交的 `figures/<NN-k-slug>.{en,zh}.svg`；默认每渲染一对印一行，带 `--quiet` 就不印。加 `--check` 时它在内存里渲染并比较字节，这正是 `verify.sh` 采用的调用方式。标签表同时带两个语种，门禁 G8 负责检查术语表和「图上的数字必须来自事实表」这条规则。图的编号定义在各自章节里，所以读图注和论证要去对应的那一章。

## 常见误解

**「每一章的动手环节都是一条 tinyllm 命令。」** 时间线上那句口号是简写，不是对文件系统的字面描述。有些动手环节是 `python3 -c "…"` 对报告做的算术，有些是 `python3 experiments/E*.py` 脚本，有些是 `bash scripts/verify.sh` 这样的书检查，而数据流水线走的是 `scripts/prep_corpus.py`。TinyLLM 没有 `tinyllm` 控制台脚本，它的命令是 `python -m tinyllm.train`、`.evaluate`、`.sample` 和 `.data`。另一个意外是 benchmark 脚本：两个仓库里都没有 `scripts/bench.py`，表里说「bench」的地方指的是 `tinyllm.train --synthetic --steps …` 的一次运行。

**「索引里的命令在哪里都能安全运行。」** 每条命令都有工作目录、读取集合和代价。TinyLLM 的模块命令要求当前目录是 TinyLLM 检出并使用它的虚拟环境（或等价的、装了 torch、numpy、PyYAML 和 sentencepiece 的 Python）；书的脚本要求书仓库根目录，其中 `check-numbers.py` 还需要兄弟目录 `../TinyLLM`。这些命令都不依赖 `git`。代价把差距拉得很开：完整训练会写检查点，可能在 GPU 上跑上几个小时；E1、E2、E6 只是纯算术，门禁冒烟则是一次很小的 CPU 运行。有人把训练那一行贴进终端，以为是一个快速测试，那就是误读了它的用途。运行之前先看「读什么」那一列；只有在明确要跑冒烟或基准时才用 `--synthetic` 或 `--device cpu`。

**「命令存在，它的输出就已经被证明了。」** 门禁 G6 只检查每一处 `python -m tinyllm.<名字>` 是否对应兄弟包里存在的模块；它没法证明正文代码块里的参数今天仍被解析器接受，也不会替你跑书里的实验。真正固定输出的是第二层：门禁检查模板、数字标记、图和构建；`verify.sh` 把它们全跑一遍并印 `VERIFY OK`；报告和 `facts/experiments/E*.md` 保存了每章引用的实测结果。命令索引告诉你一个结论可以到哪里复现；记录下来的证据和门禁告诉你它在这棵树里已经复现过。一条命令跑起来印出一个数，只是一次观察，本身不是证书——这正是第 15 章对配置哈希做出的区分。

### 自测

1. 为什么本索引里没有一条命令叫 `tinyllm`？TinyLLM 真正暴露的四个 `python -m` 模块是哪四个？
2. 哪条命令能在不重写文件的情况下检查已提交的图与母版、标签表是否一致？哪个脚本会调用它？
3. 你想在不碰数据集的情况下测某个配置的吞吐，该用哪条命令、哪两个开关？报告里的墙钟时间从哪里来？
4. `python3 scripts/check-numbers.py --quiet` 检查什么？在缺少兄弟目录 `../TinyLLM` 的克隆上会发生什么？
5. 按代价从便宜到昂贵排列这三项并说明理由：`python3 experiments/E2_gradient_step.py`、`python3 experiments/E4_single_story_overfit.py`、一次完整的 `c11m.yaml` 训练。

## 本篇用到的证据

| 数量 | 值 | 来源 |
|---|---|---|
| 索引里的命令组 | 8 | 本附录（核对书、核对 TinyLLM、准备语料、数据核对、训练/评估/采样、测吞吐、实验、生成图） |
| TinyLLM 可执行模块 | 4 | `tinyllm/{train,evaluate,sample,data}.py` 的 `__main__` |
| 书里的实验脚本 | 6 | `experiments/E1_loss_decomposition.py` 到 `E6_mask_loss.py` |
| 带命令行的 TinyLLM 支持脚本 | 4 | `scripts/{prep_corpus,make_tokenizer,export_bin}.py` 加 `scripts/verify.sh` |
| 门禁自测的失败用例 | 22 | `python3 scripts/gate.py --selftest` |
| 书的验证链步骤 | 6 | `scripts/verify.sh` |
| 完整 A-260K 训练时间 | 一张 12 GB 卡上大约三小时 | 第 0 章；`reports/2024-05-25-a260k-baseline.md` |
