<!--
status: draft
kind: demo
evidence: 2026-11-07 gate report
-->

# 15 · 可复现性与闸门

## 问题

这本书里的每一个数字，都是别人在一台你没有的机器上、从某个提交、某份配置和某个数据文件算出来的。要让另一个
人把它重新跑出来，必须钉住哪些东西？而在相信任何一个新数字之前，这个项目自己会先检查什么？

## 先建立直觉

设想你照着一份公开的菜谱做菜，想把同一道菜做出来。有四样东西必须钉住：配料表（每种放多少）、面粉是哪个牌子
的那一袋、刀（粗切和细切是两道菜）、以及下锅的次序。这四样里换掉任何一样，做出来的就已是另一道菜，哪怕每一
步看起来一模一样。

一次训练也是被同样钉住的。**配置**说明模型多大、它怎么学习：宽度、层数、词表、批大小、学习率、步数。**数据
清单**说明读了哪些文本字节，并且为从它们写出的每个文件记下 sha256。**分词器**决定一个词元在哪里结束、下一个
在哪里开始，所以换一个分词器，就是在同一段文字上换了一道菜。**种子**则是下锅的次序：初始权重、dropout 掩码、
文档的洗牌、故事内部的随机截取，全都由它生出来。这四样都钉住，一次训练才是一次实验；少钉住一样，它就只是一
个听来的故事。

菜上桌之前，厨房还要过一份清单，而在这个项目里，这份清单就是一个脚本。`scripts/verify.sh` 就是那道闸门。它按
顺序做三件事——代码风格检查、测试套件、把一个极小的训练跑两遍——并在第一环失败的地方就停下来。图 15-1 画的
就是这条链，每一环下面写着它坏掉时的样子。

<figure>
{{#include ../../../figures/15-1-the-gate.zh.svg}}
</figure>

图 15-1 · 闸门是一条链——lint、测试套件（{{num:gate.v0_1.tests_passed}} 通过，
{{num:gate.v0_1.tests_skipped}} 跳过）、确定性的 smoke（最后一次损失 {{num:gate.v0_1.smoke_loss}}，耗时
{{num:gate.v0_1.wall_seconds}} 秒）、运行打印的 config hash、以及报告；每一环下方写着失败时的样子

图上的数字来自 v0.1 的闸门报告 `reports/gate-v0.1.md`：在一次新克隆上，闸门用了
{{num:gate.v0_1.wall_seconds}} 秒的 CPU 时间，`pytest` 报 {{num:gate.v0_1.tests_passed}} 通过、
{{num:gate.v0_1.tests_skipped}} 跳过，两次 smoke 跑完落在同一个损失 {{num:gate.v0_1.smoke_loss}}，然后才
打印 `VERIFY OK`。闸门报告的检查表里，这一条只占一行；本章就是把这一行拆开来讲。

**四颗钉子，逐个看。** 最容易说清的是配置哈希。`Config.config_hash` 把配置的字典序列化成键已排序、没有多余空
格的 JSON，再取 SHA-256，所以只要有一个字段不同，两个配置就不可能得到同一个哈希。`tinyllm/train.py` 在运行结
束时打印一行 `CONFIG_HASH`，报告把这串哈希抄在开头几行里。它并不是在宣布这次跑得好；它只是说：这次跑的就是这
个形状。

清单的 sha256 走的是另一条路：报告点名清单，清单点名每个产物以及它自己的 sha256，`verify_manifest` 在运行前把
每个文件重新哈希一遍。于是一个被截断的 `val.bin`、一条被重新分词过的流，都没法冒充冻结好的那一条——哈希链会
在第一个变了的文件那里断掉。分词器的 sha256 是同一个想法用在词表上：清单的 `tokenizers` 块为 `tok512.model`
与 `tok2048.model` 各记一个哈希，训练命令既可以用 `--tokenizer-sha` 显式传入，也可以从它加载的文件现算。检查
点里存着训练时用的分词器哈希，把它当底座加载做另一次训练时，哈希对不上就直接报错，而不会悄悄把两套词表配在
一起。

最容易被读者漏掉的钉子是种子，因为它只是配置文件里的一个整数。`TrainConfig.seed` 的默认值是
{{num:era_a.a260k.seed}}，仓库里每一份配置也都写了它；`seed_everything` 在建模型之前把 Python 的 `random`、
NumPy 和 PyTorch（有 CUDA 设备时还包括 CUDA 的生成器）一起播种。再往下一层，`DocumentSampler` 把同一个数当作
`base_seed`，每个 epoch 用 `base_seed + epoch` 另起一个，这就是第 14 章那些窗口也能复现的原因。种子本身就是
配置的一个字段，所以它已经落在配置哈希里；2026 年之后的报告还会在配置那一行明写 `seed 1234`，闸门自己写下
的 smoke 配置里则写着 `seed: 0`。想要同样的批次、同样的 dropout 掩码、同样的初始权重，就必须是同一个整数。

**闸门是一条链。** `scripts/verify.sh` 的第一步是 `ruff check tinyllm tests`——它是个 linter，不是格式化器。
它抓的是那种看起来什么都没发生的失败：一个没用上的导入、一个只在没人走的分支里才定义的名字、测试文件里的语
法笔误。它不到一秒就失败，脚本随即停下，于是后面的步骤不会跑在一棵根本解析不了 Python 的树上。第二步是
`pytest -q tests`。它抓的是被破坏的不变式：不再等于闭式账本的那个参数数目（第 7 章）、改一个字段却不再动的
配置哈希（第 19 章）、切分的四段行范围、第 6 章那套 bpb 算术。第三步最容易被当成老古董：在一个极小的模型上
用合成词元、种子 0 跑二十步，**跑两遍**，两行 `FINAL_LOSS` 都必须有限，并且相差不超过
{{num:gate.tolerance}}。它抓的是那种让每条单元测试都保持绿色、却仍然动了算术的改动：损失里求和的次序变了、
优化器更新的位置错了、只有两步相互作用之后才显形的掩码错误。

这套算术写在公式一节；这里值得先讲一段它的历史。同样三步在 2024-06-22 的 Era A 闸门报告里就出现过：
{{num:era_a.gate.tests}} 条测试、{{num:era_a.gate.wall_seconds}} 秒，smoke 落在
{{num:era_a.gate.smoke_loss}}。两年、很多提交之后，v0.1 的清洁克隆闸门报告记的是
{{num:gate.v0_1.tests_passed}} 条测试、{{num:gate.v0_1.wall_seconds}} 秒，smoke 仍是
{{num:gate.v0_1.smoke_loss}}——小数点后第六位都一模一样。测试变多是因为项目变大了；耗时变了是因为那是另一
块 CPU。损失没有动，而这正是要点：一个极小的模型、一个固定的种子、一套固定的算术栈，是项目在周围一切都变了
的时候仍然保持不动的量具。这个数字本身就证明了训练路径算出来的还是它以前算的那个东西。

**闸门不管的那一半。** 闸门钉住的是机器和代码，关于尺子它一个字都没说。第 13 章那套纪律是另一半：测试行只在
2026-11-07 的那份报告里被打过一次分——A-260K 是 {{num:test.a260k.bpb}} bpb，C-11M 是
{{num:test.c11m.bpb}}——而第 5,000–9,999 行，也就是那 {{num:splits.reserved.stories}} 条保留行，被计数之后
跳过，好让后面的阶段还拥有一块没人读过的故事。一个证明代码可复现的闸门，证明不了这场考试是公平的；一场公平
的考试，也证明不了代码现在算出的还是同一个损失。两样都得有，而且它们是两种分开的习惯：一个是脚本，另一个是
关于你允许自己看什么的规矩。

## 公式

闸门是一个合取：只有当此前每一步都通过、并且最后一步的两个数相符时，它才通过。记风格检查的退出码为 $r$，
`pytest` 的退出码为 $p$，两次 smoke 跑的最后损失为 $L_1, L_2$（单位是每词元 nat），那么打印 `VERIFY OK` 的
条件是

$$ \text{VERIFY OK} \iff (r = 0) \wedge (p = 0) \wedge (|L_1 - L_2| < 10^{-6}) $$

脚本里还有一条条件：$L_1$ 与 $L_2$ 都必须有限，否则两个 `nan` 会让这个比较怎么写都不成立、或者怎么写都成
立。用 v0.1 的数算一遍：两次运行都印出 {{num:gate.v0_1.smoke_loss}}，于是 $|L_1 - L_2| =$
{{num:gate.smoke.diff}}，小于容差 {{num:gate.tolerance}}。脚本自己那一行断言是 `assert abs(a - b) < 1e-6`，
注意它是严格小于：差值恰好等于 {{num:gate.tolerance}}——也就是印出来的损失在小数点后第六位上差一个单位——
就会失败。而这一个单位就是全部余量：两次运行必须印出完全相同的六位数字。

闸门的另一半不是容差，而是身份，它不需要单位：配置哈希是把配置的字典按排好序的键、紧凑的分隔符序列化成
JSON 之后取的 SHA-256，所以它没有大小——它只回答“一样还是不一样”。哈希比较是精确的，因为字节就是字节；smoke
的比较带容差，因为浮点加法不满足结合律。这就是为什么这条链上既需要一次精确对照，也需要一次带容差的对照，而
那五行计算哈希的代码就在下一节。

## 在 TinyLLM 里看哪里

哈希是 `tinyllm/config.py` 里 `Config` 的一个五行属性：

```python
@property
def config_hash(self) -> str:
    blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
```

`to_dict()` 就是 `asdict(self)`，所以带默认值的每个字段也都在被哈希的那个字典里。这个细节有一个看得见的后
果：2024 年的报告为 `configs/a260k.yaml` 印的是 `e5f43981…`，2026-04-18 的报告为同一个文件印的是
`b625f24b…`，因为 `tinyllm/config.py` 中间多了一个字段——跟着梯度累积一起加入的 `grad_accum`。把今天这次序
列化里的那一个键删掉，哈希就回到 `e5f43981…`。所以哈希钉住的是**解开默认值之后的**配置，连模式一起钉；这
才是配置哈希诚实的含义，也是为什么一份报告的哈希只跟同一份代码跑出来的结果可比。

`tinyllm/train.py` 是取这些钉子的地方。`seed_everything(cfg.train.seed)` 在模型建好之前执行；`seed_everything`
播 `random`、`np.random`、`torch.manual_seed`，有 CUDA 设备时还播 `torch.cuda.manual_seed_all`。`main` 快结束
时打印 `CONFIG_HASH` 与 `FINAL_LOSS`，`save_checkpoint` 把 `config_hash`、`manifest_sha256`、
`tokenizer_sha256` 和权重一起存下。非合成数据的运行时，它会自己去哈希 `data/manifest.json` 和加载的分词器文
件；`--manifest-sha` 与 `--tokenizer-sha` 则允许调用方把别处验过的值传进来。`init_from_checkpoint` 把检查点
里存的分词器哈希与期望值相比，不等就抛出
`ValueError("init_from checkpoint tokenizer_sha256 mismatch")`——这是拒绝，不是警告。

`scripts/verify.sh` 短得可以一口气读完。在新克隆上真正要紧的是第二步的那个分支，因为它决定了“所有测试都通过
了”在数据文件不在场时是什么意思：

```bash
if [ -f data/processed/train.txt ]; then
  "$PY" -m pytest -q tests
else
  echo "(data split not downloaded; skipping data-artifact hash test)"
  "$PY" -m pytest -q tests -k "not test_manifest_hashes_verify"
fi
```

脚本自己写出一份 `smoke.yaml`（宽度 64、两层、词表 128、批 4、块 64、二十次迭代、种子 0），在 CPU 上用合成词
元把 `tinyllm.train` 跑两遍，然后比较两行 `FINAL_LOSS`。`tests/test_determinism.py` 是同一个实验写成测试——
它的文档字符串说“20-step CPU smoke with seed 0, run twice: same final loss to 1e-6, finite, decreased”——还多两
条脚本没有的断言：损失比第一步时下降了、词元数是 $20 \times 4 \times 64$。`tests/test_config.py` 守着哈希的三
条性质（确定、等于重新哈希的规范 JSON、改一个字段就会变），而 `tests/test_dataset.py` 里的
`test_manifest_hashes_verify` 就是那条在没有物化清单时会跳过的数据产物检查。

## 动手

闸门只有一条命令。这里引的是 2026-10-17 那份清洁克隆报告，而不是在本章重跑，因为它要导入 PyTorch，还要跑一
段二十步的训练循环：

```
bash scripts/verify.sh
```

那份报告的结果是：`ruff` 干净，`pytest` **{{num:gate.v0_1.tests_passed}} 通过、
{{num:gate.v0_1.tests_skipped}} 跳过**，smoke 印出
`{{num:gate.v0_1.smoke_loss}} / {{num:gate.v0_1.smoke_loss}}`，并在
{{num:gate.v0_1.wall_seconds}} 秒内给出 `VERIFY OK`。四条跳过是那些需要克隆里没有的产物的测试：数据产物哈希
检查、可选的 HuggingFace 对齐测试、需要检查点的导出集成测试、以及五千条真实故事的词元测试。在一份完整的本
地检出上，哈希测试会正常运行，把清单点名的 {{num:gate.clean_clone.manifest_files}} 个文件重新哈希一遍；v0.1
的闸门报告把两种情形——清洁克隆与完整本地——都记成 `PASS`，两次的 smoke“完全相同”。

下面两条检查只用 CPU、不需要 PyTorch，而且适合你自己动手。先从配置里读出那颗钉子：它的种子，以及它哈希的
前十二个十六进制字符。

```
python3 -c "from tinyllm.config import load_config; c=load_config('configs/a260k.yaml'); print(c.train.seed, c.config_hash[:12])"
```

它印出 `1234 b625f24b91a3`。种子就是配置最后一行写的那个，哈希则是每次调用都从解开默认值后的字段重算出来
的。接着，从清单里读出分词器那两颗钉子：

```
python3 -c "import json; m=json.load(open('data/manifest.json')); print(m['tokenizers']['tok512']['sha256'][:12], m['tokenizers']['tok2048']['sha256'][:12])"
```

它印出 `bfb02e0d607b 4ad6d9b88409`。这两个字符串就是一份报告里的 `tokenizer sha256` 必须对上的东西；如果分
词器被重新训练、清单也改了，那么清单和每一个用旧分词器训练出来的检查点都会对不上。两条检查都不训练任何东
西，也不要 GPU——它们是可复现性里“同样的输入”那一半，而 `verify.sh` 是“同样的输出”那一半。

## 三条常见误解

**误解一——“可复现意味着在任何机器上都是同一串数字”。** smoke 的相等是**同一套栈内**的相等：同一台机器、同
一个 PyTorch 构建、同一批核函数。把同一次小跑搬到别的设备上，最后几位就会动，因为浮点加法不满足结合律：
2025-10-18 在 GB10 上的 smoke 印的是 {{num:dev.gb10.smoke_loss}}，而 CPU 闸门 smoke 是
{{num:era_a.gate.smoke_loss}}，两者相差 {{num:gate.smoke.gb10_delta}}，报告自己的说法是 CPU 闸门那个数与它
“相符到 8e-5”。在真实运行上跨三块 GPU，一致的程度是千分之一个 bpb（第 21 章）。这就是为什么一份报
告要在哈希旁边写明设备、dtype 和 PyTorch 版本：哈希钉住输入，而栈之所以也要写明，是因为输出会跟着它在最后
几位上动。

**误解二——“测试数就是闸门；跳过的测试算通过；smoke 是老古董”。** 一条跳过的测试什么也没证明：它只是说这
条测试要测的东西不在这儿。在清洁克隆上有四条跳过，诚实的读法是“测了 {{num:gate.v0_1.tests_passed}} 条，
{{num:gate.v0_1.tests_skipped}} 条在这里没被跑到”，而不是“{{num:gate.v0_1.tests_passed}} 加
{{num:gate.v0_1.tests_skipped}} 条都通过”。smoke 也不是老古董：它是唯一一条端到端地跑训练循环的链环。测试都是
单元规模的；一个让每一条测试都保持绿色、却仍然在二十步之后把损失挪走的改动，会通过第二步、在第三步失败。第
三步确实在干活的证据，不是它曾经失败过——而是它的数字一直停在 {{num:gate.v0_1.smoke_loss}}，而套件从
{{num:era_a.gate.tests}} 条长到了 {{num:gate.v0_1.tests_passed}} 条。

**误解三——“报告里的哈希是这次运行正确的证书”。** 哈希是身份，不是判决。它说的是配置、清单、分词器和检查
点就是报告声称的那几个；一个选得很糟的学习率、一个有泄漏的切分、一个写错了的指标公式，照样可以被忠实地哈希
下来。它也比“配置文件没变”要窄：上面那个 a260k 的例子说明，配置的**模式**多一个字段，哈希就会动；第 20 章
则说明，某一次运行用 `--steps` 覆盖了一个值，哈希也会动。所以哈希相同只意味着两次运行的配置一模一样，并不意
味着哪一个结果值得相信。值得相信来自本书其余的规矩：第 13 章的切分纪律、`standards/metrics.md` 里的协议、以
及把数字和产生它的那个哈希印在一起的报告。

### 自测

1. 在 `scripts/verify.sh` 里，两行 `FINAL_LOSS` 必须满足哪两条条件，脚本才会打印 `smoke OK`？如果第二次比第
   一次多印出 {{num:gate.tolerance}}，是哪一条不成立？
2. 在一个没有 `data/processed/train.txt` 的克隆上，`verify.sh` 会怎样改动它的 `pytest` 调用？它会打印什么来
   解释这个改动？被排除的是哪条测试，它在完整检出上做什么？
3. Era A 的闸门报告是 {{num:era_a.gate.tests}} 条测试、{{num:era_a.gate.wall_seconds}} 秒，v0.1 的闸门报告是
   {{num:gate.v0_1.tests_passed}} 条测试、{{num:gate.v0_1.wall_seconds}} 秒，smoke 损失相同。其中哪一对数字是
   训练路径稳定的证据，哪一对不能跨机器比较？为什么？
4. `configs/a260k.yaml` 今天哈希到 `b625f24b…`，而 2024 年的报告为同一个文件印的是 `e5f43981…`。变的是什么？
   这对“跨一次 `tinyllm/config.py` 的改动去比较哈希”意味着什么？
5. 闸门检查的是代码能不能复现它的算术；第 13 章的规矩是测试行只被打过一次分、保留行从未被读过。用一句话说
   出各自保护的是什么，并各指出一个它抓不住的失败。

## 本章用到的证据

| 数字 | 取值 | 来源 |
|---|---|---|
| v0.1 清洁克隆闸门：通过、跳过、smoke、耗时 | {{num:gate.v0_1.tests_passed}} / {{num:gate.v0_1.tests_skipped}} / {{num:gate.v0_1.smoke_loss}} / {{num:gate.v0_1.wall_seconds}} 秒 | `reports/gate-v0.1.md` |
| Era A 闸门（作对照）：测试、耗时、smoke | {{num:era_a.gate.tests}} / {{num:era_a.gate.wall_seconds}} 秒 / {{num:era_a.gate.smoke_loss}} | `reports/2024-06-22-gate.md` |
| GB10 上的 smoke 损失 | {{num:dev.gb10.smoke_loss}} | `reports/2025-10-18-gb10-smoke.md` |
| 完整检出上重新哈希的清单文件数 | {{num:gate.clean_clone.manifest_files}} | `reports/2026-10-17-gate.md` |
| smoke 的差值与容差 | {{num:gate.smoke.diff}} / {{num:gate.tolerance}} | 本章依 `scripts/verify.sh` 手算 |
| GB10 与 CPU 两次 smoke 的差 | {{num:gate.smoke.gb10_delta}} | 依两份 smoke 报告手算 |
| 只打一次分的测试行：A-260K / C-11M | {{num:test.a260k.bpb}} / {{num:test.c11m.bpb}} | `reports/2026-11-07-test-once.md` |
| 从未被物化的保留行 | {{num:splits.reserved.stories}} | `reports/2026-03-21-splits.md` |
| 仓库里配置的种子 | {{num:era_a.a260k.seed}} | `configs/a260k.yaml` |
| 哈希、种子与检查 | `config_hash`、`seed_everything`、`CONFIG_HASH`、`FINAL_LOSS`、`save_checkpoint` | `tinyllm/config.py`；`tinyllm/train.py` |
| 闸门三步 | `ruff check tinyllm tests`、`pytest -q tests`、`-k "not test_manifest_hashes_verify"` | `scripts/verify.sh` |
| 测试 | `test_determinism_smoke`、`test_config_hash_deterministic_and_canonical`、`test_manifest_hashes_verify` | `tests/test_determinism.py`；`tests/test_config.py`；`tests/test_dataset.py` |
