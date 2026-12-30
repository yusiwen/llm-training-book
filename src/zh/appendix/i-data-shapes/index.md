<!--
status: draft
kind: demo
evidence: data/processed/val.jsonl; data/processed/sft_train_100k.jsonl; data/processed/pref_train_50k.jsonl; data/processed/rlvr_train.jsonl; data/tokenized/tok2048/val.bin; data/manifest.json; tinyllm/sft.py; tinyllm/verify.py; scripts/build_sft_data.py; scripts/build_pref_data.py; scripts/build_pref_data_v2.py; scripts/build_rl_data.py
-->

# 附录 I · 训练数据的样子

## 问题

预训练与后训练的训练数据，一条到底长什么样？一行里有哪些字段、谁造它、模型看见什么、哪些位置被计分？

本附录是标本页，不是新的测量。每段样本都逐字抄自 TinyLLM 以种子 1234 新造出来的文件：行号、族名、词元数都是文件自己的字段，长字符串截短处用 `…` 标出。文件与许可见附录 F，怎么造见第 27、39 章，怎么吃见第 9、28、35 章。

## 先建立直觉

训练数据有两种形状，它们的差别就是后训练的大部分内容。**预训练数据是裸文本**：一行一篇故事，没有 question 字段，没有模板，没有掩码，每个词元都是目标。**后训练数据是结构化的行**：字段里装着一条指令和它的回答（SFT），装着同一问题的两个候选回答（偏好对），或者装着一条提示加一个判定回答的程序（RLVR）。下面这张表列出六种形状，每一节再把它们原样摊开。

| 形状 | 一行住在哪（字段，谁造） | 模型看见什么、谁计分 | 深读 |
|---|---|---|---|
| 预训练文本 | `val.jsonl` —— `text`（`prep_corpus.py`） | 裸故事，无模板；每个词元都计分 | 第 12、13 章 |
| 预训练窗口 | `tok2048/val.bin` —— 一串 uint16 id，没有字段（`prep_corpus.py tokenize`） | 512 个 id；`labels` 是同一串 id、填充 −1；错位发生在模型里 | 第 14 章 |
| SFT 对 | `sft_train_100k.jsonl` —— `row`、`question`、`story`（`build_sft_data.py`） | 模板 v1 渲染；提示掩掉、回答计分 | 第 26、27、28 章 |
| 偏好对 | `pref_train_50k.jsonl` —— `row`、`question`、`chosen`、`rejected`、`family`、`chosen_tokens`、`rejected_tokens`（`build_pref_data_v2.py`） | 同一问题下的两个回答；RM 与 DPO 各自渲染自己那一轮 | 第 32、34 章 |
| 可验证提示 | `rlvr_train.jsonl` —— `id`、`split`、`row`、`family`、`subject`、`prompt`、`checks`（`build_rl_data.py`） | 渲染提示；每条检查都过才得 1 | 第 35 章 |
| GRPO 组 | 没有文件，每步现组一条提示 × $G$ 个回答（`tinyllm/grpo.py`） | 奖励折成组内优势 | 第 35 章 |

### 1. 预训练：一行是裸文本

`val.jsonl` 第一行的 `text` 值（在一个句子后截断）：

```json
{"text": "Once upon a time, there was a big, white fence. Anna was a little girl who loved to play games. She liked to see how fast she could run around the fence. One day, when she was running around the fence, she felt dizzy! …"}
```

一个字段，一篇故事。`val.jsonl` 有一万行，一行一条；`val.txt` 是同样的故事排成纯文本、一行一条；语料原先的 parquet 也只有 `text` 一列。行号就是切分行号：测试集是 0–4,999，保留行 5,000–9,999 从不写进任何文件，验证集是 10,000–19,999，训练集从 20,000 起（第 13 章）。这一行里没有哪里写着「问题」或「回答」：预训练在每一个词元上用的是同一个下一词元损失（第 5 章）。

### 2. 预训练：模型看见的是 id，不是文本

开训之前故事先变成一串 uint16 的 id，每篇故事两头用 `BOS` 与 `EOS` 夹住，另配一个偏移数组记着每篇从哪里开始。下面是 Era B 验证流的前十六个 id：

```
ids     [1, 432, 440, 261, 403, 1997, 406, 286, 261, 350, 1997, 1580, 1967, 1989, 770, 286]
pieces  <s> ▁Once ▁upon ▁a ▁time , ▁there ▁was ▁a ▁big , ▁white ▁fence . ▁Anna ▁was
first offsets: [0, 219, 375]
```

id 1 是 `<s>`，第一篇故事占 `ids[0:219]`。采样器抽的是文档而不是行，在一篇文档内部截一个 512 词元的窗（短故事补垫，绝不和下一篇拼在一起）。一个窗返回的东西是这样：

```
x       1   432  440  261  403  1997  ...  0    0    0    0
labels  1   432  440  261  403  1997  ...  -1   -1   -1   -1
```

`labels` 是 `x` 的拷贝，只有填充位置写成 −1；没有哪个位置因为「属于提示」而被掩掉，因为根本没有提示。错开一位这件事发生在模型里面：它把 `logits[:, :-1]` 和 `labels[:, 1:]` 对起来算（第 9、14 章）。每一个真实词元都是目标。

### 3. SFT：一行是一问一答

`sft_train_100k.jsonl` 第一行（`story` 在一个句子后截断）：

```json
{"row": 1868566, "question": "Tell a short story that begins with \"One day, a little girl named Lily felt uncomfortable\"", "story": "One day, a little girl named Lily felt uncomfortable. Her throat hurt and she felt hot. …"}
```

三个字段，也没有词元计数——词元是加载时才算的。`row` 是它在语料里的来源行（永远不低于 20,000）；`question` 是按四条固定句式从故事第一句派生出来的；`story` 就是那篇故事。一行就是一轮。十万对的那次构建里有 {{num:sft.data.pairs100k}} 对训练数据、{{num:sft.data.heldout_pairs}} 对来自保留行的 held-out 数据。

### 4. SFT：模型看见渲染好的轮，只有回答计分

这一行按模板 v{{num:sft.template.version}}（`tinyllm/sft.py`）渲染出来是这样：

```
<s> User: Tell a short story that begins with "One day, a little girl named Lily felt uncomfortable" </s> <s> Assistant: One day, a little girl named Lily felt uncomfortable. Her throat hurt and she felt hot. … </s>
```

`make_example()` 把这一轮变成两条 512 槽的数组。一直数到 `Assistant:` 这几个角色片为止都是提示，携带 −1——包括收束用户轮的 `</s>`、第二个 `<s>` 和角色词本身；第一个计分位置是故事的第一个词元，收尾的 `</s>` 也计分。在这对真实数据的交界处：

| 位置 | … | 38 | 39 | 40 | 41 | 42 | 43 | 44 | … | 197 | 198–511 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `x` | … | `ss` | `ist` | `ant` | `:` | `▁One` | `▁day` | `,` | … | `</s>` | `0`（填充） |
| `labels` | … | −1 | −1 | −1 | −1 | `▁One` | `▁day` | `,` | … | `</s>` | −1 |

提示的最后一个位置是 `Assistant:` 的冒号；写在那里的 −1 就是提示不被计分的原因，而第一个计分标签是回答的第一个词元，由那个冒号预测出来。整对到位置 197 的 `</s>` 为止，198 往后都是填充（`x = 0`、`labels = −1`）。放不进 512 词元的对在构建时就被丢掉，不会被截断成一半拿去训练。

### 5. 偏好：一行是同一问题的两个回答

`pref_train_50k.jsonl` 第一行，排版展开、字符串截短：

```json
{
  "row": 1092434,
  "question": "Tell me a story about a little girl named Mia.",
  "chosen": "Once upon a time, there was a little girl named Mia. She lived on a small planet far away. Mia had a friend named Tom. They liked to play and have fun together. …",
  "rejected": "Once upon a time, there was a little girl named Mia. Mia had a friend named Tom. Now, they could all sleep and be friends. One day, Tom said, \"Mia, I can't sleep. …",
  "family": "shuffle_sentences",
  "chosen_tokens": 165,
  "rejected_tokens": 165
}
```

`chosen` 是原故事；`rejected` 是同一篇故事被改坏——不是另一个模型的回答，也不是人的标注。四个族，各自带着它承诺的长度控制：

| `family` | `rejected` 怎么来的 | 真行号 | `chosen_tokens` / `rejected_tokens` |
|---|---|---|---|
| `shuffle_sentences` | 句子打乱，且绝不打回原顺序 | 1092434 | 165 / 165 |
| `swap_last_two` | 最后两句互换 | 1003477 | 86 / 86 |
| `wrong_story` | 换一篇词元长度在 ±5% 以内的别的故事 | 1665338 | 79 / 79 |
| `truncated` | 在句子边界把故事切短 | 53596 | 96 / 48 |

第 1003477 行（`swap_last_two`）的 rejected 结尾是 `… It was yummy! He thought it was the best treat ever! The ostrich ate it all and was happy.`，而同一行的 chosen 结尾是 `… It was yummy! The ostrich ate it all and was happy! He thought it was the best treat ever!`——同样两句话，换了个顺序。两个 token 字段是模板下的回答长度、不含问题；前两个族要求两者完全相等，`wrong_story` 容差百分之五，`truncated` 生来更短。`family` 就是奖励模型报告切分的那个族；对文件里不存渲染好的提示，因为 RM 与 DPO 各自渲染自己的一轮。五万对的那次构建有 {{num:p3.data.train}} 对训练数据。

### 6. RLVR：一行是提示加判定它的检查

`rlvr_train.jsonl` 里四个族的各第一条训练行：

```json
{"id": "train-subject-0000", "split": "train", "row": 1379462, "family": "subject", "subject": "a proud chair", "prompt": "Tell me a story about a proud chair.", "checks": {"subject": "a proud chair"}}
{"id": "train-two_subjects-0000", "split": "train", "row": 1972133, "family": "two_subjects", "subject": "a cheerful cat named Tom", "prompt": "Tell me a story about a cheerful cat named Tom and a big sandbox in the park.", "checks": {"subject": "a cheerful cat named Tom", "subject2": "a big sandbox in the park"}}
{"id": "train-target_word-0000", "split": "train", "row": 216288, "family": "target_word", "subject": "a girl", "prompt": "Tell me a story about a girl that uses the word \"where\".", "checks": {"subject": "a girl", "word": "where"}}
{"id": "train-three_sentences-0000", "split": "train", "row": 363134, "family": "three_sentences", "subject": "a big fish", "prompt": "Tell me a story about a big fish in exactly three sentences.", "checks": {"subject": "a big fish", "sentences": 3}}
```

`prompt` 走同一个模板 v{{num:sft.template.version}} 渲染；`checks` 原样递给 `tinyllm/verify.py` 的 `verify()`；奖励是二值的——每条检查都过给 1，任何一条不过给 0。`row` 指回这条提示派生自的 SFT 行，所以三个切分继承同一块行岛屿：训练提示来自训练行，held-out 文件来自 held-out 对，而 held-out 对来自保留行。每个族贡献 {{num:rlvr.per.train}} 条训练提示、{{num:rlvr.per.dev}} 条 dev、{{num:rlvr.per.heldout}} 条 held-out；总数是 {{num:rlvr.train}} / {{num:rlvr.dev}} / {{num:rlvr.heldout}}。

### 7. GRPO：组是现组出来的，从不落盘

没有任何文件存着 GRPO 的样本。每一步训练器取一条提示行，从当前策略采 $G$ 个回答，用这一行的 `checks` 逐个验，再把对错折成组内优势（第 35 章）。假设四个回答的对错是 `(1, 1, 0, 0)`：

| 回答 | `checks` | 奖励 | 优势 |
|---|---|---|---|
| 1 | 全过 | 1 | +1 |
| 2 | 全过 | 1 | +1 |
| 3 | 有一条挂 | 0 | −1 |
| 4 | 有一条挂 | 0 | −1 |

优势的均值是零，正负号如上——用的是代码里的总体标准差约定，两个标准差约定的算术第 35 章手算过；全过或全挂的「平组」优势全为零。

## 公式

形状的差别落在损失作用在哪里，每种形状各是一行。预训练对所有真实词元求和：

$$ L_{\text{pre}}(\theta) = -\frac{1}{T}\sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t}) $$

SFT 只对计分位置求和，也就是 `labels` 不是 −1 的那些位置：

$$ L_{\text{SFT}}(\theta) = -\frac{1}{|S|}\sum_{j \in S} \log p_\theta(x_j \mid x_{<j}), \quad S = \text{计分位置} $$

RLVR 把目标换成一个程序判决，偏好两条臂把两个回答折成一个标量（第 32、34 章）：

$$ r = \mathbf{1}[\text{check 全过}] $$

$$ \hat{A}_i = \frac{r_i - \bar{r}}{\sigma_r} $$

最后一行是 GRPO 的一个组：同一条提示、$G$ 个回答、各一个奖励，折成各一个优势。

## 在 TinyLLM 里看哪里

行住在 `data/processed/`，流住在 `data/tokenized/tok2048/`；这些 `.jsonl` 与 `.bin` 一个都没有进 git，仓库里的数据文件除两个分词器模型外只有 `data/manifest.json`。行是从原始 parquet 确定性重建的：先 `scripts/prep_corpus.py` 做切分与分词，然后 `scripts/build_sft_data.py build --tag 100k`、`scripts/build_pref_data.py build`、`scripts/build_pref_data_v2.py build` 与 `scripts/build_rl_data.py build` 写出四族文件。每个 builder 另有一个 `check` 子命令，重哈希它的文件、重读每一个行号；manifest 里记着模板串与它的 sha256、builder 的 sha256、提示行的检查器 sha256，以及每个文件的行区间与计数（`manifest["sft"]`、`["pref"]`、`["pref_50k"]`、`["rlvr"]`）。

读的一侧：`tinyllm/data.py` 里是 `DocumentSampler`（512 词元的窗、补垫与 `labels` 掩码）；`tinyllm/sft.py` 里是 `TEMPLATE`、`prompt_ids()`、`turn_ids()` 与 `make_example()`；`tinyllm/verify.py` 里是消费 `checks` 的 `verify()`；`tinyllm/reward.py` 与 `tinyllm/dpo.py` 从对行自己渲染偏好轮。本附录里的每一行都来自同一次种子 1234 的构建，行号与 `data/manifest.json` 对得上，不必只凭这几页相信。

## 动手环节

在已经把数据建好的 TinyLLM 检出目录里，打印每种形状的第一行——不要 GPU，不要训练：

```
python3 - <<'PY'
import json, pathlib
for name in ("val.jsonl", "sft_train_100k.jsonl", "pref_train_50k.jsonl", "rlvr_train.jsonl"):
    with open(pathlib.Path("data/processed") / name) as f:
        row = json.loads(f.readline())
    print(name, "|", len(row), "fields")
    for k, v in row.items():
        s = v if isinstance(v, str) else json.dumps(v)
        print(f"  {k:14s} {s[:52]}{'…' if len(s) > 52 else ''}")
PY
```

它打印：

```
val.jsonl | 1 fields
  text           Once upon a time, there was a big, white fence. Anna…
sft_train_100k.jsonl | 3 fields
  row            1868566
  question       Tell a short story that begins with "One day, a litt…
  story          One day, a little girl named Lily felt uncomfortable…
pref_train_50k.jsonl | 7 fields
  row            1092434
  question       Tell me a story about a little girl named Mia.
  chosen         Once upon a time, there was a little girl named Mia.…
  rejected       Once upon a time, there was a little girl named Mia.…
  family         shuffle_sentences
  chosen_tokens  165
  rejected_tokens 165
rlvr_train.jsonl | 7 fields
  id             train-subject-0000
  split          train
  row            1379462
  family         subject
  subject        a proud chair
  prompt         Tell me a story about a proud chair.
  checks         {"subject": "a proud chair"}
```

第二个检查只用标准库读流的前十六个 id（uint16，每个词元两字节，小端）：

```
python3 - <<'PY'
from array import array
ids = array("H")
with open("data/tokenized/tok2048/val.bin", "rb") as f:
    ids.frombytes(f.read(32))
print(list(ids))
PY
```

它打印：

```
[1, 432, 440, 261, 403, 1997, 406, 286, 261, 350, 1997, 1580, 1967, 1989, 770, 286]
```

拿一行 RLVR 的副本，改掉一个 `"checks"` 的值——比如把 `"subject"` 改成 `"a proud cat"`——提示与它自己的检查就对不上了；RLVR 能测量的东西就是这点形状（第 35 章）。把一行 SFT 的故事改掉，`scripts/build_sft_data.py check` 就不再是绿的，因为那一行的 `row` 已经指不回它派生自的故事了。

## 常见误解

**「预训练的行也有 question 和 answer 字段，只是模型不管它们。」** 不对：预训练的一行只有一个 `text` 字段，没有要掩掉的问题，也没有要渲染的模板；预训练在每个词元上用同一个下一词元损失。question 与 answer 的分工，是 SFT builder 从一篇故事里派出一对时才出现的。

**「`rejected` 是另一个模型、或者人写的更差回答。」** 不对：`rejected` 是 `chosen` 那篇故事自己被改坏的结果——句子打乱、末两句互换、换成一篇长度相近的故事，或者被切短。文件里没有教师模型，没有人类偏好标注；`family` 记着是哪一种改法，两个 token 字段记着长度控制。

**「后训练的行是模型没见过的新文本。」** 不对：SFT、偏好与 RLVR 的行都派生自同一批语料行（训练行 20,000 及以后），模型在预训练时已经读过这些故事。只有 dev 与 held-out 的对来自 5,000–9,999 的保留行——也正因为这样，每条臂才带着一把保留护栏（第 36 章）。

### 自测

1. 哪种形状有 `question` 字段，哪种只存 `text`？每种字段各自从哪里来？
2. 在预训练窗口里，`labels` 哪些位置被掩掉？错开一位发生在哪里？
3. SFT 渲染后的轮里，计分从哪个位置开始？收尾的 `</s>` 计不计分？
4. 说出偏好对的四个族以及各自的长度控制；`chosen_tokens` 与 `rejected_tokens` 数的是什么？
5. `two_subjects`、`target_word` 与 `three_sentences` 的 `checks` 里各装了什么？有一条检查挂了，奖励是多少？

## 本附录用到的证据

| 数量 | 值 | 来源 |
|---|---|---|
| SFT 模板版本 | v{{num:sft.template.version}} | `data/manifest.json`；E7.md |
| SFT 训练对（十万那次构建） | {{num:sft.data.pairs100k}} | E7.md |
| SFT held-out 对 | {{num:sft.data.heldout_pairs}} | E7.md |
| 偏好对（五万那次构建） | {{num:p3.data.train}} | E11.md |
| RLVR 每族（训练 / dev / held-out） | {{num:rlvr.per.train}} / {{num:rlvr.per.dev}} / {{num:rlvr.per.heldout}} | E11.md |
| RLVR 总数（训练 / dev / held-out） | {{num:rlvr.train}} / {{num:rlvr.dev}} / {{num:rlvr.heldout}} | E11.md |
| 四族样本在 manifest 里的块 | `data/manifest.json` 的 `sft`、`pref`、`rlvr` 块 | `data/manifest.json`；`scripts/build_*_data.py` |
