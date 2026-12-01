<!--
status: draft
kind: demo
evidence: standards/glossary.toml
-->

# Appendix A · Glossary

## The question

What does each word in this book mean — and what is the Chinese edition's word for it?

A bilingual book shares its numbers, its figures and its argument across two editions, but not
its words. `token` is 词元 in one edition and `token` in the other. If every chapter picked its
own rendering, a reader comparing a figure with the paragraph beside it would meet two names for
one object, and could not tell whether the author meant two things. Appendix A is the list that
prevents that: 59 term records in `standards/glossary.toml`, each holding the English term, the
Chinese term and the chapter that first defines it. The file is the single source. This page is
that file, rendered.

## Intuition first

Picture a workshop with one cabinet of drawers, used by two people: one keeps notes in English,
the other in Chinese. Each drawer gets one label, written in both languages, from a list kept
beside the cabinet. The list is not a dictionary of the workshop — it is the naming agreement.
When a new drawer is needed, a new line is added, with the day it was first needed. Two rules
follow at once: a drawer never has two names, and the name is fixed by the list, not by whoever
opens the drawer.

The chapter column plays the part of "the day it was first needed". `logits` has `first = "3"`
because chapter 3 is where the quantity first becomes an object the book works with; a reader who
meets 未归一化分数 in a figure and does not know the word can find it here and turn to chapter 3.
`RoPE` has `first = "17"`, and its Chinese column is 旋转位置编码 — the name of the operation, not
a transliteration of the acronym. Read the table that way and it is also a map of the book: group
it by part, sort it by chapter, and each group walks forward through the chapters it serves.

One thing about this file is unusual. It arrived with the chapter templates on 2024-06-29, in the
commit that also created `templates/chapter-en.md` and `templates/chapter-zh.md`, and it has not
been edited since. The 59 records it started with are the 59 rows below. The terms were therefore
named before the chapters that use them were written: naming here was a plan, and the chapters
then grew into the names. That is why the rows reach past the chapters that existed on the day of
the seed, down to the post-training vocabulary — `LoRA`, the reward model, the whole last group
— and why no chapter had to introduce a second name for something the seed had already named.

A row is a pointer, not a definition. It does not tell you what a logit is, how warmup is
scheduled, or how to pronounce `SwiGLU`; the chapter named in the `first` column does that, and
the row exists so you can find that chapter from whichever edition you are holding. Use it while
reading: when a Chinese sentence in a figure or a caption turns on a word you do not recognise,
look the word up in the Chinese edition's table, read the English beside it, and follow the
chapter number if you want the picture. The row is short because its job is navigation; the
argument is in the chapter it points at.

Two kinds of Chinese term sit in the column. Some are loanwords and stay as they are: softmax,
Transformer, RMSNorm, SwiGLU, AdamW, dropout, LoRA, PPO, DPO, GRPO, RLHF. Some are descriptions:
`logits` → 未归一化分数 (unnormalised scores — what the vector is, not what an English speaker calls
it), `bits per byte` → 每字节比特数, `RoPE` → 旋转位置编码, `top-p` → top-p 采样. Which kind a term gets
is one recorded decision in one column, not a style that each chapter reinvents.

The asymmetry between the editions is worth stating plainly. Both editions carry the same rows,
but the Chinese edition's prose and labels are bound by the zh column, while the English edition's
prose is free to use ordinary English around the terms. So the file is a rulebook for one edition
and a key for the other: an English reader consults it to learn what 嵌入 or 因果掩码 means in the
sentence they are reading, and a Chinese reader consults it to find out what a new word is allowed
to be called. Neither reader needs the third column, and both need the first-chapter column.

## The formula

An entry is a record with three required fields and one optional one:

```toml
[[term]]
en = "logits"
zh = "未归一化分数"
first = "3"
```

`en` is the English edition's term, `zh` is the Chinese edition's, `first` is the chapter where
the term is first defined, and `note` (unused today: the file holds 59 records and no notes) is a
one-line gloss. The appendix has one column per edition: in this edition you read the English
term and look right for the Chinese; in the Chinese edition the same row reads 术语 → English. The
row is the unit; nothing else is a name.

Three rules hold the table to the chapters:

- **One term, one spelling.** Every row has a distinct `en` and a distinct `zh`; no term appears
  twice, and no row is a synonym of another row.
- **The label check reads the same rows.** When a label table `figures/labels/*.toml` has an `en`
  slot equal to a term, gate G8 requires that slot's `zh` to be this row's `zh`. A picture cannot
  spell a term differently from the page beside it.
- **The appendix is generated, not typed.** The rows below are read out of the TOML by a script,
  so the page and the check cannot disagree. If a row is wrong, the fix is in the file.

Take one row apart. `top-p` is the English term; its `zh` is top-p 采样, which adds 采样
("sampling") — the Chinese name says it is a sampling rule, while the English name is the letter
that the rule cuts at. Its `first` is 23, so chapter 23 is where the rule is defined and where
the Chinese prose uses that name. Nothing in the row explains how the cut works: the row fixes
the spelling and points at the chapter, and the chapter does the rest. A row whose two columns
are the same word, like `softmax`, records something equally deliberate — that the loanword is
the Chinese term too, so neither edition invents a translation for it.

Order is part, then chapter, then the position of the record in the file. The first-chapter column
is the jump target. 59 rows; 24 chapters first define a term.

### Part 0–II · One guess to one number, then knobs (ch 0–11)

| Term | 中文 | First chapter |
|---|---|---|
| `token` | 词元 | 2 |
| `tokenizer` | 分词器 | 2 |
| `vocabulary` | 词表 | 2 |
| `byte` | 字节 | 2 |
| `logits` | 未归一化分数 | 3 |
| `softmax` | softmax | 3 |
| `probability` | 概率 | 3 |
| `log-likelihood` | 对数似然 | 4 |
| `cross-entropy` | 交叉熵 | 4 |
| `negative log-likelihood` | 负对数似然 | 4 |
| `perplexity` | 困惑度 | 4 |
| `loss` | 损失 | 4 |
| `bits per byte` | 每字节比特数 | 6 |
| `transformer` | Transformer | 7 |
| `embedding` | 嵌入 | 7 |
| `gradient` | 梯度 | 8 |
| `AdamW` | AdamW | 9 |
| `gradient clipping` | 梯度裁剪 | 9 |
| `batch` | 批 | 9 |
| `step` | 步 | 9 |
| `iteration` | 迭代 | 9 |
| `epoch` | 轮 | 9 |
| `learning rate` | 学习率 | 10 |
| `warmup` | 预热 | 10 |
| `cosine decay` | 余弦衰减 | 10 |
| `overfitting` | 过拟合 | 11 |
| `dropout` | dropout | 11 |

### Part III · Data is the other half (ch 12–15)

| Term | 中文 | First chapter |
|---|---|---|
| `training set` | 训练集 | 13 |
| `validation set` | 验证集 | 13 |
| `test set` | 测试集 | 13 |
| `context window` | 上下文窗口 | 14 |

### Part IV · Inside the model (ch 16–19)

| Term | 中文 | First chapter |
|---|---|---|
| `attention` | 注意力 | 16 |
| `query` | 查询 | 16 |
| `key` | 键 | 16 |
| `value` | 值 | 16 |
| `head` | 头 | 16 |
| `causal mask` | 因果掩码 | 16 |
| `RoPE` | 旋转位置编码 | 17 |
| `grouped-query attention` | 分组查询注意力 | 18 |
| `KV cache` | KV 缓存 | 18 |
| `residual stream` | 残差流 | 18 |
| `RMSNorm` | RMSNorm | 18 |
| `SwiGLU` | SwiGLU | 18 |

### Part V · Same model, different sizes and devices (ch 20–24)

| Term | 中文 | First chapter |
|---|---|---|
| `sampling` | 采样 | 23 |
| `greedy decoding` | 贪心解码 | 23 |
| `temperature` | 温度 | 23 |
| `top-p` | top-p 采样 | 23 |
| `memorisation` | 记忆化 | 24 |

### Part VI–VII · Post-training (ch 25–38)

| Term | 中文 | First chapter |
|---|---|---|
| `supervised fine-tuning` | 监督微调 | 25 |
| `chat template` | 对话模板 | 26 |
| `label mask` | 标签掩码 | 28 |
| `LoRA` | LoRA | 30 |
| `preference pair` | 偏好对 | 32 |
| `reward model` | 奖励模型 | 32 |
| `PPO` | PPO | 33 |
| `KL divergence` | KL 散度 | 33 |
| `RLHF` | RLHF | 33 |
| `DPO` | DPO | 34 |
| `GRPO` | GRPO | 35 |

## Where to look in TinyLLM

The glossary is a book file — `standards/glossary.toml` — and TinyLLM has no copy of it, on
purpose: the reference implementation is not required to use the book's names. What TinyLLM has
is the code behind each term, and each chapter's "Where to look in TinyLLM" block opens the file
that defines the thing. For a reader who wants the object rather than the word, the mapping is:

| Terms | File | What carries the meaning |
|---|---|---|
| token, vocabulary | `tinyllm/tokenizer.py` | `Tokenizer.encode`, `Tokenizer.decode`, `Tokenizer.vocab_size` |
| attention, query, key, value, head, causal mask | `tinyllm/model.py` | `CausalSelfAttention.forward` builds `q`, `k`, `v` per head and passes `is_causal` |
| RoPE | `tinyllm/model.py` | `precompute_rope`, `apply_rope` |
| residual stream, RMSNorm, SwiGLU | `tinyllm/model.py` | `Block.forward` adds `x + h` and `x + mlp(norm2(x))`; `RMSNorm`, `SwiGLU` |
| KV cache | `tinyllm/model.py` | the `past_kv` argument and the `present` pair returned |
| cross-entropy, loss | `tinyllm/model.py` | `cross_entropy` |
| label mask | `tinyllm/model.py` | `cross_entropy(ignore_index=-1)`; `Llama.forward(labels=...)` |
| AdamW, gradient clipping, step, batch | `tinyllm/train.py` | `build_optimizer`; `clip_grad_norm_` inside `train_steps` |
| learning rate, warmup, cosine decay | `tinyllm/lr.py` | `lr_at` |
| sampling, greedy decoding, temperature, top-p | `tinyllm/model.py` | `sample_token`, `Llama.generate` |
| memorisation | `tinyllm/sample.py` | `memorization_probe` |

Two rows of that mapping deserve a second look, because they are where the book's names bend to
the code. `greedy decoding` is `temperature <= 0.0` in `sample_token`, which returns `argmax`
rather than drawing a sample; `top-p` is the cumulative-probability cut applied after the
temperature division. And `KV cache` is not a class name: it is the `past_kv` tuple threaded
through `CausalSelfAttention.forward`, which is why chapter 18 calls the cache a fork between
training and inference.

The post-training group has almost no code behind it yet: supervised fine-tuning, chat template,
LoRA, preference pair, reward model, PPO, KL divergence, RLHF, DPO and GRPO name things the book
describes from the literature and the Phase 2 plan, and the repository has no trainer, config or
script that uses them. `chat template` is the same case, with one twist: the template chapter 26
renders is a book experiment (E5, `experiments/E5_template_render.py`), not a `tinyllm/` module.
The `label mask` row is the exception that proves the rule: the masking the book needs for SFT
already exists as the `ignore_index=-1` convention in `cross_entropy`. An absent row in this
mapping is a statement about the repository, not about the word: the glossary names what the book
argues about, and the code arrives when a route chapter becomes a measured one.

## The lab

Two commands, both read-only. The first prints the table, counted by chapter:

```
python3 -c "import tomllib, collections, pathlib; g = tomllib.loads(pathlib.Path('standards/glossary.toml').read_text())['term']; c = collections.Counter(t['first'] for t in g); print(len(g), 'terms'); print(' '.join(f'ch{k}={v}' for k, v in sorted(c.items(), key=lambda kv: int(kv[0]))))"
```

```
59 terms
ch2=4 ch3=3 ch4=5 ch6=1 ch7=2 ch8=1 ch9=6 ch10=3 ch11=2 ch13=3 ch14=1 ch16=6 ch17=1 ch18=5 ch23=4 ch24=1 ch25=1 ch26=1 ch28=1 ch30=1 ch32=2 ch33=3 ch34=1 ch35=1
```

Read the second line as the book's vocabulary load. Chapter 9 (one training step: AdamW,
gradient clipping, batch, step, iteration, epoch) first defines six terms; chapter 16 (attention)
six; chapter 4 (log-likelihood, cross-entropy, negative log-likelihood, perplexity, loss) five;
chapter 18 (the residual, RMSNorm, SwiGLU block) five. Those are the chapters that introduce
machinery, and machinery is what needs names. Chapter 2's four — token, tokenizer, vocabulary,
byte — are the alphabet the rest runs on. 24 chapters first define at least one term; the others
use names they inherit.

The second command is the label check G8 performs, run over every label table in the repository:

```
python3 - <<'PY'
import pathlib, tomllib
g = {t["en"].lower(): t["zh"] for t in tomllib.loads(pathlib.Path("standards/glossary.toml").read_text())["term"]}
tables = sorted(pathlib.Path("figures/labels").glob("*.toml"))
bad = [(p.name, s, v["zh"], g[v["en"].lower()]) for p in tables
       for s, v in tomllib.loads(p.read_text()).items()
       if isinstance(v, dict) and v.get("en", "").lower() in g and v.get("zh", "") != g[v["en"].lower()]]
print(len(tables), "label tables;", len(bad), "disagreements")
PY
```

```
45 label tables; 0 disagreements
```

The first command is also the cheapest maintenance check on the file. If `terms` stops matching
the number of rows in this appendix, the page was edited by hand somewhere and the generation is
broken. If a chapter's count jumps, a term was added to that chapter's row without the chapter
itself changing. And if the count of chapters falls, a row was assigned to a chapter that does
not exist. None of these needs a reading of the prose; the file either agrees with itself or it
does not.

45 tables, no label out of step with the glossary. That zero is the point of the file: a figure
may shorten its caption, but it may not rename a term. The number is also the honest measure of
the check's reach — it compares `en` to `zh` only where the English slot is a term, so the 45
tables contain labels the glossary does not govern, and those slots are free to be anything.

## Three common misreadings

**"It is a dictionary: English on the left, its translation on the right."** The left column is
the English edition's term and the right column is the Chinese edition's term; neither is a
translation of the other, because the two editions are authored separately. A row whose columns
are equal — softmax, LoRA, DPO, GRPO — records a decision to keep the loanword, not a missing
translation. A row where they differ in kind — `logits` → 未归一化分数 — records a decision to name
what the quantity is. Read the table as a naming agreement and both kinds of row are informative;
read it as a dictionary and the equal rows look like laziness.

**"A label is short, so a figure may use a shorter word."** A figure's text slots live in
`figures/labels/<NN-k-slug>.toml` with an `en` and a `zh` per slot, and G8 compares the `zh`
against this appendix whenever the `en` is a term. The slot for `step` is 步 because the row is
步; a label that wants to say "steps along the schedule" while the glossary says `step` has to
change its English word, not its Chinese one. The rule caught that exact case while the figures
were being written, and it is the reason the second lab command exists.

**"If a word is not in the table, the book is not allowed to use it."** The glossary is a floor,
not a ceiling. It names the parts that carry a measured idea; ordinary English — prefix, window,
row, seed, label — needs no row and has none. The rule is about the names a reader has to carry
between two editions and between prose and picture. A new quantity that needs a name gets a row
in the commit of the chapter that first defines it, with `first` set to that chapter, and the
appendix then grows by itself, because the page is generated.

### Self-check

1. Where does the Chinese term in a figure label come from, and which gate check compares the two?
2. What does the `first` column tell you? Give the first chapter for `top-p` and the Chinese term
   in the same row.
3. Name one row whose Chinese term is a description rather than a loanword, and say what the
   description says about the quantity.
4. How many term records does `standards/glossary.toml` hold, and how many times has the file been
   edited since its seed commit?
5. A chapter needs to name a new quantity. Which file changes, which field records the chapter, and
   which row of this table updates itself?

## Evidence used in this appendix

| Quantity | Value | Source |
|---|---|---|
| term records | 59 | `standards/glossary.toml` |
| term records at the seed commit `c59eed1` | 59 | `git show c59eed1:standards/glossary.toml` |
| chapters that first define a term | 24 | `standards/glossary.toml` (`first` column) |
| label tables / disagreements with the glossary | 45 / 0 | `figures/labels/*.toml`; the second lab command |
| edits to the glossary since `c59eed1` | 0 | `git log -- standards/glossary.toml` |
