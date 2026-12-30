<!--
status: draft
kind: demo
evidence: data/processed/val.jsonl; data/processed/sft_train_100k.jsonl; data/processed/pref_train_50k.jsonl; data/processed/rlvr_train.jsonl; data/tokenized/tok2048/val.bin; data/manifest.json; tinyllm/sft.py; tinyllm/verify.py; scripts/build_sft_data.py; scripts/build_pref_data.py; scripts/build_pref_data_v2.py; scripts/build_rl_data.py
-->

# Appendix I · The shape of the training data

## The question

What does one training example actually look like — for pretraining, and for every stage after it?
Which fields does a row carry, who builds it, what does the model see, and which positions are scored?

This appendix is a specimen sheet, not a new measurement. Every listing is copied from the files a
fresh TinyLLM build produces at seed 1234: row numbers, family names and token counts are the files'
own fields, and long strings are cut with `…`. The files and their licences are Appendix F; how they
are built is Chapter 27 and Chapter 39; how they are consumed is Chapters 9, 28 and 35.

## Intuition first

There are two families of shapes, and the difference between them is most of what post-training is.
**Pretraining data is raw text**: one story per row, no question field, no template, no mask, every
token a target. **Post-training data is structured rows**: fields that carry an instruction and its
answer (SFT), two candidate answers to one question (preference pairs), or a prompt plus a program
that judges the answer (RLVR). The table lists the six shapes; each one is shown below.

| shape | one row lives here (fields, builder) | model sees / what is scored | read in |
|---|---|---|---|
| pretraining text | `val.jsonl` — `text` (`prep_corpus.py`) | the raw story, no template; every token scored | ch 12, 13 |
| pretraining window | `tok2048/val.bin` — uint16 ids, no fields (`prep_corpus.py tokenize`) | 512 ids; `labels` the same ids, padding −1; the shift is inside the model | ch 14 |
| SFT pair | `sft_train_100k.jsonl` — `row`, `question`, `story` (`build_sft_data.py`) | template v1 rendered; prompt masked, answer scored | ch 26, 27, 28 |
| preference pair | `pref_train_50k.jsonl` — `row`, `question`, `chosen`, `rejected`, `family`, `chosen_tokens`, `rejected_tokens` (`build_pref_data_v2.py`) | the two responses under one question; RM and DPO render their own turn | ch 32, 34 |
| verifiable prompt | `rlvr_train.jsonl` — `id`, `split`, `row`, `family`, `subject`, `prompt`, `checks` (`build_rl_data.py`) | prompt rendered; reward 1 only if every check passes | ch 35 |
| GRPO group | nowhere — one prompt × $G$ completions assembled per step (`tinyllm/grpo.py`) | rewards turned into within-group advantages | ch 35 |

### 1. Pretraining: a row is raw text

A listing from the first line of `val.jsonl` (the `text` value cut after a sentence):

```json
{"text": "Once upon a time, there was a big, white fence. Anna was a little girl who loved to play games. She liked to see how fast she could run around the fence. One day, when she was running around the fence, she felt dizzy! …"}
```

One field, one story. `val.jsonl` holds ten thousand such rows, one per line; `val.txt` holds the
same stories as plain text, one story per line, and the parquet the corpus came from has the single
column `text`. The line number is the row number: test is 0–4,999, rows 5,000–9,999 are reserved and
never written to any file, validation is 10,000–19,999, and training starts at 20,000 (Chapter 13).
Nothing in the row says "question" or "answer": pretraining applies the same next-token loss at
every token (Chapter 5).

### 2. Pretraining: the model sees ids, not text

Before training, the story is tokenized into a stream of uint16 ids, each story bracketed by `BOS`
and `EOS`, with an offset array that records where every story begins. The first sixteen ids of the
Era B validation stream:

```
ids     [1, 432, 440, 261, 403, 1997, 406, 286, 261, 350, 1997, 1580, 1967, 1989, 770, 286]
pieces  <s> ▁Once ▁upon ▁a ▁time , ▁there ▁was ▁a ▁big , ▁white ▁fence . ▁Anna ▁was
first offsets: [0, 219, 375]
```

Id 1 is `<s>`, and the first story occupies `ids[0:219]`. The sampler draws documents, not lines,
and crops a window of 512 tokens inside one document (a short story is padded, never stitched to the
next one). What comes back for one window:

```
x       1   432  440  261  403  1997  ...  0    0    0    0
labels  1   432  440  261  403  1997  ...  -1   -1   -1   -1
```

`labels` is a copy of `x` with padding set to −1; nothing is masked for being "prompt", because
there is no prompt. The one-position shift happens inside the model, which compares `logits[:, :-1]`
against `labels[:, 1:]` (Chapters 9 and 14). Every real token is a target.

### 3. SFT: a row is a question and its story

First line of `sft_train_100k.jsonl` (the `story` cut after a sentence):

```json
{"row": 1868566, "question": "Tell a short story that begins with \"One day, a little girl named Lily felt uncomfortable\"", "story": "One day, a little girl named Lily felt uncomfortable. Her throat hurt and she felt hot. …"}
```

Three fields, and no token counts — tokens are recomputed when the file is loaded. `row` is the
source corpus row (always 20,000 or higher); `question` is derived from the story's first sentence by
one of four fixed question frames; `story` is the story itself. One row is one turn. The 100k build
holds {{num:sft.data.pairs100k}} training pairs and {{num:sft.data.heldout_pairs}} held-out pairs
drawn from the reserved rows.

### 4. SFT: the model sees a rendered turn, and only the answer is scored

That row is rendered through template v{{num:sft.template.version}} (`tinyllm/sft.py`):

```
<s> User: Tell a short story that begins with "One day, a little girl named Lily felt uncomfortable" </s> <s> Assistant: One day, a little girl named Lily felt uncomfortable. Her throat hurt and she felt hot. … </s>
```

`make_example()` turns the turn into two 512-slot arrays. Every token up through the `Assistant:`
role pieces is prompt and carries −1 — including the `</s>` that closes the user turn, the second
`<s>`, and the role word itself; the first scored position is the first story token, and the closing
`</s>` is scored too. At the boundary of this real pair:

| position | … | 38 | 39 | 40 | 41 | 42 | 43 | 44 | … | 197 | 198–511 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `x` | … | `ss` | `ist` | `ant` | `:` | `▁One` | `▁day` | `,` | … | `</s>` | `0` (pad) |
| `labels` | … | −1 | −1 | −1 | −1 | `▁One` | `▁day` | `,` | … | `</s>` | −1 |

The last prompt position is the colon of `Assistant:`; its label −1 is what stops the model from
being scored on the prompt, so the first scored label is the answer's first token, predicted from
that colon. The pair is 198 tokens long and the remaining slots are padding (`x = 0`, `labels = −1`).
A pair that does not fit 512 tokens is dropped when the file is built, not truncated at training
time.

### 5. Preference: a row is two answers to one question

First line of `pref_train_50k.jsonl`, pretty-printed with strings cut:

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

`chosen` is the original story; `rejected` is that same story corrupted — never another model's
answer and never a human label. Four families, each with the length control it promises:

| `family` | how `rejected` is made | real row | `chosen_tokens` / `rejected_tokens` |
|---|---|---|---|
| `shuffle_sentences` | the sentences are shuffled and never left in order | 1092434 | 165 / 165 |
| `swap_last_two` | the last two sentences are swapped | 1003477 | 86 / 86 |
| `wrong_story` | a different story within ±5% of the token length | 1665338 | 79 / 79 |
| `truncated` | the story is cut at a sentence boundary | 53596 | 96 / 48 |

Row 1003477 (`swap_last_two`) ends `… It was yummy! He thought it was the best treat ever! The
ostrich ate it all and was happy.` while its chosen story ends `… It was yummy! The ostrich ate it
all and was happy! He thought it was the best treat ever!` — the same two sentences in the other
order. The
two token fields are response lengths under the template, excluding the question; the first two
families hold them exactly equal, `wrong_story` within five percent, and `truncated` is shorter by
construction. `family` is the slice the reward-model reports cut accuracy by; the pair file stores
no rendered prompt, because RM and DPO build their own turn. The 50k build holds
{{num:p3.data.train}} training pairs.

### 6. RLVR: a row is a prompt plus the checks that judge it

The first training row of each of the four families in `rlvr_train.jsonl`:

```json
{"id": "train-subject-0000", "split": "train", "row": 1379462, "family": "subject", "subject": "a proud chair", "prompt": "Tell me a story about a proud chair.", "checks": {"subject": "a proud chair"}}
{"id": "train-two_subjects-0000", "split": "train", "row": 1972133, "family": "two_subjects", "subject": "a cheerful cat named Tom", "prompt": "Tell me a story about a cheerful cat named Tom and a big sandbox in the park.", "checks": {"subject": "a cheerful cat named Tom", "subject2": "a big sandbox in the park"}}
{"id": "train-target_word-0000", "split": "train", "row": 216288, "family": "target_word", "subject": "a girl", "prompt": "Tell me a story about a girl that uses the word \"where\".", "checks": {"subject": "a girl", "word": "where"}}
{"id": "train-three_sentences-0000", "split": "train", "row": 363134, "family": "three_sentences", "subject": "a big fish", "prompt": "Tell me a story about a big fish in exactly three sentences.", "checks": {"subject": "a big fish", "sentences": 3}}
```

`prompt` is rendered through the same template v{{num:sft.template.version}}; `checks` is passed
verbatim to `verify()` in `tinyllm/verify.py`; the reward is binary — every check passes gives 1, any
failure gives 0. `row` points back to the SFT row the prompt was derived from, so the three splits
inherit the same row island: training prompts come from training rows, and the held-out file comes
from the held-out pairs, which come from the reserved rows. Each family contributes
{{num:rlvr.per.train}} training prompts, {{num:rlvr.per.dev}} dev and {{num:rlvr.per.heldout}}
held-out; the totals are {{num:rlvr.train}} / {{num:rlvr.dev}} / {{num:rlvr.heldout}}.

### 7. GRPO: a group is assembled, never stored

No file holds GRPO examples. At every step the trainer takes one prompt row, samples $G$
completions from the current policy, verifies each with the row's `checks`, and turns the pass bits
into within-group advantages (Chapter 35). For a prompt whose four completions pass like
`(1, 1, 0, 0)`:

| completion | `checks` | reward | advantage |
|---|---|---|---|
| 1 | all pass | 1 | +1 |
| 2 | all pass | 1 | +1 |
| 3 | one fails | 0 | −1 |
| 4 | one fails | 0 | −1 |

The advantages have zero mean and the sign pattern above under the population standard deviation the
code uses; Chapter 35 works the arithmetic out by hand, including the flat group that gets zero
advantages.

## The formula

The shapes differ in where the loss is applied, and that is one line each. Pretraining sums over
every real token:

$$ L_{\text{pre}}(\theta) = -\frac{1}{T}\sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t}) $$

SFT sums only over scored positions, the ones whose `labels` entry is not −1:

$$ L_{\text{SFT}}(\theta) = -\frac{1}{|S|}\sum_{j \in S} \log p_\theta(x_j \mid x_{<j}), \quad S = \text{the scored positions} $$

RLVR replaces the target with a program verdict, and the preference arms turn the two responses into
one scalar (Chapters 32 and 34):

$$ r = \mathbf{1}[\text{all checks pass}] $$

$$ \hat{A}_i = \frac{r_i - \bar{r}}{\sigma_r} $$

The last line is the GRPO group: the same prompt, $G$ completions, one reward each, folded into one
advantage each.

## Where to look in TinyLLM

The rows live under `data/processed/` and the streams under `data/tokenized/tok2048/`; none of the
`.jsonl` or `.bin` files is tracked in git, and `data/manifest.json` is the only data file in the
repository besides the two tokenizer models. The rows are rebuilt, deterministically, from the raw
parquet: `scripts/prep_corpus.py` splits and tokenizes the corpus, then `scripts/build_sft_data.py
build --tag 100k`, `scripts/build_pref_data.py build`, `scripts/build_pref_data_v2.py build` and
`scripts/build_rl_data.py build` write the four families of files. Each builder also has a `check`
subcommand that re-hashes its files and re-reads every row number, and the manifest records the
template string and sha256, the builder sha256, the verifier sha256 for the prompt rows, and per-file
row ranges and counts (`manifest["sft"]`, `["pref"]`, `["pref_50k"]`, `["rlvr"]`).

On the reading side: `tinyllm/data.py` holds `DocumentSampler` (the 512-token window, padding, and
`labels` masking); `tinyllm/sft.py` holds `TEMPLATE`, `prompt_ids()`, `turn_ids()` and
`make_example()`; `tinyllm/verify.py` holds `verify()`, the function that consumes `checks`;
`tinyllm/reward.py` and `tinyllm/dpo.py` render their own preference turns from the pair rows. Every
row in this appendix comes from the same seed-1234 build those builders produce, so the row numbers
can be matched against `data/manifest.json` instead of being taken on trust.

## The lab

From a TinyLLM checkout with the data built, print the first row of each shape — no GPU, no
training:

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

It prints:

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

The second check reads the first sixteen ids of the stream with the standard library only (uint16,
two bytes per token, little-endian):

```
python3 - <<'PY'
from array import array
ids = array("H")
with open("data/tokenized/tok2048/val.bin", "rb") as f:
    ids.frombytes(f.read(32))
print(list(ids))
PY
```

It prints:

```
[1, 432, 440, 261, 403, 1997, 406, 286, 261, 350, 1997, 1580, 1967, 1989, 770, 286]
```

Change one `"checks"` value in a copy of one RLVR row — say `"subject": "a proud cat"` — and the
prompt no longer matches its own check; that is the shape of the only thing RLVR can measure
(Chapter 35). Change a story in an SFT row and `scripts/build_sft_data.py check` stops being green,
because the row's `row` field no longer points at the story it was built from.

## Common misreadings

**"Pretraining rows have question and answer fields; the model just ignores them."** No: a
pretraining row has one `text` field. There is no question to mask and no template to render;
pretraining applies the same next-token loss at every token. The question/answer split appears only
when the SFT builder derives a pair from a story.

**"`rejected` is a worse answer written by another model, or by a person."** No: `rejected` is a
corruption of the chosen story itself — sentences shuffled, the last two swapped, replaced by a
near-equal-length story, or cut short. There is no teacher model and no human preference label in
the file; `family` names the corruption, and the token fields record the length control.

**"Post-training rows are new text the model has never seen."** No: SFT, preference and RLVR rows are
all derived from the same corpus rows (training rows 20,000 and up), and the model read those stories
in pretraining. Only dev and held-out pairs come from the reserved block 5,000–9,999, and that is
why every arm keeps a retention ruler (Chapter 36).

### Self-check

1. Which shape has a `question` field, and which one stores only `text`? Where does each field come
   from?
2. In a pretraining window, which `labels` entries are masked, and where does the one-position shift
   happen?
3. In the rendered SFT turn, at which position does scoring start, and is the closing `</s>` scored?
4. Name the four preference families and the length control each one uses. What do `chosen_tokens`
   and `rejected_tokens` count?
5. What exactly does `checks` hold for `two_subjects`, `target_word` and `three_sentences`, and what
   is the reward when one check fails?

## Evidence used in this appendix

| quantity | value | source |
|---|---|---|
| SFT template version | v{{num:sft.template.version}} | `data/manifest.json`; E7.md |
| SFT training pairs (100k build) | {{num:sft.data.pairs100k}} | E7.md |
| SFT held-out pairs | {{num:sft.data.heldout_pairs}} | E7.md |
| preference pairs (50k build) | {{num:p3.data.train}} | E11.md |
| RLVR per family (train / dev / held-out) | {{num:rlvr.per.train}} / {{num:rlvr.per.dev}} / {{num:rlvr.per.heldout}} | E11.md |
| RLVR totals (train / dev / held-out) | {{num:rlvr.train}} / {{num:rlvr.dev}} / {{num:rlvr.heldout}} | E11.md |
| the four shape families | `sft`, `pref`, `rlvr` blocks of `data/manifest.json` | `data/manifest.json`; `scripts/build_*_data.py` |
