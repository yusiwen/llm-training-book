<!--
status: draft
kind: measured
evidence: reports/2024-06-22-gate.md; reports/2024-05-25-a260k-baseline.md
-->

# 0 · What this book answers

## The question

When someone says a language model is *trained*, what is actually moving, and what is being counted?

## Intuition first

Five boxes on one page (Figure 0-1). They are not a diagram of the software; they are the five things
the software computes on every run: data turned into token pieces by a tokenizer, read by a model,
scored by a loss, and judged by a ruler that survives the tokenizer.

<figure>
{{#include ../../../figures/00-1-the-pipeline-on-one-page.en.svg}}
</figure>

Figure 0-1 · The pipeline on one page: data, tokenizer, model, loss, ruler — and the gate that re-checks every number

Each box holds a real number from this book's example project, TinyLLM, and each number lives in a
dated report. **Data**: short children's stories, split into a training set and a held-out
validation set of {{num:era_a.val.bytes}} bytes of text. **Tokenizer**: a learned 512-piece
vocabulary (`tok512`) cuts the validation text into {{num:era_a.val.tokens}} tokens — 
{{num:era_a.tok512.tokens_per_byte}} tokens per byte. **Model**: a decoder with
{{num:era_a.a260k.params}} parameters (width 64, five layers, vocabulary 512), which answers
exactly one question per position — what is likely to come next (chapter 1). **Loss**: after
{{num:era_a.a260k.iters}} iterations of 128 sequences of 512 tokens — {{num:era_a.a260k.train_tokens}}
tokens in all, two hours fifty-seven minutes on a 12 GB card — the model's average cost on text it
never trained on is {{num:era_a.a260k.val_loss}} nats per token (a perplexity of
{{num:era_a.a260k.val_ppl}}). **Ruler**: multiplied by tokens per byte and divided by $\ln 2$, the
same measurement becomes {{num:era_a.a260k.val_bpb.a2000}} bits per byte — a number you can compare
against a model with a different tokenizer (chapter 6). Run the same training on a second GPU and it
lands at {{num:era_a.a260k.val_bpb.2080ti}}; the two agree to the third decimal.

Below the boxes sits the gate. One script, `scripts/verify.sh`, runs the code style check, the test
suite and a determinism smoke — {{num:era_a.gate.tests}} tests in {{num:era_a.gate.wall_seconds}} seconds on
a CPU, with two identical little runs agreeing on a final loss of {{num:era_a.gate.smoke_loss}}. That
matters later: a number you cannot re-run is an anecdote, and this book is built so that every
number can be re-run.

What is being counted, in one sentence: the loss counts nats per token, and tokens are not a fixed
unit of text — the tokenizer decides how many of them a sentence becomes (chapter 2), which is why
the book reports the ruler as well as the loss. Two models that use different vocabularies can have
different losses on the same text and be equally good; the ruler puts them on the same scale.

The project has a target — a bits-per-byte below 0.70 on the validation split — and the 260K model
of this chapter deliberately misses it ({{num:era_a.a260k.val_bpb.a2000}} is not 0.70; beating it is
the job of the larger models later in the book). A baseline that misses the gate is still a
measurement, and it is the one everything afterwards gets compared with.

A report in this project is not prose about a run; it is the run's own receipts. Its header names the
device and dtype, the torch version, and four hashes — the config, the data manifest, the tokenizer
and the checkpoint — so a reader can tell whether two numbers came from the same machine with the
same weights and the same vocabulary. That habit costs one line per report and buys the only thing
that makes a book of numbers worth reading: when a later chapter says "the loss was lower", you can
check which weights, which data and which tokenizer were being compared.

How to read the book. Front to back is the intended route: Part 0 is this map plus two chapters of
setup (how a model guesses the next token, and how text becomes numbers); Part I is the four bricks
of the objective; Part II is the knobs; Part III is the data; Part IV is inside the model; Part V is
scale and hardware; Parts VI and VII are post-training. Two shorter routes work too. If you already
train models and want the argument, read chapters 4, 5 and 6 and then the last part — the claim of
chapter 5, that the pretraining loss contains no term for obeying, is what Parts VI and VII are
about. If you want to *see* it rather than read it, every chapter's lab is one command or one hand
calculation, and the figures can be re-drawn from the scripts. There are nine appendices: a
glossary, a formula sheet, an index of every command in the book, a provenance table for every
number, a list of common misreadings, a note on data and licence, a ledger of the chapters that
are routes rather than measurements, an index of every figure in the book, and the shape of the
training data — one real row of every pretraining and post-training shape.

Figure 0-2 is the same route drawn as a map: eight parts, the one question each answers, and a
footer for the appendices and the three kinds of chapter.

<figure>
{{#include ../../../figures/00-2-the-route-through-the-book.en.svg}}
</figure>

Figure 0-2 · The route through the book — eight parts, one question each: the map, the four bricks, the knobs, the data, inside the model, scale and devices, SFT, and preference and reinforcement learning

What you need is less than a beginner fears: a Python you can run, and the patience to do one
multiplication by hand per chapter. No calculus is assumed — a derivative appears once, in chapter 8,
and is introduced there as a slope you can measure from two points. Linear algebra shows up as rows
of numbers, not as subscripted matrices: a vocabulary is a list, a table of next-token
probabilities is a list of numbers that sum to one. You do not have to run the project's three-hour
training to follow the argument, but you should be able to run its ten-second gate, because that is
the check that the numbers quoted here are still the numbers the code produces.

So the map of the book is the map of these five boxes. Part I turns the model into a probability
table and the loss into a number you can compute by hand. Part II is about the knobs that walk the
loss down and about watching the walk. Part III is the data — where the tokens come from, how the
split is kept honest, how windows are cut. Part IV opens the model and counts its parameters. Part V
repeats one experiment on bigger models and on other graphics cards. Parts VI and VII are
post-training: what a supervised fine-tune changes about the same loss, and how preference data
turns the objective into something new. Every chapter is marked **measured** (a number from a run
here), **demo** (a command you can run now) or **route** (not run here; theory and citations with
what would have to be run to settle it).

## The formula

One formula, and the rest of the book is spent earning it:

$$ L(\theta) = -\frac{1}{N}\sum_{i=1}^{N} \ln p_\theta\left(x_i \mid x_{<i}\right) $$

In words: take each position of the training text, look up the probability the model gave to the
token that actually came next, take its natural logarithm with a minus sign, and average. $N$ is
the number of predicted positions in the batch. The model's parameters are $\theta$; everything
else the book calls a training "knob" — learning rate, batch size, schedule — is only a rule for
walking this number downhill.

Two anchors make the size of the number intuitive. A model that has learned nothing spreads its
probability almost evenly over a vocabulary of size $V$, so each token costs about $\ln V$ nats: a
big vocabulary starts with a big loss, and the first thing training does is to make a few tokens
cheap. On the run above the average came down to {{num:era_a.a260k.val_loss}} nats per token with
$V$ = {{num:era_a.tok512.vocab}}. Chapter 3 computes a small version of that table by hand,
chapter 4 says why the logarithm and the average are there, chapter 6 turns nats per token into bits
per byte, and chapter 8 takes the derivative that says which way is downhill.

## Where to look in TinyLLM

The project is small enough to read in an evening:

- `configs/a260k.yaml` — the whole model and the whole run in about two dozen lines: width 64, five
  layers, eight heads, vocabulary 512, a 512-token window, {{num:era_a.a260k.iters}} iterations,
  batch 128, learning rate 1e-3.
- `tinyllm/model.py` — the network (RMSNorm, RoPE, SwiGLU, grouped-query attention) and the loss.
- `tinyllm/train.py` — the loop: draw a batch, forward, loss, backward, clip, step, log.
- `scripts/verify.sh` — the gate in the figure's footnote: style check, tests, determinism smoke.
- `reports/` — one markdown file per run. Every number in this chapter is copied from
  `reports/2024-05-25-a260k-baseline.md` or `reports/2024-06-22-gate.md`, and each report's header
  names the device, the dtype, the torch version, and the hashes of the config, the manifest, the
  tokenizer and the checkpoint.

The heart of the smoke check is four lines long, and they are the reason later numbers can be
believed:

```python
a, b = final_loss(sys.argv[1]), final_loss(sys.argv[2])
assert math.isfinite(a) and math.isfinite(b), (a, b)
assert abs(a - b) < 1e-6, f"non-deterministic smoke: {a} vs {b}"
print(f"smoke OK: final losses {a:.6f} / {b:.6f}")
```

Two runs of the same tiny model, same seed, must agree to one part in a million. If a patch breaks
that, no other number from that day means anything, and the gate says so before anything else runs.

## The lab

From the TinyLLM checkout, the gate is one command (the report ran it on a CPU-only machine, no GPU
needed):

```
PYTHON=$HOME/tinyllm-bench/.venv230/bin/python RUFF=$HOME/tinyllm-bench/.venv230/bin/ruff \
  bash scripts/verify.sh
```

What you should see: a clean style check, `pytest` reporting `{{num:era_a.gate.tests}} passed`, two
`FINAL_LOSS` lines with {{num:era_a.gate.smoke_loss}} on each, and `VERIFY OK` — about
{{num:era_a.gate.wall_seconds}} seconds in all, as recorded in `reports/2024-06-22-gate.md`. The
full training run is one command too, recorded in the baseline report:

```
python -m tinyllm.train --config configs/a260k.yaml --out_dir runs/2024-05-25-a260k-baseline \
  --device cuda:0 --data-dir data
```

That one takes about three hours on a 12 GB card and writes a checkpoint, a log and a report. You do
not have to run it to read this book; you do have to understand what it produces, because every
number in Parts I–V came out of a run like it.

Compare what your gate prints with the numbers quoted here, line by line. If a line differs, one of
the two environments is not what its header claims, and finding out which is a cheaper lesson than
any paragraph in this book.

## Common misreadings

**Misreading 1 — "training is prompting".** Prompting steers a finished model; training moves
weights. Here the only thing moving is $\theta$, by gradient descent on the loss above, and there is
no prompt anywhere in the loop. Prompt-shaped behaviour only enters the map in Parts VI–VII, where a
model is fine-tuned on instruction data — and even there, chapter 28 shows, the loss function barely
changes.

**Misreading 2 — "a 260K model is a toy, so its numbers teach nothing".** A 260K model has the same
decisions as a big one, with numbers small enough to check by hand: the same probability table, the
same cross-entropy, the same gradient. What changes with scale is the size of the numbers and which
mistakes become expensive — a 11B-parameter model can memorise a corpus in ways a 260K model cannot,
which is what chapters 24 and 37 are about. Using a small model is a deliberate trade: you give up impressive stories
in exchange for being able to recompute every table in the book.

**Misreading 3 — "a lower loss means a better story".** Loss is an average over a fixed validation
split, under a fixed tokenizer, measured in nats per token. It compares two models that agree on
that split and that tokenizer — which is why chapter 6 converts it to bits per byte once the
tokenizers differ. And it says nothing directly about whether a paragraph is good, funny or true: a
model can lower its loss by learning the shape of the story template, which is exactly the trap
chapter 11 is about.

### Self-check

1. Which of the five boxes would change if you swapped the tokenizer, and which number on the figure
   would still be comparable?
2. The gate has a smoke test whose two runs must agree to `1e-6`. What would it mean for a later
   report if that smoke test failed on the day of the run?
3. Why is the 260K baseline measured in bits per byte as well as nats per token?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| validation bytes / tokens, tokens per byte | {{num:era_a.val.bytes}} / {{num:era_a.val.tokens}} / {{num:era_a.tok512.tokens_per_byte}} | `reports/2024-05-25-a260k-baseline.md` |
| parameters, vocabulary | {{num:era_a.a260k.params}} / {{num:era_a.tok512.vocab}} | `reports/2024-05-25-a260k-baseline.md` |
| steps, training tokens | {{num:era_a.a260k.iters}} / {{num:era_a.a260k.train_tokens}} | `reports/2024-05-25-a260k-baseline.md` |
| val loss, perplexity | {{num:era_a.a260k.val_loss}} / {{num:era_a.a260k.val_ppl}} | `reports/2024-05-25-a260k-baseline.md` |
| val bpb, A2000 and 2080 Ti | {{num:era_a.a260k.val_bpb.a2000}} / {{num:era_a.a260k.val_bpb.2080ti}} | `reports/2024-05-25-a260k-baseline.md`, `reports/2024-07-20-a260k-2080ti.md` |
| gate: tests, wall time, smoke loss | {{num:era_a.gate.tests}} / {{num:era_a.gate.wall_seconds}} s / {{num:era_a.gate.smoke_loss}} | `reports/2024-06-22-gate.md` |
