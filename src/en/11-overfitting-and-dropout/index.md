<!--
status: draft
kind: demo
evidence: facts/experiments/E4.md; tests/test_overfit.py; configs/a260k.yaml; configs/c11m.yaml
-->

# 11 · Overfitting and dropout

## The question

Training loss keeps falling. Validation loss stops falling. How do you tell learning a rule from
memorising the batch — and what is dropout supposed to do about it?

## Intuition first

Chapter 6 split the corpus so that the number you quote is always on stories the model did not
train on. This chapter is about why that split is the only thing standing between you and a very
pleasing lie. A model with enough parameters will fit whatever you show it: not "learn the
regularities of English", just "reproduce the tokens in front of it". Experiment E4 is the cheapest
honest demonstration: the T7 config ({{num:e4.params}} parameters), one fixed window of a single
story from `train.txt`, 100 optimizer steps, no data loading. Two losses are recorded — the loss on
the story it was shown, and the loss on a story from `val.txt` it never saw.

<figure>
{{#include ../../../figures/11-1-memorise-the-batch.en.svg}}
</figure>

Figure 11-1 · Memorise the batch: the loss on the one shown story falls from its starting value
{{num:e4.story.step1}} to {{num:e4.story.step100}} in {{num:e4.steps}} steps, while the loss on a
different story rises from {{num:e4.other.before}} to {{num:e4.other.after}} — above the uniform
line, ln 512 = {{num:e4.uniform_ln512}}

Read the two directions. The shown story is memorised: under a hundredth of a nat per token, far
below the T7 threshold of {{num:e4.target}} (the first ten-step checkpoint under it is step
{{num:e4.cross_step}}). The other story is not improved at all — its loss ends above
{{num:e4.uniform_ln512}}, which is what a model that guessed uniformly over the 512 pieces of the
tokenizer would score. After a hundred steps the toy is *worse than random* on text it was not
shown: it traded the general token statistics for one window. That is overfitting in its cleanest
form, and it is why every loss this book reports as a score is a validation loss.

What counts as a rule, in this book's vocabulary, is a pattern that survives on text the model
was not trained on. "Stories open with a small cast and a problem" is a rule: it lowers the loss on
the 10,000 validation stories too. "This window begins `Lily was` and the next token is `three`" is
storage: it lowers the loss on one window and raises it everywhere else. The two mechanisms use the
same weights and the same loss function — there is no switch that says "learn a rule now" — so the
only way to tell them apart is to look at a second, untouched text. That is what the split buys
and why chapter 6 spends a whole table on which stories live in which split.

With real data and a real schedule the picture is the same, spread over more steps. The two
curves — training loss published in the report's tail, validation loss at the same step — start
together and then separate: training keeps improving, validation flattens or rises. The vertical
gap is the useful quantity, not either curve. A gap near zero at the end of the run means the model
is still underfit or the data is large enough (chapter 24 measures how often each story was seen:
1.69 epochs for C-11M, 9.39 for A-260K); a mounting gap means capacity is being spent on
memorisation (chapter 24's probe measures memorisation directly).

What can you do about it? Four levers, and this repo uses all four. *More data* (the whole Era A →
Era B migration is partly this: a 2048-piece vocabulary over a cleaner corpus). *Smaller model*
(chapter 20: a 26M model given half the tokens lost to an 11M model given a billion). *Weight
decay* — a penalty on large weights, present in every config here (`weight_decay: 0.01` for
A-260K, `0.1` for C-11M — ten times stronger). *Dropout* — the one that edits the forward pass.

Dropout, in one sentence: during training, randomly zero each activation with probability $p$ and
scale the survivors by $1/(1-p)$, so a unit cannot depend on any specific partner; at evaluation
time dropout is off. In this repository it is one line in the block, and only on the attention
output: `self.dropout = nn.Dropout(cfg.dropout)` inside `CausalSelfAttention`, applied as
`self.dropout(self.wo(y))` — the MLP and the embedding have no dropout. The 2024 A-260K config used
`dropout: 0.05`; the 2026 configs — B-1M, C-11M, D-26M — set `dropout: 0.0`. That is a deliberate
trade, not an oversight: with tens of millions of tokens and one or two passes over each story,
noise in the forward pass mostly costs throughput (chapter 22), while the regularisation job has
moved to weight decay and to the data itself.

Figure 11-2 draws the two passes side by side: the training pass masks a few of the eight attention
units and scales the survivors; the evaluation pass keeps all eight.

<figure>
{{#include ../../../figures/11-2-dropout-trains-then-forgets.en.svg}}
</figure>

Figure 11-2 · Dropout during training and none at eval — a fresh random mask of attention outputs at every step (p = {{num:era_a.a260k.dropout}} here); at eval every unit is on

The one place dropout is *certainly* not used is the evaluation path. `tinyllm/evaluate.py` calls
`model.eval()` before scoring (line 62), `train.py` puts the model back into `model.train()` for
the next step (line 189). If you ever see validation numbers flicker between runs of the same
checkpoint, a missing `eval()` is the first suspect — dropout would then be on during scoring.

## The formula

Name the two losses and the gap becomes a formula. Let $D_{\text{train}}$ be the 2,712,634
training stories (chapter 6's split table) and $D_{\text{val}}$ the 10,000 validation stories. The
training loss and validation loss are the same function on different arguments:

$$ \hat{L}(\theta) = \frac{1}{N_{\text{train}}} \sum_{(x,t) \in D_{\text{train}}} -\ln p_\theta(x_t \mid x_{<t}) \qquad L_{\text{val}}(\theta) = \frac{1}{N_{\text{val}}} \sum_{(x,t) \in D_{\text{val}}} -\ln p_\theta(x_t \mid x_{<t}) $$

The quantity to watch is the gap $L_{\text{val}} - \hat{L}$. What the optimiser minimises is
$\hat{L}$; what you care about is $L_{\text{val}}$; nothing in the objective knows the difference. A
model with more capacity than the training data can constrain will lower $\hat{L}$ by storing the
data — E4's {{num:e4.params}} parameters hold a 128-token window to a loss of
{{num:e4.story.step100}} — and $L_{\text{val}}$ then rises.

Dropout's arithmetic is just as short. For a dropped activation vector $h$ and rate $p$, the
training forward pass uses

$$ \tilde{h} = \frac{m \odot h}{1 - p}, \qquad m_i \sim \text{Bernoulli}(1-p) $$

so $\mathbb{E}[\tilde{h}] = h$ and the evaluation pass (no mask, no scaling) sees the same expected
value — that is what "inverted dropout" means, and why the two passes differ only by noise, not by
scale. The effect on the loss is not a closed form; the usual reading is that each step trains a
different sub-network of the $2^n$ formed by masking units, and the shared weights end up an
average of them, which is a smoother function than any one of them. The cost is real: at $p = 0.05$
on a {{num:e4.params}}-size toy nothing is measurable, but on a real schedule 5% of one activation
stream per block is a few percent of the step time — the 2026 configs' `dropout: 0.0` is a
throughput decision as much as a modelling one.

## Where to look in TinyLLM

Four files carry this chapter. `tinyllm/model.py` has the only dropout in the project: line 72
creates `nn.Dropout(cfg.dropout)` in `CausalSelfAttention`, line 102 applies it to the attention
output; `Block.forward` adds the MLP with no dropout between. `tinyllm/config.py` defaults
`dropout: float = 0.0` — a config that omits the field gets no dropout at all.
`configs/a260k.yaml` (Era A, 2024) sets `dropout: 0.05` and `weight_decay: 0.01`;
`configs/c11m.yaml` (Era B, 2026) sets `dropout: 0.0` and `weight_decay: 0.1`.
`tests/test_overfit.py` is T7, the bug-catcher this chapter's experiment is modelled on: two fixed
random batches of 128 tokens, 100 steps, CPU, loss under {{num:e4.target}} at the end — it fails
when the model or the optimiser is broken, which is a different (and more urgent) reason for the
same test shape. `experiments/E4_single_story_overfit.py` is the book's version, with a real
story: `--trajectory` prints the loss every ten steps and produces the points of Figure 11-1.

And the split itself is in `tinyllm/data.py`: `DocumentSampler` yields windows from a split's rows
(chapter 14), `evaluate()` scores the 10,262 windows of the validation split (chapter 6). The
validation number is a different function on different bytes by construction, which is the whole
point: the moment you score on the training split you are measuring E4's falling curve and calling
it progress.

## The lab

Run the experiment yourself. It needs the TinyLLM venv and runs on CPU in a few seconds:

```
../TinyLLM/.venv/bin/python experiments/E4_single_story_overfit.py --trajectory
```

It prints the four losses of `facts/experiments/E4.md` plus the trajectory (`1: 6.2821`, `10:
4.1182`, `20: 2.4062`, …, `100: 0.0157`). Check three things by hand: at which decile the story's
loss first falls below {{num:e4.target}} (step {{num:e4.cross_step}}); what the other story's loss
did (rose to {{num:e4.other.after}}); and where that number sits relative to the uniform line
{{num:e4.uniform_ln512}} — above it. Then change one thing and watch: set `dropout` to 0.05 in the
E4 config, or raise `weight_decay` to 0.1, and rerun. On a single window neither helps the
memorisation (a 123,712-parameter model can store 128 tokens whatever the regulariser); what
regularisation does is show up on real data, as a smaller gap over ten thousand steps, not over a
hundred.

## Three common misreadings

**Misreading 1 — "the training loss is below the validation loss, so something is wrong".** This
is the normal state of a model that has learned anything, and it is not a bug; the training loss is
supposed to be the lower curve because the model has seen those tokens. The question is how wide
the gap is at the end, and whether validation is still falling. When a run's report quotes a
validation number and a final training loss two decimals apart, that small gap is the evidence that
the model is not just storing the batch.

**Misreading 2 — "dropout always helps, so a good config has it".** Dropout is a regulariser you
pay for with noise and throughput. In this repo the large-era configs are `dropout: 0.0`: with a
billion tokens and each story seen about once, the data constrains the parameters and the forward
pass has no spare noise budget. Turning dropout on "just in case" changes the training dynamics and
costs iterations; in a small-data regime (the 260K Era A run, 0.05) it earns its place, and that is
the difference between the two configs.

**Misreading 3 — "T7 failing means the model memorises too much".** T7 is a bug-catcher: it asserts
that a tiny model can drive one batch's loss to nearly zero on CPU in a hundred steps. If that
test fails the optimiser, the loss or the labels are wrong — a different diagnosis from "the model
overfits". E4 is the same shape used as a demonstration instead: its value is not the small final
loss but the *other* story's loss at the end, which says what the memorisation cost.

Good summaries of generalisation are the other chapters' evidence: chapter 24's probe measures
memorisation on the real models directly (6 of 6 eight-token prefixes reproduced by C-11M, with
the capacity arithmetic); chapter 6's split table shows how many stories live where; chapter 20's
plane shows the capacity-versus-tokens trade; chapter 6's compare report shows the gap on the real
runs (training final loss versus validation on the same tokens).

### Self-check

1. In E4, which loss falls and which rises, and in what units are they both measured? Why is the
   rising one the evidence?
2. A run's training loss at the end is 1.10 and validation loss 1.12. Is that overfitting? Where
   would you look to decide (the split table, the epochs per story, the probe), and what would each
   one tell you?
3. Write the inverted-dropout formula and say what every symbol means. Why is the evaluation pass
   left unscaled?
4. This repository applies dropout to one tensor per block, not to the MLP. Where is that in the
   code, and what would change in the model if it were removed entirely?
5. The 2026 configs turn dropout off and raise weight decay tenfold. Which lever compensates for
   which, and what would you measure to check that the swap did not hurt?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| E4: parameters, steps, threshold | {{num:e4.params}} / {{num:e4.steps}} / {{num:e4.target}} | `facts/experiments/E4.md` |
| E4: loss on the shown story | {{num:e4.story.step1}} → {{num:e4.story.step100}} | same page; Figure 11-1 |
| E4: loss on a different story | {{num:e4.other.before}} → {{num:e4.other.after}} | same page |
| E4: uniform guess over 512 pieces | ln 512 = {{num:e4.uniform_ln512}} | `facts/handcalc.toml` |
| E4: first decile below threshold | step {{num:e4.cross_step}} | `e4.traj.*` (handcalc) |
| T7 bug-catcher | two fixed batches, 100 steps, loss < 0.05, CPU | `tests/test_overfit.py` |
| A-260K regularisers | `dropout: 0.05`, `weight_decay: 0.01` | `configs/a260k.yaml` |
| C-11M regularisers | `dropout: 0.0`, `weight_decay: 0.1` | `configs/c11m.yaml` |
| dropout in the model | `nn.Dropout(cfg.dropout)` on the attention output only | `tinyllm/model.py` lines 72, 102 |
| eval mode | `model.eval()` before scoring | `tinyllm/evaluate.py` line 62 |
