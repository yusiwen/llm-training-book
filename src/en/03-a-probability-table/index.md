<!--
status: draft
kind: measured
evidence: — (hand calculation); facts/handcalc.toml
-->

# 3 · A probability table

## The question

A model says the next token is probably `upon`. Probably *how* — and what can you do with that
number once you have it?

## Intuition first

Take a vocabulary small enough to hold in your head: four words, `once`, `upon`, `a`, `time`. The
model has just read the prefix `once upon`. What it produces is not a word, and not a judgement: it
is a row of four probabilities, one per word, adding up to one (Figure 3-1).

<figure>
{{#include ../../../figures/03-1-a-probability-table.en.svg}}
</figure>

Figure 3-1 · The four-word table after the prefix `once upon`, and what two of its entries multiply to

Read the row as numbers first. `upon` gets {{num:toy4.p_upon}}, `a` gets {{num:toy4.p_true}},
`time` {{num:toy4.p_time}}, `once` {{num:toy4.p_once}}; the four add to {{num:toy4.row_sum}}.
Nothing in the model says "upon"; the table is a complete statement of what it thinks could come
next, including the words it thinks are unlikely. In this toy the true next token is `a`, at
{{num:toy4.p_true}}. That is the number the chapter is about.

Where the entries come from is worth a sentence here, because chapter 7 does it by hand. The model's
last operation is a linear map from its hidden vector to one score per vocabulary entry: with a
hidden width of 64 and a vocabulary of {{num:era_a.tok512.vocab}}, the matrix that produces the row
holds $64 \times {{num:era_a.tok512.vocab}}$ numbers, and each entry of the row is a dot product.
The toy table of this chapter is a hand-drawn instance of such a matrix; the real table is the same
object with {{num:era_a.tok512.vocab}} columns.

This toy is deliberately stupid in one way: it gives the same four numbers after *any* prefix. A
real model's row depends on the prefix it just read — the real thing here has a vocabulary of
{{num:era_a.tok512.vocab}} words, so its row has {{num:era_a.tok512.vocab}} entries, recomputed at
every position (chapter 1). Making the toy prefix-blind is what lets the arithmetic be done by hand;
it also lets us check every claim later with two multiplications.

What does it mean, operationally, to say `upon` has probability {{num:toy4.p_upon}}? It means the
row can be read as a ruler from zero to one cut into four pieces — one piece
{{num:toy4.p_once}} long for `once`, one {{num:toy4.p_upon}} long for `upon`, one {{num:toy4.p_true}}
long for `a`, one {{num:toy4.p_time}} long for `time` — and that drawing a uniformly random point on
that ruler and reading off the piece it lands in is a legal way to pick a token. That procedure is
what sampling means (chapter 23); here it is only a reminder that a probability is a length, and
that the lengths of a row are a single object that has to be read together.

The first thing the row can do is multiply. The probability of a string is the product of the
entries it picked, one per token, because each token was scored given everything before it: `upon a`
weighs {{num:toy4.p_upon}} $\times$ {{num:toy4.p_true}} = {{num:toy4.chain.upon_a}}, and `a time`
weighs {{num:toy4.p_true}} $\times$ {{num:toy4.p_time}} = {{num:toy4.chain.a_time}}. One row does
not score one word; it scores a whole tree of continuations, and a string is one path through it.

The second thing the row can do is report the cost of one position. The model put {{num:toy4.p_true}} on the token
that actually came next, and the cost of that position is the negative logarithm of that number,
{{num:toy4.loss_before}} nats. To see whether that is good, compare with a flat table that gives
every word a quarter: it would charge $\ln 4$ = {{num:toy4.uniform_baseline}} nats, whatever came
next. So on this one position the table is already ahead — it charged {{num:toy4.loss_before}}
instead of {{num:toy4.uniform_baseline}}. Chapter 4 says why the cost takes the negative logarithm of
a probability; here it is enough to notice that the cost of a row is computed entry by entry, not
from an opinion about the whole row.

A row also has a cost of its own, before any token happens. Weight each entry's cost by that
entry's probability and add: the row of Figure 3-1 charges, on average, {{num:toy4.entropy}} nats
per token — between the {{num:toy4.loss_before}} the true token happened to cost and the
{{num:toy4.uniform_baseline}} of a flat table. That average is the entropy of the row; it is the
number a trained language model drives down over a corpus, and it will sit behind chapter 4.

The third thing the row can do is choose. Take the largest entry and you are reading greedily (in
this table, `upon`); draw in proportion to the entries and you are sampling (chapter 23 takes the
decoders apart). Both act on the same row; neither is in it. And the row can be sharpened or
flattened before either choice: divide every logit by a temperature $T$ before the softmax; below
one the gaps widen and the largest entry takes almost everything, above one the row flattens toward
the uniform table that charges {{num:toy4.uniform_baseline}} nats. The row is the model's statement;
the temperature is a knob on how much of that statement the decoder is willing to see.

## The formula

Where a row of probabilities comes from: the model's last layer produces one raw score $z_i$ per
vocabulary entry — a logit — and a softmax turns scores into a distribution,

$$ p_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}} $$

which is positive for every entry and sums to one by construction. The softmax does not create
information: shift every logit by the same constant and the distribution is unchanged, so what
matters is only the differences between scores. Four scores can be written exactly with logarithms — zero on the first, then $\ln 10$, $\ln 6$, $\ln 3$ —

$$ z = (0,\\ \ln 10,\\ \ln 6,\\ \ln 3) $$

produce the row of Figure 3-1 once normalised: exponentiating gives exactly 1, 10, 6 and 3,
their sum is 20, and dividing gives {{num:toy4.p_once}}, {{num:toy4.p_upon}},
{{num:toy4.p_true}}, {{num:toy4.p_time}} in the order `once`, `upon`, `a`, `time`. The lab runs
exactly that computation.

Three properties of the softmax are worth saying out loud, because every later chapter uses them.
First, the exponential makes every entry positive and the division makes the row sum to one, so a
row is always a legal distribution whatever the logs scores were — the scores themselves can be any
real numbers. Second, only differences between logits matter: adding the same constant to all of
them multiplies numerator and denominator by the same factor, so an implementation that subtracts
the largest logit before exponentiating computes the same row with fewer digits to lose (the code
in `model.py` relies on `F.cross_entropy` doing exactly that). Third, the softmax is monotone: the
ranking of the entries is the ranking of the logits, so when a chapter says "the top token" it means
the largest logit, and when it says "the true token's probability" it means the softmax entry of the label.

Chained to it, the product rule of the previous section,

$$ p(w_1 w_2 \mid \text{prefix}) = p(w_1 \mid \text{prefix}) \cdot p(w_2 \mid \text{prefix}\\ w_1) $$

is the whole reason one row per position is enough to score an entire story: score a text by
multiplying its entries, log it to turn products into sums, average it over positions, and you have
the training loss of chapter 4. A model is a machine that produces such rows; a table row is the
model, and everything else the book does is arithmetic on rows.

## Where to look in TinyLLM

In `tinyllm/model.py`, `cross_entropy` is where the row meets the true token:

```python
def cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -1
) -> torch.Tensor:
    """Mean cross-entropy in fp32 over positions where labels != ignore_index."""
    vocab = logits.shape[-1]
    loss = F.cross_entropy(
        logits.reshape(-1, vocab).float(),
        labels.reshape(-1).long(),
        ignore_index=ignore_index,
    )
    return loss
```

Read it with Figure 3-1 in mind. `logits` has one row per position and `vocab` columns — the
{{num:era_a.tok512.vocab}} entries of the row; `labels` holds the true token at each position;
`F.cross_entropy` applies the softmax, picks the entry the label points at, takes the negative log
and averages over positions. Two details are worth noticing because they come back later: the
computation is done in fp32 even when the model runs in bf16 (a sum of gradients needs the extra
digits), and `ignore_index` lets positions be left out of the average — the hook that chapter 28
will use to mask prompt tokens in a fine-tune.

The forward pass itself returns `(logits, loss, present)`: the rows, the loss computed from those
rows and the labels, and the per-layer cache used at generation time. In `tinyllm/train.py` the
training step calls exactly this — a forward pass on a batch of token windows, the loss returned
beside the logits, then `backward()` and an optimiser step. In `tinyllm/sample.py` the same forward
pass runs one token at a time and only the last row is kept: the table of chapter 1. And in
`tinyllm/data.py` the labels are not typed in: they are the same token stream shifted by one, so the
row at position $t$ is scored against the token at $t+1$. That single shift is why the whole book
can say "one token at a time" while training on every position at once. When `labels` is the input
shifted by one token (`logits[:, :-1]` against `labels[:, 1:]`), every position predicts the next
one, exactly as the toy table does.

## The lab

Let this table on paper and check it with four lines of Python:

```python
import math
logits = [0.0, 2.3026, 1.7918, 1.0986]
exps = [math.exp(x) for x in logits]
s = sum(exps)
probs = [round(e / s, 2) for e in exps]
print(probs)
print(-math.log(0.30))
```

It prints `[0.05, 0.5, 0.3, 0.15]` and `1.2039728043259361`: the four entries of the row, and the
price of the true token in nats. Add the four entries: the sum is {{num:toy4.row_sum}} to rounding.
Now do the same with a pencil: $-\ln(0.30)$ is the number of nats the model paid at that position,
and $\ln 4$ = {{num:toy4.uniform_baseline}} is what a flat table would have paid. The difference,
{{num:toy4.uniform_baseline}} minus {{num:toy4.loss_before}}, is how much the model has learned
about that one position. Then change one logit by hand and watch the row move: raise the third score
by one and the true entry climbs while the others shrink, yet the four still add to one. That is the
invariant to check whenever a table looks wrong — a row that does not sum to one is a bug, not a
model. In chapter 8 the same table takes a step: change one logit by the gradient
and the true entry moves from {{num:toy4.p_true}} to {{num:toy4.p_true_after}}, its price from
{{num:toy4.loss_before}} to {{num:toy4.loss_after}}.

## Common misreadings

**Misreading 1 — "the probability is the model's confidence that it is right".** The row is a
distribution over the vocabulary, not a confidence statement. A table can put {{num:toy4.p_true}} on
the true token and still be right about the ranking; it can put {{num:toy4.p_upon}} on `upon` and be
wrong about the token; and it must sum to one whatever happens. Confidence, in this book, is never a
property of the table — it is a property of a decoder's choice, and chapter 1 already separated the
two.

**Misreading 2 — "the number that matters is the probability of the top token".** The whole row
matters. The loss needs the entry of the token that actually occurred, which may be far from the
top: in the toy row the true token is the second entry, and the model is charged
{{num:toy4.loss_before}} where the top entry would have been cheaper. Sampling needs every entry;
the product rule multiplies across positions; the row's entropy — its average cost,
{{num:toy4.entropy}} here — is what training moves. Reading one number off a row — the maximum — throws
away the information the rest of the chapter is about.

**Misreading 3 — "the softmax is the model's opinion; the logits are the math".** The softmax is a
fixed formula applied to whatever the weights produced; it adds no knowledge, and it is invariant to
shifting all logits by a constant (which is why numerically stable implementations subtract the
largest logit before exponentiating, and why chapter 4 can add or subtract a constant from the loss
without changing which model is better). The knowledge is in the weights; the row is how it shows up.

### Self-check

1. Add the row of Figure 3-1: does it come to {{num:toy4.row_sum}}?
2. What did the toy table charge for the true token, and what would a flat four-word table charge?
3. Using the product rule, what is the probability of the string `a time` under this table?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| p(`upon`), p(`a`, true), p(`time`), p(`once`) | {{num:toy4.p_upon}} / {{num:toy4.p_true}} / {{num:toy4.p_time}} / {{num:toy4.p_once}} | `facts/handcalc.toml` |
| row sum | {{num:toy4.row_sum}} | `facts/handcalc.toml` |
| cost of the true token, flat baseline | {{num:toy4.loss_before}} / {{num:toy4.uniform_baseline}} | `facts/handcalc.toml` |
| chain products: `upon a`, `a time` | {{num:toy4.chain.upon_a}} / {{num:toy4.chain.a_time}} | `facts/handcalc.toml` |
| entropy of the toy row | {{num:toy4.entropy}} | `facts/handcalc.toml` |
| vocabulary of the real model | {{num:era_a.tok512.vocab}} | `reports/2024-05-25-a260k-baseline.md` |
