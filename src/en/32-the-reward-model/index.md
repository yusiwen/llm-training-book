<!--
status: draft
kind: demo
evidence: — (hand calculation)
-->

# 32 · The reward model

## The question

You have two answers to the same prompt and a human tells you which one is better. How do you
turn that one judgement into a number a training loop can climb — and where does the number come
from?

This is a hand-calculation chapter — **not run here**. TinyLLM has no reward model: there is no
module that produces a scalar score, no preference pairs in the data manifest, and the
Phase 1 → Phase 2 contract names only an SFT module. Everything numeric below is a two-pair toy
computed by hand and re-checked with `python3`; the figure below plots exact mathematics, and the two
points marked on it are the toy's own scores. No reward model was trained, and nothing here is a
measurement of agreement with humans.

## Intuition first

Picture a judge who is never asked "mark this essay out of ten". They are shown two essays and
asked one question: which is better? Ask them enough times and you can predict their answer for a
pair they have not seen. Now ask them afterwards to give a single essay a mark out of ten. There
is no right answer: their scale has no zero, and no unit. Another judge with exactly the same
taste could have a scale shifted by any constant. What both judges did deliver is comparisons, and
comparisons are all a training loop needs.

That is the difference between chapters 28–29 and this one. The SFT loss is imitation: each prompt
comes with one reference answer, the loss is $-\ln p$ of that answer's tokens, and it says "say
this". It has no place to put a second answer, so it cannot represent "both are acceptable, but
this one is better" — chapter 31 already noted that the SFT loss is blind to exactly that
question. Preference data carries the judgement directly: a prompt, two responses, and one of them
marked chosen. No reference answer is needed; both responses may be mediocre; the label is a vote,
not a transcription.

The model that learns from votes is the reward model. It starts as a copy of the language model
and gives up generating: instead of a probability for every word, it outputs one number $r(x, y)$
for a prompt $x$ and a response $y$. A linear layer on top of the model's last hidden vector is
the whole addition. Then the two scores of a pair are subtracted, and the model is trained on one
instruction: give the chosen answer a higher number than the rejected one. That is the entire
objective. It does not ask the score to mean "8 out of 10"; it only asks the ordering to be right.

The piece that reads the hidden vector is called the head, and TinyLLM's config makes the shape of
it easy to count. C-11M has `d_model` 384 and `tie_embedding: true` (`configs/c11m.yaml`), so
`Llama.forward` ends with `x = self.norm_f(x)` and then reuses the embedding matrix
(`F.linear(x, tok_emb.weight)`) instead of a separate output layer — `lm_head` is `None`. A reward
head is one fresh `nn.Linear(384, 1)` applied to that normed vector: 384 weights plus a bias, so
{{num:rm.head.params}} parameters, about {{num:rm.head.share}}% of the base model's
{{num:era_b.c11m.params}}. Chapter 30's smallest adapter was 350,208 parameters; the reward head is
far smaller than that. Which position is read is a design choice — the last token of the
prompt-plus-response sequence, or a mean over the response tokens — and the toy below does not
care.

This is the shape the literature uses. Christiano et al. (2017) fitted a reward predictor to human
comparisons of trajectory segments with this pairwise loss and then optimised a policy against the
predictor; Stiennon et al. (2020) did the same for summaries; Ouyang et al. (2022) built the
SFT → reward model → PPO pipeline at scale. In all three the reward model is fit to comparisons,
never to grades — and in all three the resulting score is a proxy the optimisation can break,
which is why chapters 33 and 37 exist.

Figure 32-1 draws the pair loss against the margin. The curve is $-\ln \sigma(\Delta)$: high when
the model ranks the pair the wrong way, falling towards zero as the margin grows, passing through
$\ln 2$ when the model is indifferent. The two toy pairs of the next section are marked on it.

<figure>
{{#include ../../../figures/32-1-bradley-terry-one-pair.en.svg}}
</figure>

Figure 32-1 · Bradley–Terry, one pair — the pair loss $-\ln\sigma(r_+ - r_-)$ against the margin,
with the hand-calculated pairs marked; **hand calculation, not a measurement**

## The formula

Bradley–Terry turns a pair into a probability. For a prompt $x$, a chosen response $y_+$ and a
rejected one $y_-$:

$$ P(y_+ \succ y_- \mid x) = \sigma\big(r_\theta(x, y_+) - r_\theta(x, y_-)\big), \qquad \sigma(z) = \frac{1}{1 + e^{-z}} $$

Here $r_\theta(x, y)$ is the scalar the model outputs (the subscript $\theta$ is its weights),
$\sigma$ is the logistic function that squashes any real number into $(0, 1)$, and $\Delta$ below
stands for the margin $r_\theta(x, y_+) - r_\theta(x, y_-)$. The assumption is the one behind
chess ratings: a comparison between two items is decided by the difference of their scores plus
noise, so the bigger the difference the more certain the preference. For a full ranking of $k$
items the same idea is written as a sequential softmax over the remaining scores (Plackett–Luce);
the pairwise form is the $k = 2$ case, and it is what preference training uses, because one
question to a person is one comparison.

The loss over one pair is the negative log probability of the choice the human actually made —
chapter 4's surprise, on a two-way outcome:

$$ L(\theta) = -\ln \sigma(\Delta) = \ln\big(1 + e^{-\Delta}\big), \qquad \Delta = r_\theta(x, y_+) - r_\theta(x, y_-) $$

That second equality is worth keeping: $-\ln \sigma(\Delta)$ and $\ln(1 + e^{-\Delta})$ are the same
number, and the second form has no division. Its derivative is short:

$$ \frac{dL}{d\Delta} = \sigma(\Delta) - 1 = -\big(1 - \sigma(\Delta)\big) $$

Because $\Delta = r_+ - r_-$, the gradient reaches each score with opposite signs:
$\partial L / \partial r_+ = \sigma(\Delta) - 1 < 0$ and $\partial L / \partial r_- = 1 - \sigma(\Delta) > 0$.
Gradient descent therefore moves the chosen score **up** and the rejected score **down** by the
same amount. The shape is chapter 9's $p - y$ again — predicted minus observed — and the size is
bounded by 1: a pair the model already ranks correctly has a margin near or above 1 and barely
pulls, while a pair it ranks wrongly has $\sigma(\Delta)$ near 0 and pulls about a full unit.

Work two pairs by hand. Nothing is measured; the scores are made up so that the arithmetic is
visible.

*Pair 1, ranked the right way.* Chosen score {{num:rm.pair1.chosen}}, rejected score
{{num:rm.pair1.rejected}}, so $\Delta = {{num:rm.pair1.margin}}$. Then
$e^{-0.80} = {{num:rm.pair1.exp}}$ and $1 + e^{-0.80} = {{num:rm.pair1.denom}}$, whose natural log
is the loss, $L = {{num:rm.pair1.loss}}$ nats. The model's own probability that the chosen response
wins is the reciprocal, $\sigma(\Delta) = {{num:rm.pair1.sigma}}$. The gradient is
$\sigma(\Delta) - 1 = {{num:rm.pair1.grad}}$, so one step moves each of the two scores by
{{num:rm.pair1.push}} in the right direction.

*Pair 2, ranked the wrong way.* Chosen score {{num:rm.pair2.chosen}}, rejected score
{{num:rm.pair2.rejected}}, so $\Delta = {{num:rm.pair2.margin}}$. Now $e^{1.20} =
{{num:rm.pair2.exp}}$, $1 + e^{1.20} = {{num:rm.pair2.denom}}$, $L = {{num:rm.pair2.loss}}$ nats,
$\sigma(\Delta) = {{num:rm.pair2.sigma}}$, and the gradient is {{num:rm.pair2.grad}} — a push of
{{num:rm.pair2.push}}. The wrong-way pair is both more expensive and pulls more than twice as hard
as the right-way pair. Averaged over the two pairs the loss is {{num:rm.mean.loss}} nats.

Three numbers on the same curve complete the picture. At $\Delta = 0$ the model is a coin flip on
the pair and the loss is exactly $\ln 2 = {{num:rm.tie.loss}}$. At margin 2.0 the loss has fallen
to {{num:rm.margin2.loss}}: comfortably right is cheap. And if you add 5 to *both* scores of pair
1 — 6.20 and 5.40 instead of 1.20 and 0.40 — the margin is still 0.80, so the loss and the
gradient are unchanged. That is the formal version of the judge with no zero: the loss constrains
differences only, so the level of $r$ is whatever the optimiser started with. Any later consumer of
the score has to normalise it (chapter 33).

## Where to look in TinyLLM

`tinyllm/model.py` already contains both halves a reward model would reuse, and neither is a
reward model. `Llama.forward` produces the normed hidden state (`x = self.norm_f(x)`) and turns it
into vocabulary logits; a scalar head would sit on the same tensor. `cross_entropy()` is the only
loss in the package, and it compares a vector of vocabulary logits at every position against token
labels — it needs something to be a *word*, so it cannot express a pair of answers. There is no
second output, no comparison, and no place in the package where a scalar reward could be returned.

The absence is easy to check and worth checking rather than assuming: a case-insensitive search
for `reward` or `preference` across `tinyllm/`, `configs/` and `tests/` finds nothing, and the
config files have no reward field. The data side has no pairs either. `data/manifest.json` divides
story *rows* for next-token windows, and `scripts/prep_corpus.py` writes `train.bin`, `val.bin` and
`test.bin`; nowhere is there a file with one prompt and two responses.

The plan is explicit about the order. `TinyLLM-plan` PLAN §6, the Phase 1 → Phase 2 contract,
lists what Phase 2 adds: `tinyllm/sft.py`, `scripts/build_sft_data.py`, `configs/sft-c11m.yaml`,
tests and reports. It keeps the per-story raw text "for deriving template instruction pairs" and
relies on `cross_entropy(..., ignore_index=-1)` to mask the prompt. A reward model appears in none
of those lines: no pair builder, no scalar head, no comparison loss. Phase 3 is the natural home
for all three, and even then the reward model is only the first of three pieces — it needs a policy
optimiser to consume the scalar (chapter 33), and a report that states its held-out pair accuracy
against human agreement (chapter 31's second ruler). An RM on its own changes no behaviour at all:
it only scores.

One more reading is worth doing, because it shows the pipeline has to be built in order. To
collect comparisons you need a model that produces answers worth comparing; before SFT there are
none. Chapter 27's pairs give the model its first answers, chapter 29's SFT run gives it a
checkpoint to copy, and only then can a pair be put in front of a person. That is why the contract
mentions an SFT module and nothing else: at the time it was written there was nothing to compare.

## The lab

The hand calculation is three lines of arithmetic on the standard library. Run this in the book
directory; there is no TinyLLM import and no model:

```
python3 -c "import math; s=lambda z:1/(1+math.exp(-z)); L=lambda m:math.log(1+math.exp(-m)); print(round(s(0.8),6), round(L(0.8),6), round(s(0.8)-1,6)); print(round(s(-1.2),6), round(L(-1.2),6), round(s(-1.2)-1,6)); print(round((L(0.8)+L(-1.2))/2,6))"
```

It prints:

```
0.689974 0.371101 -0.310026
0.231475 1.463282 -0.768525
0.917192
```

The first line is pair 1: $\sigma(\Delta)$, the loss, and the gradient $\sigma(\Delta) - 1$. The
second is pair 2: the probability has fallen to a quarter, the loss has jumped to over a nat, and
the gradient is more than twice as large. The third is the mean loss of the two pairs.

Now the exercise that turns a loss into an evaluation. A trained reward model is graded the way it
is used: for every held-out pair, predict the direction of the margin. Take
{{num:rm.holdout.pairs}} held-out pairs and suppose {{num:rm.holdout.correct}} of them have a
positive margin, $r_+ > r_-$. Held-out pair accuracy is then {{num:rm.holdout.accuracy}}. That is
the number a Phase 3 report would print beside the loss, and it is the only direct check that the
scalar means what it should; a model at a half would be a coin flip, and the loss alone cannot
distinguish "learned to rank" from "learned one pair". With only
{{num:rm.holdout.pairs}} pairs one flipped judgement moves the accuracy by a quarter, so the
number is a smell test, not a verdict. Two further checks are worth naming: the same accuracy on
pairs produced by a *different* policy (the fine-tuned one, not the one that wrote the pairs), and
agreement with a second human reader on fresh prompts — the check Ouyang et al. (2022) used when
they asked whether a reward model was a usable stand-in for labelers. Held-out pairs from the same
pool as the training pairs are the easy case; they say nothing about a policy that has moved.

A second hand check uses the same three lines. Swap the scores of pair 2 so the chosen response is
the 1.70 and the rejected is 0.50: the margin becomes +1.20 and the loss falls to the value of
pair 1's mirror — the model that gets both pairs right has mean loss of about a third of a nat,
while the model that gets one wrong pays more. And add 5 to both scores in the same call and watch
the loss not move at all. Those two checks are the whole content of the misreadings below.

## Three common misreadings

**Misreading 1 — "a reward of 0.8 means the answer is 80% good".** The score has no unit and no
zero. The loss never touches $r$ itself, only the margin, so adding a constant to every score
leaves the objective identical; even the sign is arbitrary until the training pairs pin it. Do not
quote a mean reward across runs, and do not read a single score: report the *difference* between
two responses, or the ordering. The practical consequence arrives in chapter 33, where the reward
has to be normalised before a policy climbs it, because the optimiser will otherwise discover that
a constant offset is free reward.

**Misreading 2 — "the reward model is the judge: a good held-out accuracy means the policy can
optimise against it".** The reward model is a compression of the comparisons it was given, and it
is a proxy. Optimising a policy against a fixed proxy finds the proxy's errors: the policy can
raise the score without becoming better. Amodei et al. (2016) named this reward hacking,
Stiennon et al. (2020) reported the gold reward falling once the optimiser pushed far enough, and
Ouyang et al. (2022) described the same over-optimisation for language models. So a held-out
accuracy is a statement about the pairs, not a licence: the pairs come from one generator, the
policy then moves off the distribution they came from, and the accuracy that mattered was measured
on pairs that no longer exist. The KL leash of chapter 33 and the failure catalogue of chapter 37
are both answers to this one problem.

**Misreading 3 — "comparisons are a weaker label than scores; just ask for 1–10".** Comparisons
are the label the objective can actually use, because only differences are identified — a table of
absolute marks converted to pairwise wins is the same information, at a higher price, with extra
noise from raters who calibrate their scales differently and drift between sessions. What a pair
does lose is yield: each pair answers one binary question, so a dataset needs many pairs, and the
loss averages their disagreement rather than voting on each item. And preference is not truth. The
target is the comparison distribution the labelers produce; a fluent wrong answer can win a
comparison, which is why a reward model's accuracy is agreement with its labelers and not with
correctness.

### Self-check

1. In the Bradley–Terry loss, why does a pair's cost depend only on the margin and not on the two
   scores separately? What does that imply about reporting "a reward of 0.8"?
2. Compute by hand the loss and the gradient for margins +0.80 and −1.20. Which pair pulls harder,
   and which way does each score move?
3. What does a scalar head read in C-11M, how many parameters does it add, and why is the language
   model's output layer not reused?
4. What does held-out pair accuracy of {{num:rm.holdout.accuracy}} mean — and what does it fail to
   tell you about a policy trained against this reward model?
5. Which search in TinyLLM and which line of the Phase 1 → Phase 2 contract show that no reward
   model exists, and what would a Phase 3 row have to add?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| toy pair 1 margin | {{num:rm.pair1.margin}} | this chapter's hand calculation (arbitrary units) |
| pair 1: sigma, loss, gradient | {{num:rm.pair1.sigma}} / {{num:rm.pair1.loss}} / {{num:rm.pair1.grad}} | hand calculation, `facts/handcalc.toml` |
| toy pair 2 margin | {{num:rm.pair2.margin}} | hand calculation (the reversed pair) |
| pair 2: sigma, loss, gradient | {{num:rm.pair2.sigma}} / {{num:rm.pair2.loss}} / {{num:rm.pair2.grad}} | hand calculation |
| two-pair mean loss | {{num:rm.mean.loss}} | $({{num:rm.pair1.loss}} + {{num:rm.pair2.loss}})/2$ |
| loss at a tie (margin 0) | {{num:rm.tie.loss}} | $\ln 2$ |
| loss at margin 2.0 | {{num:rm.margin2.loss}} | $\ln(1 + e^{-2})$ |
| held-out pair accuracy | {{num:rm.holdout.accuracy}} ({{num:rm.holdout.correct}} of {{num:rm.holdout.pairs}}) | toy held-out set, this chapter; not a measurement |
| scalar head on C-11M | {{num:rm.head.params}} parameters = {{num:rm.head.share}}% of the base | 384 + 1 bias; `configs/c11m.yaml`; `era_b.c11m.params` |
| C-11M parameter count | {{num:era_b.c11m.params}} | `reports/2026-04-25-c11m.md`; chapter 19 |
| reward model in TinyLLM | none — no scalar output, no pairs, no module | `tinyllm/`, `configs/`, `data/manifest.json` |
| Phase 2 contract | adds `tinyllm/sft.py`, `scripts/build_sft_data.py`, `configs/sft-c11m.yaml`; no reward model | `TinyLLM-plan` PLAN §6 |
| literature | Christiano et al. (2017); Stiennon et al. (2020); Ouyang et al. (2022); Amodei et al. (2016) | cited in the text |
