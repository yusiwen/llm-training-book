<!--
status: draft
kind: demo
evidence: facts/experiments/E6.md; tinyllm/model.py; tests/test_model.py
-->

# 28 · SFT objective: same loss, other window

## The question

Supervised fine-tuning is supposed to change what the model does. If it changes nothing in the
loss, what exactly changes — and what does the mask do to the arithmetic?

## Intuition first

The SFT objective is the pretraining loss with two changes: the data is instruction-response pairs
and the prompt positions are masked out. No new term appears. The mask is the `ignore_index` of
the cross-entropy: a position labelled -1 contributes nothing to the sum *and* nothing to the
count. Experiment E6 does that arithmetic on a five-target toy where the probabilities are powers
of two, so both means come out exact.

<figure>
{{#include ../../../figures/28-1-same-loss-other-window.en.svg}}
</figure>

Figure 28-1 · Same loss, other window: E6's five targets — two prompt targets labelled -1
({{num:e6.neglog.1}} nats each), three response targets scored ({{num:e6.neglog.3}},
{{num:e6.neglog.4}}, {{num:e6.neglog.5}}) — and the two means: all tokens
{{num:e6.all.nats}} nats over {{num:e6.targets.all}} targets (ppl {{num:e6.all.ppl}}), response only
{{num:e6.resp.nats}} nats over {{num:e6.targets.resp}} targets (ppl {{num:e6.resp.ppl}}); ratio
{{num:e6.ratio}}

Read the direction of the change, because it is the point: the response-only loss is **larger**
than the all-tokens loss on this toy. That is not a bug and not a sign of a worse model — the
prompt's two targets happened to be the easy ones (p = 1/2 each, so {{num:e6.neglog.1}} nats),
while the response's three are the unlikely ones. Masking removed the easy targets from the mean,
so the mean went up. A reader who expected the mask to "drop the prompt's cost from the sum and
leave the average alone" would predict the wrong direction; dropping from the sum *and* from the
count is what makes the denominator change from five to three.

That is the whole chapter's argument, and it is worth stating plainly in the vocabulary of chapter 5. The
loss function is unchanged: still $-\ln p$ of the token that actually came next, still averaged
over the scored positions. What changed is **which positions are scored** — the window moved from
"all the text" to "the part where the assistant speaks". Every consequence of SFT that a later
chapter studies (learning a format, forgetting the base distribution, an SFT loss that looks
alarmingly good) follows from that one change plus the data it is applied to. Chapters 29 and 30
take the run; this chapter only makes sure the arithmetic of the change is exact.

The "window" in the title is chapter 5's window seen from the other side: the model that reaches
SFT has already learned the distribution of stories, and the fine-tune does not throw that away —
it re-aims the same network at a different subset of the text. What it learns in the response
positions is the reply's shape: which token starts an answer, how a sentence ends at the end of a
turn, how the role markers bracket it (chapter 26). What it keeps is the language underneath. That
is why a fine-tuned 11M model can still write a story at all, and why "does it still speak
English?" is a question with an empirical answer rather than a foregone conclusion (it is the
forgetting question of chapter 29).

Contrast this with preference learning (chapters 32–35), which is the first objective in this
book that adds a genuine term: a reward model's score and a KL penalty. SFT does not need one,
because its job is imitation on data that already carries the desired behaviour; a pair's response
is the answer, and the loss already knows how to imitate text. What SFT cannot do is tell a *good*
answer from a *bad* one when both are in the data — that is preference learning's job, and it is
why the two stages are stacked rather than merged.

## The formula

Write the mask as an indicator and both objectives share one expression:

$$ \mathcal{L}\_{\text{SFT}}(\theta) = \frac{\sum\_{(x,t) \in D\_{\text{SFT}}} m\_t \left(-\ln p\_\theta(x\_t \mid x\_{<t})\right)}{\sum\_{(x,t) \in D\_{\text{SFT}}} m\_t}, \qquad m\_t = 1 \text{ if } t \in \text{response, else } 0 $$

The denominator is the count of scored targets, not the count of all positions — that is the
difference from chapter 4's formula. On E6's toy the all-tokens objective has
{{num:e6.targets.all}} targets and a mean of {{num:e6.all.nats}} nats; the response-only objective
has {{num:e6.targets.resp}} targets (the {{num:e6.targets.prompt}} prompt targets get $m_t = 0$) and a
mean of {{num:e6.resp.nats}} nats. In exact terms with $\ln 2 = {{num:metrics.ln2}}$: the all-tokens
mean is $11\ln 2 / 5$ and the response-only mean is $3\ln 2$; their ratio is
{{num:e6.ratio}}.

Two properties of this formula matter downstream. First, the loss value is **not comparable**
across stages: a pretraining loss is an average over every token, an SFT loss over response tokens
only, and the two datasets differ too (chapter 29 says this again when it prints both). A report
has to say which objective produced a number; if it does not, the number is unusable. Second,
because the prompt contributes no gradient through the loss, gradient flows only from the response
positions — the model is trained to predict the answer given the prompt, not to predict the prompt.

The same mask in code is one argument. `tinyllm/model.py`'s `cross_entropy` takes
`ignore_index: int = -1` and calls `F.cross_entropy(..., ignore_index=ignore_index)` after casting
to fp32; a position whose label is -1 is skipped in both numerator and denominator, exactly as the
formula says. `Llama.forward` shifts the labels: logits at position $t$ are scored against label
$t+1$, "so a position labeled -1 is masked (prompt / padding)" (the forward's own docstring).
`tests/test_model.py::test_masked_labels_ignore_index` pins it: with the first four labels set to
-1, the model's loss equals cross-entropy computed by hand only on the unmasked targets.

The mask is per position, so it generalises without changing anything: a multi-turn dialogue masks
every user turn and scores every assistant turn (chapter 26's format repeated), and a padded
batch masks the padding with the same -1. Two consequences make a loader less trivial than it
looks. A window can end in the middle of a prompt, in which case there are no scanned targets in
that window and the loss is undefined — the loader must skip such a window rather than feed it.
And the shift means the first scored position is the response's first token, whose logits come from
the *last prompt token*; the label for the last prompt position must therefore be -1 too. The
toy of E6 avoids both traps by construction; a real loader is where they appear, and a unit test
per trap is cheaper than a debugging session.

## Where to look in TinyLLM

The masked loss the objective needs is `cross_entropy(..., ignore_index=-1)` in
`tinyllm/model.py`, pinned by `test_masked_labels_ignore_index`; the loader that turns a pair into
this loss is `tinyllm/sft.py`: `turn_ids` splits the rendered turn after the `Assistant:` role
pieces — the prompt side — and `make_example` fills a 512-slot `(x, labels)` with `-1` on every
prompt position (including the last prompt position, whose shifted target is a prompt token),
EOS on the response end, and `-1` on the padding. On the chapter-26 dialogue the split is
{{num:sft.mask.prompt}} prompt ids, {{num:sft.mask.response}} response ids, {{num:sft.mask.total}}
in all (E7); `tests/test_sft_data.py` and `tests/test_sft_mask.py` pin the boundary and the loss
against a hand-masked cross-entropy. The init entry is `--init-from` /
`init_from_checkpoint()` (chapter 27), and the fine-tunes that produced numbers with this loader
are chapter 29's runs.

Two details in the existing code are worth knowing before writing that loader. The shift means
the *first* scored target is the first response token predicted from the last prompt token: if
the prompt ends at index $k$, the response begins at $k+1$, and the label for the prediction at
$k$ is the prompt's end token — which the mask must also set to -1 (otherwise one prompt token is
scored). And padding uses the same -1 convention: batch padding and prompt masking are the same
mechanism in this loss, which is convenient and also a trap — a row that is entirely -1 would give
zero targets, and `F.cross_entropy` with no valid target is NaN. E6's five-target toy has both
classes present, which is why it can be checked by hand.

The test deserves a word because it is the pattern the whole book uses for a masked loss. It
builds a tiny config, sets a slice of labels to -1, runs one forward and recomputes the expected
number by hand with a mask — not as a second model call but as a direct cross-entropy over the
unmasked targets. If the implementation ever counted masked positions in the denominator, the two
numbers would differ and the test would fail. That is a cheap, exact check of a convention that is
otherwise easy to get subtly wrong, and it is why the convention is written down here as a formula
rather than left to the reader to infer from the code.

Appendix I, §4 shows this mask on a real pair: where the −1s end, which position carries the first
scored label, and which token closes the turn.

## The lab

Run the toy — standard library, no model, no GPU:

```
python3 experiments/E6_mask_loss.py
```

It prints five per-target values ({{num:e6.neglog.1}}, {{num:e6.neglog.1}}, {{num:e6.neglog.3}},
{{num:e6.neglog.4}}, {{num:e6.neglog.5}}), the two means, both perplexities and the ratio; the
script also checks itself against the exact expressions $11\ln 2 / 5$ and $3\ln 2$. Do the
arithmetic once by hand: the sum of the first five values is $11\ln 2 \approx$ {{num:e6.all.nats}}
times five, and the sum of the last three is $9\ln 2$; divide by the counts and the numbers in
Figure 28-1 fall out. Then write the SFT formula with $m_t$ and say what the two sums are in E6's
terms: numerator = sum over the three scored targets, denominator = {{num:e6.targets.resp}}.

A second, slightly harder exercise: apply the same arithmetic to one sentence from a real
dialogue. Take the E5 render of chapter 26 (`<s> User: Hi! </s> <s> Assistant: Hello! </s>`):
which positions are scored under the mask? Everything after the Assistant marker up to the
end-of-turn token, and nothing before it — including the second BOS and the role pieces. Counting
them on the figure is the loader's job in miniature: {{num:chat.turn2.tokens}} non-boundary pieces
minus the {{num:chat.role.pieces}} role pieces leaves the response; the boundaries and the role
markers are prompt, so they are masked. That count is what the "epochs" arithmetic of chapter 27
divides by.

## Common misreadings

**Misreading 1 — "masking the prompt lowers the loss".** On E6 it raised the mean, because the
masked targets were the easy ones. Which direction the mean moves depends on which tokens were
masked; what is certain is that the *number* changed by more than the removed terms, because the
denominator changed too. That is why an SFT loss and a pretraining loss on the same data cannot be
compared. Read the direction with both terms in view: the removed targets were the easy ones at
{{num:e6.neglog.1}} nats each, and the denominator went from {{num:e6.targets.all}} to
{{num:e6.targets.resp}}, which is how the mean moves from {{num:e6.all.nats}} to
{{num:e6.resp.nats}}; watching only the numerator gets the sign backwards.

**Misreading 2 — "SFT is a different loss function".** It is the same $-\ln p$; what differs is
the data (pairs instead of stories) and the mask (which positions count). If you change only the
loss, you get preference learning or nothing; the imitation is in the data. The mask is not a new formula either: it is `cross_entropy`'s `ignore_index`, pinned by
`test_masked_labels_ignore_index` — with the first four labels set to -1, the model's loss equals the
cross-entropy hand-computed on the unmasked targets alone. A window that ends inside the prompt has
no scored target at all, and the loader must skip it rather than feed it in: `F.cross_entropy` with
no valid target returns NaN, a property of the loss and not of the mask.

### Self-check

1. Write the SFT loss with the indicator $m_t$ and say what the two sums count.
2. In E6, why is the response-only mean ({{num:e6.resp.nats}}) larger than the all-tokens mean
   ({{num:e6.all.nats}})? Which two targets left the mean?
3. What is the ratio of the two means ({{num:e6.ratio}}) in exact form, and what does it depend on?
4. Which line in `tinyllm/model.py` implements `ignore_index`, and which test pins it?
5. Your report prints "loss 1.1" at the end of SFT and "loss 1.57" at the end of pretraining on
   the same model. What is wrong with comparing them, and what must the report have printed
   instead?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| E6: scored targets (all / response / prompt masked) | {{num:e6.targets.all}} / {{num:e6.targets.resp}} / {{num:e6.targets.prompt}} | `facts/handcalc.toml` `e6.targets.*` |
| E6: all-tokens loss and ppl | {{num:e6.all.nats}} / {{num:e6.all.ppl}} | `e6.all.*` |
| E6: response-only loss and ppl | {{num:e6.resp.nats}} / {{num:e6.resp.ppl}} | `e6.resp.*` |
| E6: ratio | {{num:e6.ratio}} | `e6.ratio` |
| E6 per-target $-\\log p$ | {{num:e6.neglog.1}}, {{num:e6.neglog.3}}, {{num:e6.neglog.4}}, {{num:e6.neglog.5}} | `e6.neglog.*`; `facts/experiments/E6.md` |
| ln 2 | {{num:metrics.ln2}} | `facts/handcalc.toml` |
| the mask in code | `cross_entropy(..., ignore_index=-1)` | `tinyllm/model.py` |
| the mask pinned | `test_masked_labels_ignore_index` | `tests/test_model.py` |
| the Phase 2 entry | `--init-from`, `init_from_checkpoint()` | `tinyllm/train.py` |
| the SFT loader | `turn_ids`, `make_example`, `SFTDataset` | `tinyllm/sft.py`; `tests/test_sft_data.py`; `tests/test_sft_mask.py` |
| mask boundary on a pair (prompt / response / total ids) | {{num:sft.mask.prompt}} / {{num:sft.mask.response}} / {{num:sft.mask.total}} | `experiments/E7_sft_contract.py` |
