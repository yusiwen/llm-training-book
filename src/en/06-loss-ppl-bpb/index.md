<!--
status: draft
kind: measured
evidence: reports/2026-05-06-compare.md; reports/2026-04-25-c11m.md; reports/2026-04-18-a260k-gpt4clean.md
-->

# 6 · Loss, ppl, bpb

## The question

A training log prints three numbers for the same model — `loss`, `ppl` and `bpb`. When two
runs used different tokenizers, which of the three can you still compare?

## Intuition first

They are three rulers for the same length. The loss is the direct measurement, in the unit the
training loop happens to work in: nats per token. The perplexity is that same number pushed
through an exponential — $e^{\text{loss}}$ — so it is no longer linear in surprise; a ruler with
its markings squared. And bits per byte is the one that changes units twice: from nats to bits
(dividing by $\ln 2$) and from per token to per byte of raw text (multiplying by tokens per
byte). That last ruler is the only one that survives a change of tokenizer, because bytes are a
property of the text and tokens are a property of the tokenizer.

Figure 6-1 makes the case with the book's two models on one validation split. A-260K answered
with `tok512` reaches {{num:era_b.a260k_clean.val_bpb}} bpb; C-11M answered with `tok2048`
reaches {{num:era_b.c11m.val_bpb}} bpb. Both were scored on the same {{num:splits.val.bytes}}
bytes, so the bars can be read against each other; the 0.70 line the project set as its gate
sits between them, and only the second model clears it. Under each bar the figure prints the
tokens per byte ({{num:splits.val.tpb}} against {{num:era_b.c11m.tokens_per_byte}}) and the raw
per-token loss ({{num:cmp.a260k.val_loss}} against {{num:era_b.c11m.val_loss}} nats/token) with
the label "not comparable" — because those two numbers are measured with different rulers.

<figure>
{{#include ../../../figures/06-1-three-rulers-two-tokenizers.en.svg}}
</figure>

Figure 6-1 · one val split, two tokenizers, one comparable number: val bpb bars for A-260K and
C-11M on the same val bytes, with the gate line between them

A three-token toy makes the second ruler concrete. Suppose the model gave the three true
tokens the probabilities 1/2, 1/4 and 1/8. The surprises in nats are $\ln 2$, $\ln 4$ and
$\ln 8$; the mean loss is $\tfrac{1}{3}(\ln 2 + \ln 4 + \ln 8) = \ln 4$, about
{{num:ppl_toy.loss_nats}} nats per token. Perplexity is $e^{\ln 4}$ = {{num:ppl_toy.ppl}} —
exactly the geometric mean of the three inverse probabilities, $(2 \cdot 4 \cdot 8)^{1/3} =
{{num:ppl_toy.geomean}}$. That is what an exponential of an average of logs does: it turns
"average surprise in nats" into "the equally-likely branching factor with the same surprise".
If one of the three tokens had probability 99/100 instead, the arithmetic mean of the inverse
probabilities would be dragged around by the small number, but the geometric mean — and so the
perplexity — would barely move. A geometric mean is the right average for a product of
probabilities, and a sequence's probability *is* a product.

Why would anyone print all three? Because they answer different readers' questions. The loss is
the training signal itself — the quantity the optimiser differentiates, the number that has to
go down. Perplexity is the historical headline, the number papers report and readers compare
against "a 5-gram model", and it is a monotone function of the loss so it carries no extra
information — it just reads differently. Bits per byte is the accounting number: it lets a
language model sit in a table next to a compressor like `gzip` or `PAQ`, in units those fields
share. A reader who knows which of the three is a re-expression of which cannot be fooled by
the comparison that fails.

## The formula

For a validation split with $T$ tokens and $B$ bytes of raw text, and the mean cross-entropy
over scored positions $\mathcal{L}$ (chapter 4's loss, in nats per token):

$$ \text{ppl} = e^{\mathcal{L}}, \qquad \text{bpb} = \frac{\mathcal{L}}{\ln 2} \cdot \frac{T}{B} $$

The first thing to notice is that the middle expression is not a new measurement at all: it
is the loss wearing a different unit. The only number the model's evaluation actually
computes is $\mathcal{L}$; `ppl` is a function of it and `bpb` is a function of it and of two
integers from the manifest. bpb also has natural ends: zero would be a model that knows
every byte before it sees it, and 8.0 is what a uniform guess over 256 byte values would
cost, so a bpb of 0.80 says the model is about six times better than knowing nothing — a
sentence that means something only because the unit is bytes. That has a practical consequence. If a report quotes ppl without a
loss you cannot check the arithmetic, and if a report quotes a loss without saying on which
$T$ and $B$ it was converted you cannot reproduce its bpb — which is why the reporting
checklist in `standards/metrics.md` asks for the loss, the ppl, the bpb, `tokens_in_val`,
`bytes_in_val`, `tokens_per_byte`, the scored-target count and the window count together.

Every symbol there is a choice the protocol has to state. $T$ and $B$ come from the frozen
manifest: for the gpt4-clean validation split, $T = {{num:splits.val.tokens}}$ tokens and
$B = {{num:splits.val.bytes}}$ bytes, so $T/B = {{num:splits.val.tpb}}$. $\mathcal{L}$ is the
mean over *scored positions* — every real token after the first, padding masked out — not over
every entry of the tensor; the reports print that count too ({{num:cmp.a260k.targets}} for the
A-260K pass, {{num:cmp.c11m.targets}} for the C-11M pass), which is why the two windows counts
({{num:cmp.a260k.windows}} against {{num:cmp.c11m.windows}}) differ: different tokenizers cut
the same stories into different numbers of windows.

Three worked numbers, one per ruler, from the same two reports. The A-260K pass on gpt4-clean:
loss {{num:cmp.a260k.val_loss}} → exponentiated, $e^{\mathcal{L}}$ = {{num:cmp.a260k.val_ppl}}
ppl, and the same loss over $\ln 2$ times {{num:splits.val.tpb}} = {{num:era_b.a260k_clean.val_bpb}}
bpb. The C-11M pass: {{num:era_b.c11m.val_loss}} → {{num:era_b.c11m.val_ppl}} ppl and
{{num:era_b.c11m.val_bpb}} bpb. And chapter 0's Era A baseline, for scale: {{num:era_a.a260k.val_loss}}
→ {{num:era_a.a260k.val_ppl}} → {{num:era_a.a260k.val_bpb.a2000}} bpb at {{num:era_a.tok512.tokens_per_byte}}
tokens per byte. One arithmetic note that looks like a bug and is not: recomputing the
A-260K bpb from the rounded loss printed in the table gives {{num:metrics.a260k.bpb_recomputed}}
(and for C-11M {{num:metrics.c11m.bpb_recomputed}}), one unit in the last place away from the
report's figure; the report computes bpb from the unrounded mean loss, and the intermediate
value it printed was rounded for display only. The shortcut form of the same formula makes the
reason plain: $\mathcal{L} \cdot T/B$ is nats per byte ({{num:metrics.a260k.nats_per_byte}} for
A-260K, {{num:metrics.c11m.nats_per_byte}} for C-11M), and dividing that by $\ln 2$ is the bpb.
Since {{num:era_a.tok512.tokens_per_byte}} / $\ln 2$ = {{num:metrics.a260k.per_nat}}, any per-token loss on
`tok512` can be turned into bpb by one multiplication.

The figure draws that same pass as a triangle: the one measured number on the left, the two
derived rulers on the right, and each arrow labelled with the arithmetic that turns one into the
other.

<figure>
{{#include ../../../figures/06-2-loss-to-ppl-to-bpb.en.svg}}
</figure>

Figure 6-2 · loss → perplexity → bits per byte — one model, three rulers:
{{num:cmp.a260k.val_loss}} nats per token, {{num:cmp.a260k.val_ppl}} perplexity,
{{num:era_b.a260k_clean.val_bpb}} bits per byte, with the tokenizer factor {{num:splits.val.tpb}}
tokens per byte on the arrow

## Where to look in TinyLLM

`tinyllm/evaluate.py` is where the three numbers are produced, and its module docstring states
the protocol in one paragraph: "Loss is the mean CE over all non-pad target positions (BOS/EOS
counted). `tokens_in_val` and `bytes_in_val` come from the manifest; bpb = loss/ln2 *
tokens/bytes." The arithmetic is one function:

```python
def add_bpb(metrics: dict, tokens_in_val: int, bytes_in_val: int) -> dict:
    metrics = dict(metrics)
    metrics["tokens_in_val"] = tokens_in_val
    metrics["bytes_in_val"] = bytes_in_val
    metrics["tokens_per_byte"] = tokens_in_val / bytes_in_val
    metrics["ppl"] = math.exp(min(metrics["loss"], 50.0))
    metrics["bpb"] = metrics["loss"] / math.log(2) * tokens_in_val / bytes_in_val
    return metrics
```

Read the two guards in there. `math.exp(min(loss, 50.0))` clamps the exponent so an
overflowed loss prints a huge perplexity instead of `inf`; and the inputs are the manifest's
`tokens` and `bytes` entries (`split_meta_from_manifest`), never numbers re-typed in a report.
`evaluate_tokens` returns the mean and the position bins, which the reports print as three rows
(positions 1–64, 65–256 and 257–512 inside each window). For the A-260K pass on gpt4-clean the
three rows read {{num:cmp.a260k.bin1}}, {{num:cmp.a260k.bin2}} and {{num:cmp.a260k.bin3}} — the
loss rises with position, and the single average {{num:era_a.a260k.val_loss}} of the baseline
hides that the first sixty-four slots are the easy ones. That table is the evidence chapters 16
and 17 draw on when they argue the model is using its context. `iter_doc_windows` is the fixed
window protocol of chapter 14; `write_report_md` prints the table you have been reading —
`val loss (nats/token)`, `val ppl`, `val bpb`, `tokens / bytes` and the scored-target count.
The book's own pinned definition is `standards/metrics.md`, written so that a chapter and a
report cannot disagree about what `bpb` means.

The same dictionary travels into the run's own record: inside the training loop a validation
evaluation fills `row["val_loss"]` and, when the evaluation returned a bpb, `row["val_bpb"]`;
and `train.py` ends a run by printing `VAL ` followed by the JSON of the last evaluation's
metrics. That is why a `runs/` directory can answer "what was the bpb at step 18,000" without
re-running anything — the number was computed once by `add_bpb` and then only copied.

## The lab

Recompute the comparison's bpb from the report's own numbers, and check what the shortcut
gives:

```
python -c "import math; L=1.574107; t=0.356228; print(f'ppl {math.exp(L):.6f} bpb {L/math.log(2)*t:.6f}'); print(f'nats/byte {L*t:.6f}')"
```

It prints `ppl 4.826430 bpb 0.808978` and `nats/byte 0.560741` — the same three numbers as the
formula section, {{num:cmp.a260k.val_ppl}}, {{num:era_b.a260k_clean.val_bpb}} and
{{num:metrics.a260k.nats_per_byte}} within the last printed digit. Then read the report's own
row, which is where the published figures live:

```
grep -n "A-260K\|C-11M" reports/2026-05-06-compare.md
```

The two lines it prints carry the table above — same losses, same tokens per byte, same bpb.
A second check is to turn the published bpb back into a per-token loss: divide by
{{num:metrics.a260k.per_nat}} for `tok512` or by {{num:metrics.c11m.per_nat}} for `tok2048`,
and you should land on the reported loss. That is the same arithmetic read in reverse; a
reader who can do it in both directions will never quote a bpb from one tokenizer next to a
loss from another. If your recomputation and the report disagree by more than a last digit, one of the two inputs
is not what you think it is: check that the loss you used is the mean over scored targets and
that `tokens/byte` came from the manifest, not from counting characters.

## Three common misreadings

**Misreading 1 — "lower loss means the better model, whoever's log it is".** Loss is nats per
token, and a tokenizer decides what a token is. `tok2048` covers {{num:era_b.c11m.tokens_per_byte}}
of a byte per token where `tok512` covers {{num:splits.val.tpb}}, so on the same text `tok2048`
presents fewer, longer predictions and a *higher* per-token loss for the same quality — the
opposite direction of what the naive reading expects. The comparison across tokenizers has to
be in bits per byte, on the same raw bytes; that is the whole reason bpb exists. Even within one tokenizer a bpb belongs to a pair of things — the model and the byte set: chapter 12
saw the same shapes score {{num:era_a.a260k.val_bpb.a2000}} on the older corpus and
{{num:era_b.a260k_clean.val_bpb}} on gpt4-clean.

**Misreading 2 — "ppl is a count of answers the model was choosing between".** `ppl` is
$e^{\mathcal{L}}$, a geometric mean of inverse probabilities, not a branching factor. A
uniform model over a vocabulary of $V$ has ppl exactly $V$ — so a 512-vocabulary model cannot
have ppl above 512, and a perplexity of {{num:era_a.a260k.val_ppl}} on a 512-token vocab means
the model's average surprise is about 5.38 "equally likely" tokens' worth of nats. It says
nothing about how many continuations are grammatical; it is a summary of the loss and nothing
else. (And it is monotone in the loss, so quoting both is a courtesy, not information.)

**Misreading 3 — "bpb is a universal score you can compare with anything".** bpb is only
comparable when the *bytes* are the same: the same `val.txt`, the same split boundaries, the
same protocol for padding and BOS/EOS targets. Change any of those and the denominator or the
numerator moves — chapter 12 showed one such change (gpt4-clean vs the older corpus) that moved
a single model's bpb more than a change of model did. bpb also says nothing about speed,
memory or honesty beyond its split; a model can win on one val split and lose on the test
split, which is why chapter 13 keeps the test split behind a one-shot door.

### Self-check

1. A run reports loss {{num:era_b.c11m.val_loss}} and tokens per byte {{num:era_b.c11m.tokens_per_byte}}.
   Compute ppl and bpb without looking at the report's table.
2. The same text is scored by a tokenizer with 0.25 tokens per byte instead of {{num:splits.val.tpb}}. Would
   you expect its per-token loss to be higher or lower, and by roughly what factor for the same
   bpb?
3. Why is ppl printed as a six-decimal number when $e^{\mathcal{L}}$ is irrational for any
   (irrational) loss? What is the sensible number of digits to quote?
4. Two runs on the same val split differ in bpb by {{num:cmp.delta_bpb}}; express that as a
   factor ({{num:cmp.factor}}×) and as a percentage.
5. Which of the three numbers would you put in a table next to a compressor's bits-per-byte
   figure, and why is it not the other two?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| A-260K on gpt4-clean: loss, ppl, bpb | {{num:cmp.a260k.val_loss}} / {{num:cmp.a260k.val_ppl}} / {{num:era_b.a260k_clean.val_bpb}} | `reports/2026-05-06-compare.md`; `reports/2026-04-18-a260k-gpt4clean.md` |
| C-11M on gpt4-clean: loss, ppl, bpb | {{num:era_b.c11m.val_loss}} / {{num:era_b.c11m.val_ppl}} / {{num:era_b.c11m.val_bpb}} | `reports/2026-05-06-compare.md`; `reports/2026-04-25-c11m.md` |
| tokens/byte, two tokenizers | {{num:splits.val.tpb}} / {{num:era_b.c11m.tokens_per_byte}} | `facts/numbers.toml` (manifest; compare report) |
| val bytes, val tokens (tok512) | {{num:splits.val.bytes}} / {{num:splits.val.tokens}} | `data/manifest.json` |
| windows and scored targets | {{num:cmp.a260k.windows}} / {{num:cmp.a260k.targets}}; {{num:cmp.c11m.windows}} / {{num:cmp.c11m.targets}} | `reports/2026-05-06-compare.md` |
| bpb delta and factor | {{num:cmp.delta_bpb}} / {{num:cmp.factor}}× | same report |
| Era A baseline: loss, ppl, bpb | {{num:era_a.a260k.val_loss}} / {{num:era_a.a260k.val_ppl}} / {{num:era_a.a260k.val_bpb.a2000}} | `reports/2024-05-25-a260k-baseline.md` |
| gate bpb | {{num:era_a.gate.bpb_target}} | `reports/2026-04-25-c11m.md` |
| the conversion itself | `add_bpb` | `tinyllm/evaluate.py`; `standards/metrics.md` |
