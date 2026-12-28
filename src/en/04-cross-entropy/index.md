<!--
status: draft
kind: measured
evidence: facts/experiments/E1.md; reports/2026-05-06-compare.md; tinyllm/evaluate.py
-->

# 4 · Cross-entropy

## The question

A text of a thousand tokens records one cost at every predicted position. How do those costs add
up into the one number a training log calls `loss` — and what does that number promise?

> **Cost**: the model gives probability $p$ to the token that actually came next, and that
> position is charged $-\ln p$ nats. The less probability it gives, the more it is charged:
> {{num:ce.neglog.p05}} nats at $p=0.5$, {{num:ce.neglog.p001}} nats at $p=0.01$, and a table that
> knows nothing over 512 words is charged {{num:ce.ln512}} nats at every position. This book calls
> the number a position's **cost**; this chapter averages a thousand of them into one.

## Intuition first

Chapter 3 priced a single position: if the model put $p$ on the token that came next, that
position cost $-\ln p$ nats. Figure 4-1 is that cost as a curve. Read three points off it: a
probability of 0.5 costs {{num:ce.neglog.p05}} nats, 0.1 costs {{num:ce.neglog.p01}}, 0.01
costs {{num:ce.neglog.p001}}. The curve falls fast and then flattens: the difference between
being sure and being quite sure is worth a fraction of a nat, while the difference between
doubt and confidence is worth two.

<figure>
{{#include ../../../figures/04-1-minus-log-p-is-the-surprise.en.svg}}
</figure>

Figure 4-1 · the cost of a probability: −ln p (nats) against p, with three points marked and
the knows-nothing line at ln 512

The dashed line is the reference every chapter since uses. A model that knows nothing spreads its
probability evenly across the vocabulary — {{num:era_a.tok512.vocab}} entries for `tok512` — and
pays $\ln {{num:era_a.tok512.vocab}}$ = {{num:ce.ln512}} nats at every position, whatever
happens. Nothing a model ever measures is better than a number you could have written down
before seeing the data; that line is what "the model learned something" is measured against.

Why the logarithm, and not some other cost? Three reasons, each checkable. First, additivity:
the cost of two independent predictions should be the sum of their costs, and a product of
probabilities is the only natural combination of the two rows of chapter 3 — the logarithm is
the function that turns the product into a sum, exactly, with no approximation. Second, the
shape of the curve in Figure 4-1 is what a learning signal needs: a probability near zero has
an enormous cost that grows without bound, and a probability near one costs almost nothing,
so a model is pushed hard away from sure mistakes and left alone when it is right. Third, units:
$-\ln p$ is measured in nats when the logarithm is natural, in bits when it is base two, and the
conversion is a factor of $\ln 2$ — which is where bits per byte in chapter 6 comes from.

Now a whole text. The chain rule of chapter 3 says the probability of a sequence is the product
of its tokens' probabilities, $p(w_1) p(w_2 \mid w_1) \cdots p(w_T \mid w_{<T})$. A product over
a thousand terms that each shrink toward zero is numerically useless — after two hundred tokens
the product underflows to nothing — and worse, it says nothing per token, so two texts of
different lengths cannot be compared. The logarithm turns the product into a sum: the total
cost of the text is $\sum_t -\ln p(w_t \mid w_{<t})$ nats. Figure 4-2 draws the exponential
direction: perplexity is the same number exponentiated, so the loss axis becomes a
"how many equally likely choices" axis.

<figure>
{{#include ../../../figures/04-2-loss-and-perplexity-one-number-twice.en.svg}}
</figure>

Figure 4-2 · one number twice: perplexity is $e^{\text{loss}}$; the chapter 3 toy, the A-260K
gpt4-clean pass, the Era A baseline and the uniform-512 model are marked

Take the A-260K pass on gpt4-clean and the Era A baseline, both marked in the figure. A loss of
{{num:cmp.a260k.val_loss}} nats per token is a perplexity of {{num:cmp.a260k.val_ppl}}; Era A's
{{num:era_a.a260k.val_loss}} is {{num:era_a.a260k.val_ppl}}. Chapter 3's four-word toy, sitting at
{{num:toy4.loss_before}} nats before its one step, is {{num:ce.ppl.toy4_before}}; after the step it
is {{num:ce.ppl.toy4_after}}. The perplexity axis is just a change of coordinates — one number
twice — and chasing it to the right: the knows-nothing model at {{num:ce.ln512}} nats has
perplexity {{num:ce.ppl.uniform512}}.

So the whole chapter is one sentence: **the loss of a text is the mean, over positions, of the
negative log probability the model gave the token that actually came next.** Everything else is
a consequence: the product becomes a sum, the sum becomes a mean, the mean is the number the
training loop differentiates, and its exponential is what older papers call perplexity.

A last word on the curve before the formula. Its steepness is asymmetric on purpose: doubling
an already-high probability (from 0.25 to 0.5) saves exactly ln 2 of a nat, doubling a tiny one
(from 1/1000 to 1/500) saves the same ln 2 — but the tiny probability is still four nats dearer
than the half. The loss therefore never stops complaining about a token the model thinks is
almost impossible, and it never pays much more than ln 2 for a token the model is close to
50/50 on. That is exactly the gradient behaviour chapter 8 will compute: a prediction that is
badly wrong gets a gradient proportional to its error, a near-certain correct prediction gets
almost none.

## The formula

With $\mathcal{L}$ the mean over the scored positions of a text:

$$ \mathcal{L} = \frac{1}{N} \sum_{t=1}^{N} -\ln p(w_t \mid w_{<t}) , \qquad \text{ppl} = e^{\mathcal{L}} $$

Every symbol is defined in chapter 6's protocol page (`standards/metrics.md`): $N$ counts scored
targets — every real token after the first, padding excluded, BOS and EOS included — and
$w_t$ ranges over them. The name "cross-entropy" comes from a more general object: if the true
distribution over the next token were $q$ and the model's was $p$, the expected cost under $q$
would be $-\sum_v q(v) \ln p(v)$; when $q$ is a single correct answer — a distribution that puts
all its mass on the token that really came next — that sum collapses to the $-\ln p$ of that
token. Language modelling has a one-hot true distribution at every position, which is why its
cross-entropy has no sum over the vocabulary in it.

Chapter 3's toy evaluates the formula once: $-\ln(0.30)$ = {{num:toy4.loss_before}} nats at the
position where the model had put {{num:toy4.p_true}} on the true token, against
{{num:toy4.uniform_baseline}} for a uniform table over four words. At real size the same
arithmetic is done 2,851,445 times on one validation pass: the A-260K model's total of
{{num:e1.a260k.total_nll}} nats over {{num:cmp.a260k.targets}} scored targets is the mean
{{num:cmp.a260k.val_loss}} — experiment E1 recomputes exactly that from the report's
per-position bins, and its recombination lands within rounding of the printed loss. The
per-position bins also show the average is not a summary of identical positions: the first
sixty-four slots carry a loss of {{num:cmp.a260k.bin1}} while the last bin carries
{{num:cmp.a260k.bin3}}.

The formula is also where the two halves of the book meet: the loss is computed from the
model's *logits*, never from its softmax row. `F.cross_entropy` takes scores and does the
log-softmax inside, in a form that never exponentiates a large negative number — a page of
arithmetic you would not want to write out by hand on the underflow-prone form $-\ln(\text{softmax}(z)_y)$:
the two are equal as real numbers, and only the fused form survives float32 across a vocabulary
of {{num:era_a.tok512.vocab}} entries. That is why the toy of chapter 3 could be done on a table
of probabilities and the real code passes `shift_logits` — scores — to `F.cross_entropy`.

One more property is worth naming because the next chapter leans on it: this formula weights
every position equally. There is no term in it for being right at a position that "matters", no
exponent on the response part, no bonus for the tokens a reader cares about. A thousand tokens
are a thousand equal votes on the loss — which is why a small loss means "the model predicts
the text well on average", not "the model does what a user asked".

A reader can check the mean with a sentence and a pencil before any code: take three token
probabilities, say 0.5, 0.25 and 0.1, write $-\ln$ of each and divide by three; the answer,
{{num:ce.example.mean}}, is the kind of number a trained model prints (its perplexity,
{{num:ce.example.ppl}}), and to know whether that is good you compare it with the uniform line,
not with zero.

## Where to look in TinyLLM

`tinyllm/evaluate.py` computes the mean in two steps and states both in its docstring: the first
is the per-target cross-entropy, the second the shift.

```python
shift_logits = logits[:, :-1].float()
shift_labels = labels[:, 1:]
...
ce = F.cross_entropy(shift_logits.reshape(-1, vocab), safe.reshape(-1), reduction="none").reshape(shift_labels.shape)
masked = ce * valid
total_loss += float(masked.sum())
n_targets += int(valid.sum())
```

The shift in the first two lines is the "next token" of chapter 1 made explicit: position $t$'s
logits are compared with the label at position $t+1$. `reduction="none"` is the whole trick: PyTorch hands back each target's $-\ln p$ separately
instead of one mean, so the code can mask the padding (`valid = shift_labels != -1`), sum the
per-token costs into `total_loss`, count the scored targets separately in `n_targets`, and only
divide at the end — `loss = total_loss / n_targets`. That division is the "mean over positions"
of the formula, written once, and it is why the per-position bins (`bin_sum[b] / bin_cnt[b]`)
and the headline mean come from the same passes: they are different groupings of the same
sum. The model side is just as plain: `F.cross_entropy` also accepts the labels and reduces
internally, and `Llama.forward` uses that form when it is asked for a loss during training.

## The lab

Evaluate the formula on chapter 3's table and check what an average does to two positions:

```
python3 -c "import math; L1, L2 = -math.log(0.30), -math.log(0.50); print(f'pos1 {L1:.3f} pos2 {L2:.3f} mean {(L1+L2)/2:.3f}'); print(f'ppl {math.exp((L1+L2)/2):.3f}')"
```

It prints the two per-position costs (`pos1 1.204 pos2 0.693`, which are the toy's
{{num:toy4.loss_before}} and {{num:toy4.loss_if_top}}) and their mean {{num:ce.toy2.mean}}; that mean's
exponential is {{num:ce.toy2.ppl}} — between the two positions' own perplexities, exactly as an average
order-statistic would be. Then check the real pass the other way round, from the total:

```
python3 -c "print(4488481.14 / 2851445)"
```

It prints `1.574107` (to the printed digits) — the reported A-260K loss, recovered from the
total cost and the count of scored targets that experiment E1 recorded. If you get a different
number, one of the three inputs is from another run: check the count against
{{num:cmp.a260k.targets}}.

## Common misreadings

**Misreading 1 — "cross-entropy is a distance between two probability tables".** It is, in the
general definition; but the language-modelling case has the true distribution one-hot, so the
"distance" reduces to $-\ln p$ of the one correct token. A reader who computes a sum over the
vocabulary is computing something else (the softmax's own gradient, in chapter 8, is a sum over
the vocabulary) — the loss itself needs one entry of the row. The toy table of chapter 3 makes
it visible: its loss depends on the {{num:toy4.p_true}} on `a` and on nothing else in the row.

**Misreading 2 — "a loss below the uniform line means the model is good".** It means the model
is better than guessing at the positions measured, on the data it was measured on. The uniform
line ({{num:ce.ln512}} nats for `tok512`) is a floor only for a model that has learned nothing;
a bigram model clears it easily on TinyStories and still writes nonsense. The loss is an average
of per-position predictions; it says nothing about whether those predictions compose into
coherent text, obey instructions (chapter 5), or mean anything outside the split they were
measured on.

**Misreading 3 — "the mean is the same as the sum".** The sum grows with the number of
positions; the mean does not. On the val split the total cost is {{num:e1.a260k.total_nll}}
nats over {{num:cmp.a260k.targets}} targets; on a shorter text it would be smaller and mean the
same thing per token. The mean is the quantity comparable across lengths — and the mean is the
one that hides the composition: which positions paid what is in the per-position bins
({{num:cmp.a260k.bin1}} against {{num:cmp.a260k.bin3}}), not in the headline. Averages are
summaries; when the question is "where is the model paying", the summary is the wrong reading.

### Self-check

1. Compute $-\ln p$ for $p$ = 0.5, 0.25 and 0.1; which of the three is closest to ln 2?
2. A model assigns probability {{num:toy4.p_true}} to the true token at one position and 1/2 at
   another. What is the two-position mean loss, and its perplexity?
3. Why does the training loop compute a mean rather than a sum — and what would change in the
   comparison of two runs if it summed?
4. The uniform line for `tok512` is at {{num:ce.ln512}} nats; what is the uniform line for
   `tok2048`? (Compute $\ln 2048$.)
5. Experiment E1 recombines the report's three bins into the reported loss. What kind of error in
   a report would that recombination *not* catch?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| cost of $p$ = 0.5 / 0.1 / 0.01 | {{num:ce.neglog.p05}} / {{num:ce.neglog.p01}} / {{num:ce.neglog.p001}} | hand calculation (`facts/handcalc.toml`) |
| uniform-512 line, $\ln 512$ | {{num:ce.ln512}} | hand calculation |
| chapter 3 toy: loss before / after, uniform | {{num:toy4.loss_before}} / {{num:toy4.loss_after}} / {{num:toy4.uniform_baseline}} | `facts/handcalc.toml` |
| A-260K gpt4-clean: loss, ppl, tokens | {{num:cmp.a260k.val_loss}} / {{num:cmp.a260k.val_ppl}} / {{num:cmp.a260k.targets}} | `reports/2026-05-06-compare.md` |
| Era A baseline: loss, ppl | {{num:era_a.a260k.val_loss}} / {{num:era_a.a260k.val_ppl}} | `reports/2024-05-25-a260k-baseline.md` |
| total nats, recombined mean, bins | {{num:e1.a260k.total_nll}} / {{num:e1.a260k.recombined}} / {{num:cmp.a260k.bin1}} … {{num:cmp.a260k.bin3}} | `facts/experiments/E1.md` |
| the mean, in code | `evaluate_tokens`, `F.cross_entropy(..., reduction="none")` | `tinyllm/evaluate.py` |
