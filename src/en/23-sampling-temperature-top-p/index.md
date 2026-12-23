<!--
status: draft
kind: demo
evidence: tinyllm/model.py; tinyllm/sample.py; tests/test_sample.py; reports/2024-06-08-samples.md
-->

# 23 · Sampling: temperature, top-p

## The question

The model hands back a row of probabilities, not a sentence. How does a token get chosen from that
row — and what exactly do the two knobs, temperature and top-p, change?

## Intuition first

Everything in this chapter happens *outside* the network. After chapter 1's loop, the model has
produced one row of probabilities over the vocabulary; the decoder turns that row into one token id.
Figure 23-1 puts the toy row of chapter 3 — `upon` {{num:toy4.p_upon}}, `a` {{num:toy4.p_true}},
`time` {{num:toy4.p_time}}, `once` {{num:toy4.p_once}} — through three decoders side by side.

<figure>
{{#include ../../../figures/23-1-same-logits-three-decoders.en.svg}}
</figure>

Figure 23-1 · One probability row, three decoders: greedy collapses it to a single bar, sampling at T = 1.0 leaves it alone, top-p 0.9 drops the tail and renormalises

Read the four panels left to right. **Greedy** is `argmax`: keep the biggest bar, throw the rest away
({{num:toy4.p_upon}} → 1.00). **Sampling at T = 1.0** is the same row and a draw from it.
**Top-p 0.9** is a cut, not a reshape: sort the row, walk down accumulating until the running sum
reaches the threshold, drop everything after, and renormalise what is left. The first three tokens sum
to {{num:toy4.top_p_cum}}, already past 0.9, so `once` at {{num:toy4.p_once}} is dropped and the
others become {{num:toy4.top_p_upon}}, {{num:toy4.top_p_a}} and {{num:toy4.top_p_time}}.

**Temperature** reshapes the whole row instead. Divide the logits by $T$ before the softmax — which,
since the row already came from a softmax, is the same as raising every probability to the power
$1/T$ and renormalising. At $T = 0.5$ the toy row sharpens from {{num:toy4.p_upon}} to
{{num:toy4.temp05_upon}}, and the tail from {{num:toy4.p_once}} to {{num:toy4.temp05_once}}; at
$T = 2.0$ it flattens: {{num:toy4.temp20_upon}} for `upon` and {{num:toy4.temp20_once}} for `once`.
$T = 1.0$ is the identity. So the two knobs act differently: temperature moves mass between the bars,
top-p and top-k change how many bars can win.

Greedy is cheap and reproducible, and it can get stuck. The samples report of 2024-06-08 ran both
decoders on the same checkpoints with the same prompts and wrote their outputs side by side under
the names `greedy` and `sample_T1.0_topp0.9`; on the prompt `One day, a little girl`, the greedy text
repeats itself — `… It's not a toy. It's not a toy. It's not a toy. …` — while the sampled text keeps
moving, if not always sensibly (`a cold rose`, `a fine journey`). On the other prompt, `Once upon a
time`, the greedy text holds a story together and the sampled text wanders off (`a special
dishwasher`). Neither decoder is "the model's answer": both read the same row and apply a different
rule to it.

In practice the report's default pair is telling: greedy is what you quote when you want the model to
be reproducible, and `sample_T1.0_topp0.9` is what you quote when you want to see what the
distribution holds. The temperature stays at 1.0 in that name — unre-shaped, so the only difference
from greedy is which bars survive the draw — and the seed makes it reproducible anyway: randomness in
the decoder is not the absence of reproducibility, it is a dependency on one more input.

**Top-k** is the simpler cut: keep the $k$ largest probabilities, renormalise, sample. Its weakness is
that $k$ is fixed: when the row is peaked, `k = 10` keeps nine bars of nearly zero; top-p's bound is
on the mass kept instead — when the row is peaked its set is one token, when it is flat its set is
many, and it never fixes a count. Applied to the toy row, top-k 2 is the arithmetic on the left two
columns: keep `upon` and `a`, renormalise by 0.80, and they become {{num:toy4.topk2_upon}} and
{{num:toy4.topk2_a}} — sharper than the row, because the mass of the dropped two has to go
somewhere.

One thing the figure cannot show: the decoder runs at *every* step. Pick a token, append it to the
prompt, run the model again, get a new row, decode again — this is chapter 1's loop with a decoder in
it. So the choice at step one changes the row at step two, and a decoder that occasionally picks a
middling token can steer a generation into a very different place than greedy would have gone. That
compounding is why one temperature setting is a story rather than a statistic, and why comparing two
settings honestly takes many prompts and a fixed seed (chapter 24's samples report prints whole
generations, not per-step rows).

There is one more piece: **the draw itself**. `sample_token` ends in `torch.multinomial(probs, …,
generator=generator)`; with no generator the draw is not reproducible, and with a seeded one it is.
The tests make that a contract: two runs with seed 7 produce the same samples, a different seed
changes the sampled text while the greedy text stays identical, and the prompt's token ids come back
as an untouched prefix of the output.

The row the model produces is over the whole vocabulary, most of whose entries are tiny. That is why
the decoder matters: on a 512-word vocabulary (chapter 7's embedding) or a 32,000-word one, a row can
have a clear leader and a long tail of near-zero numbers, and whether those near-zero numbers can be
picked is exactly what top-p and top-k decide.

## The formula

One probability row $p$ from the model, and the three decoders as three rules on it. Temperature:

$$ p_i(T) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)} = \frac{p_i^{1/T}}{\sum_j p_j^{1/T}} $$

Greedy is $i^{*} = \arg\max_i p_i$; as $T \to 0$ the temperature softmax pushes all mass onto the
argmax, but the code does not compute that limit — it branches on `temperature <= 0` and calls
`argmax`. Top-p keeps the smallest set $A$ of the sorted tokens whose cumulative probability reaches
$p_{\text{thr}}$,

$$ A = \text{smallest prefix with } \sum\_{i \in A} p\_i \ge p\_{\text{thr}}, \qquad p'\_i = \frac{p\_i}{\sum\_{j \in A} p\_j}\\ \text{for } i \in A,\\ \\ 0 \text{ otherwise} $$

and top-k is the same with $|A| = k$ by rank instead of by mass. The order the code applies them:
temperature first, then top-k, then top-p, then the draw — which is worth writing down because the
three do not commute: cutting after a temperature change cuts a differently shaped row than cutting
before it would. Sharpen the toy row to $T = 0.5$ first and the top-p cut changes character: the
running sum reaches the threshold before the third token, so the set shrinks from three tokens to
two. That ordering is a choice made in code, and a decoder that cut first and then sharpened would
keep a different set of words for the same settings.

## Where to look in TinyLLM

`sample_token` in `tinyllm/model.py` is one function of twenty lines, and the first branch is the
one that settles the "temperature zero" question:

```python
if temperature <= 0.0:
    return logits.argmax(dim=-1, keepdim=True)
scores = logits.float() / temperature
```

The cast to float32 before dividing is the same care as in RMSNorm: the row is a distribution, and
it is divided in the wider format. Top-k masks the losers before the softmax by their score
(`scores < vals[:, -1:]` → minus infinity); top-p works on the probabilities after it:

```python
sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
cum = torch.cumsum(sorted_probs, dim=-1)
drop = cum - sorted_probs > top_p
sorted_probs = sorted_probs.masked_fill(drop, 0.0)
```

Read line three carefully because it is the whole top-p rule in a boolean expression: `cum -
sorted_probs` is the cumulative probability *before* the token in question, and a token is dropped
when that prefix already exceeds the threshold. For the toy row: before `time` the running sum is
0.80 (kept), before `once` it is {{num:toy4.top_p_cum}} (dropped) — which is exactly the picture in
Figure 23-1. The remaining probabilities are scattered back into vocabulary order and renormalised,
and the single `torch.multinomial(probs, num_samples=1, generator=generator)` at the end is the draw.

`tinyllm/sample.py` wraps this into the report: `SAMPLE_DECODERS` is a pair
(`greedy` = temperature 0, `sample_T1.0_topp0.9` = temperature 1.0 with top-p 0.9), `generate_samples`
runs each decoder over the prompt list with one `seed` for all of them, and `write_samples_md` writes
the result with the report header — the 2024-06-08 file quoted above carries `config_hash`,
`ckpt_sha256`, the device, the dtype (`fp32 sampling from bf16-trained weights`) and the torch
version, so a quoted sample can be traced to a checkpoint and a decoder.

A final note about scale. Nothing in this chapter depends on the model being a language model: any
row of numbers that sums to one can be decoded by these rules, and the toy row of four words is the
honest size to understand them at. What the model contributes is only the row; the vocabulary size
(chapter 2) sets its width, and the decode loop runs the same twenty lines once per token — which is
why sampling tweaks are cheap to try and hard to compare without a fixed seed, as chapter 31 will
insist.

The loop itself is `Llama.generate`: it takes `max_new_tokens`, `temperature`, `top_k`, `top_p`, a
`seed`, and two flags worth noting — `use_cache` (chapter 18's fork) and `eos_id`, which stops the
loop early when the model emits its end-of-story token. `generate_samples` fixes the seed per prompt
so that every decoder starts its draw from the same place, and calls `generate` once per
(decoder, prompt) pair; the docstring writes the pair out: six prompts by two decoders, fixed seed
per prompt.

## The lab

From the TinyLLM checkout:

```
python -m pytest -q tests/test_sample.py
```

Then, from the same checkout, choose tokens from a fixed row with a fixed seed:

```
python -c "import torch; from tinyllm.model import sample_token; z=torch.log(torch.tensor([[0.50,0.30,0.15,0.05]])); print(sample_token(z,0.0).item()); g=torch.Generator().manual_seed(7); print([sample_token(z,1.0,top_p=0.9,generator=g).item() for _ in range(12)])"
```

It prints the greedy pick (index 0) and then twelve draws at T = 1.0 with top-p 0.9. Change the
temperature to 0.5 in the same command and the draws bunch up on the leading token; change the seed
and the whole sequence changes; take the `top_p=0.9` argument out and index 3 shows up again. Note
that `torch.log` of the row is used as the logits so that the softmax recovers exactly the toy row —
a handy trick for testing a decoder without a model, and without a checkpoint of any kind.

## Common misreadings

**Misreading 1 — "temperature 0 is deterministic sampling".** Sampling at temperature zero is not a
thing the code does: it returns early with `argmax`. The limit $T \to 0$ of the softmax is the
argmax, but writing "deterministic sampling" hides the branch — and it matters, because "temperature
0" and "top-p" behave differently when combined: the early return ignores top-p and top-k entirely. The report's decoder names spell their settings
out for the same reason: nothing about a decoder should have to be guessed from a context. And `temperature=1.0` is not "doing nothing" either: it makes the reshaping an identity while
`top_p` still cuts. The code divides by the temperature, then applies top-k, then top-p — the order
is given under the formula, and the two knobs act on different parts of the row.

**Misreading 2 — "top-p drops tokens whose probability is below 0.9".** Top-p is a bound on the
*cumulative* mass kept, not on any single token: in the toy row it keeps `time` at
{{num:toy4.p_time}}, which is well under the threshold, and drops `once` at {{num:toy4.p_once}},
which is the only token whose tail the cut has to remove. Read the rule as "smallest set reaching the
mass", not "every token above a probability". One detail you only notice in the code: setting `top_p` to 1.0 switches the cut off altogether.
`cum - sorted_probs` is the prefix sum before a token, always below 1, so it never crosses the
threshold; to keep every token, leave `top_p` at 1.0 and do not touch the temperature. That is also
why a sweep has to move the two knobs separately: once the temperature changes, the set top-p keeps
changes with it (the $T = 0.5$ case under the formula falls from three tokens to two), so the two are
not independent measurements.

### Self-check

1. With the toy row, which tokens does top-p 0.9 keep, and what are their new probabilities?
2. Compute the temperature-0.5 probabilities for the toy row from the $p^{1/T}$ form, and check the
   largest against {{num:toy4.temp05_upon}}.
3. Why does `temperature <= 0` return before top-p is looked at, and which figure column would change
   if it did not?
4. In the code's top-p expression, what does `cum - sorted_probs` mean, and which token does it drop
   in the toy row?
5. The 2024-06-08 report wrote two outputs per prompt. Which pieces of the header let you tie a quoted
   output to the checkpoint that produced it?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| the toy row | {{num:toy4.p_upon}} / {{num:toy4.p_true}} / {{num:toy4.p_time}} / {{num:toy4.p_once}} | chapter 3's table (`facts/handcalc.toml`) |
| top-p cut: cumulative, renormalised | {{num:toy4.top_p_cum}} → {{num:toy4.top_p_upon}} / {{num:toy4.top_p_a}} / {{num:toy4.top_p_time}} | this chapter's hand calculation |
| T = 0.5: four probabilities | {{num:toy4.temp05_upon}} / {{num:toy4.temp05_a}} / {{num:toy4.temp05_time}} / {{num:toy4.temp05_once}} | this chapter's hand calculation |
| T = 2.0: four probabilities | {{num:toy4.temp20_upon}} / {{num:toy4.temp20_a}} / {{num:toy4.temp20_time}} / {{num:toy4.temp20_once}} | this chapter's hand calculation |
| decoders in the report | `greedy`, `sample_T1.0_topp0.9` | `reports/2024-06-08-samples.md` |
| the sample tests | `test_generate_samples_deterministic_and_prefix` | `tests/test_sample.py` |
| code | `sample_token`, `SAMPLE_DECODERS` | `tinyllm/model.py`, `tinyllm/sample.py` |
