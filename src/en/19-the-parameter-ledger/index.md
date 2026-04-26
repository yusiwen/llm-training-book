<!--
status: draft
kind: demo
evidence: configs/a260k.yaml; tests/test_model.py; reports/2024-05-25-a260k-baseline.md
-->

# 19 · The parameter ledger

## The question

Chapter 7 counted A-260K's {{num:a260k.params.total}} parameters by hand. Why write the count down
as a formula at all — and how would you check that a parameter count printed in a report is the
count of the model that was actually run?

## Intuition first

A ledger is not a number; it is a list of terms, one term per weight matrix, with the shape that
produced it. Figure 19-1 writes A-260K's ledger that way — the same arithmetic as chapter 7, cut by
the terms of the closed form instead of by the components of the model.

<figure>
{{#include ../../../figures/19-1-the-ledger-term-by-term.en.svg}}
</figure>

Figure 19-1 · A-260K's ledger term by term: every row is one matrix shape repeated, summed at the bottom to 260,032

Every row of the shape column is a design decision wearing a number: `64 × 32` for key and value is
the grouped-query choice of chapter 16 (four key/value heads), `64 × 172` is the $8d/3$ SwiGLU rule
of chapter 18, and the single `512 × 64` row instead of two is the tied head. Read it down the shape column and you can see why shapes are the whole story: `64 × 64` for query
and output, `64 × 32` for key and value (the grouped-query half), `64 × 172` for each of the three
MLP matrices, `512 × 64` for the embedding that the head reuses. The counts on the right come from
multiplying rows by columns; the sums at the bottom come from adding them up; the total is the
number on the model card.

Now the check that makes the ledger worth writing: three numbers have to agree. The ledger's sum —
{{num:a260k.params.total}}. The sum over the instantiated model's tensors — also
{{num:a260k.params.total}}, which is what the test in chapter 7 asserts. And the number in the
report's header, which for the baseline run of 2024-05-25 reads, on its config line,
`configs/a260k.yaml (260,032 params; d_model 64, n_layer 5, n_head 8, n_kv_heads 4, vocab 512,
block 512; config_hash …)`. Formula, tensors, report: when all three agree, "260K" is a fact about a
specific model rather than a label; when they disagree, the ledger says which term to look at.

The header line carries one more thing worth noticing: a `config_hash`. The config is hashed
canonically when the run starts (the training command prints a `CONFIG_HASH` line before it does
anything), so the shape that produced the count is pinned in the same breath as the count. Change a
single field — the number of key/value heads, the tie flag, the vocabulary — and the hash moves; the
report's parameter count would move too, and the ledger tells you why.

The reason to keep a closed form rather than a printed number is that shapes come before runs. The
formula has no training in it: give it a config and it returns the size of the model that config
would build. That makes it a planning tool, and one worth using before booking GPU-hours. Three
what-ifs, computed with the same formula:

- Setting `tie_embedding: false` adds one more embedding-sized matrix: {{num:a260k.params.total}} →
  {{num:a260k.params.untied}}.
- Halving the key/value heads (four → two) halves the key and value matrices: their combined count
  drops from {{num:a260k.params.kv}} to {{num:a260k.params.kv_half}}.
- Doubling the width (width 128, sixteen heads of head width eight, hidden width 340) multiplies the
  block terms by a bit more than three and a half: the model would be {{num:a260k.whatif.width128}}.
- Doubling the depth instead (ten layers, same width) is linear: ten blocks plus the same head give
  {{num:a260k.whatif.depth10}} — under twice A-260K, because the embedding does not grow with depth.

And one what-if that changes a different term: keep every width and raise the vocabulary to 32,000
words. The embedding term becomes 32,000 × 64 = 2,048,000 numbers on its own and the model jumps to
{{num:a260k.whatif.vocab32k}} — nine tenths of which is the vocabulary. A ledger is also how you
notice which of your decisions is about to dominate the bill.

One more use of a ledger: it is the only defence against a number that has been copied instead of
computed. Parameter counts in reports and slides are exactly the kind of integer that gets typed by
hand and drifts; a ledger with a test that compares the formula to the instantiated model makes that
drift fail loudly at the next full test run. In this project the count enters the report's header
from the code, and the test suite checks the code, so a stale number cannot survive both.

The same ledger habit works for tensors that are not parameters. Chapter 18 counted the key/value
cache per token as $2 \cdot L \cdot n_{kv} \cdot d_k$ numbers — a small ledger of three shapes and
a constant — and the activations of chapter 9's forward pass are a third: one logits tensor of
batch × window × vocabulary numbers per step. None of them is a parameter, and all of them are
shaped arithmetic of the same kind: read the config, multiply rows by columns, sum. When a chapter
later says "this costs memory", the ledger is what turns that into a number you can check.

## The formula

The closed form again, because every what-if above is one evaluation of it:

$$ N = L\left(2d^2 + 2\\,d\\,d_{kv} + 3\\,d\\,h + 2d\right) + d + V\\,d $$

with $L$ layers, width $d$, key/value width $d_{kv}$, MLP hidden width $h$, vocabulary $V$, and the
last two terms the final norm gain and the tied embedding. Its shape is the message: $N$ is linear
in the layer count $L$ and in the vocabulary $V$, linear in the hidden width $h$, and quadratic in
the width $d$. So adding a layer costs one block ({{num:a260k.params.per_layer}} here), adding a
word to the vocabulary costs $d$ numbers (64), and widening the model costs a multiple of everything
at once — which is why the what-ifs above were cheap to predict.

The formula is also a reconciliation contract between chapters. Chapter 7 turned the ledger into a
bar chart of the model's components; this one turns it into the terms of the formula; the baseline
report prints the same total in its header; and the test suite asserts that the formula equals the
sum over tensors. Four statements of one number, each written down by a different piece of the
project — none of them typed twice by hand — if a reader now meets a parameter count elsewhere in this book (in a hardware discussion, in a
comparison table) it is one of these four, and it can be traced back to the shape line of the
config it came from.

## Where to look in TinyLLM

The formula lives in `tinyllm/config.py` (`count_parameters_formula`, quoted in chapter 7) and is
called from the tests; the running code prints the *other* two statements of the number. At the top
of a run, `tinyllm/train.py` prints `CONFIG_HASH` from `cfg.config_hash`, and the model's own total
is obtained where any PyTorch model's total is: `sum(p.numel() for p in model.parameters())`. The
report's header then quotes both the config string and the hashes — the baseline report's line is
the one quoted above, with the config path, the parameter count, the six shape fields in parentheses
and the config hash at the end.

`tests/test_model.py` holds the reconciliation in two assertions. The first compares the formula
with the instantiated model on a small config; the second is a hand number,

```python
assert count_parameters_formula(cfg) == 2 * 45_440 + 64 + 128 * 64
```

— two blocks, the final norm, and a 128-word embedding — the arithmetic of this chapter's figure done
on a model small enough to build inside a test. `tests/test_config.py` adds that the config hash is
deterministic, that the checked-in `configs/a260k.yaml` has the hash the tests expect, and that
changing one field changes the hash. That last test is the one that makes the hash worth quoting:
a hash that ignores a field is a hash that will let a shape change pass unnoticed, so the test
changes one field of the config and asserts the hash moves. Together the two test files mean that "{{num:a260k.params.total}}
parameters" is a statement the project can check, not a label a report copies forward by hand.

## The lab

From the TinyLLM checkout, compute the ledger of A-260K and of the width-doubled what-if in one
command:

```
python -c "from tinyllm.config import Config, count_parameters_formula as f; import yaml; raw=yaml.safe_load(open('configs/a260k.yaml')); print(f(Config.from_dict(raw))); raw['model']['d_model']=128; raw['model']['n_head']=16; print(f(Config.from_dict(raw)))"
```

It prints `{{num:a260k.params.total}}` and `{{num:a260k.whatif.width128}}`; if they ever come out
otherwise, one of the two configs is not what you think it is. Then check the third
statement — the report's header — by reading it:

```
grep -n "params" reports/2024-05-25-a260k-baseline.md
```

The config line it prints carries the same count. Now edit the one command to also set
`vocab_size: 32000` and watch the total jump to {{num:a260k.whatif.vocab32k}}: that is the second
what-if of the intuition section, computed rather than claimed. (Leave the checked-in config alone;
do the edit on a copy in the snippet, as the command above does.)

When the three numbers agree — formula, tensors, report header — the ledger has done its job for this
model; when you next meet a "260K" in a table of results, you will know exactly which shapes that
name stands for.

## Update of 2026-04-26 — the same ledger at three larger sizes

The repo has since grown three configs above A-260K: `b1m` (added 2026-04-05), `c11m` (2026-04-11)
and `d26m` (2026-04-12). None of them introduced a term the formula does not have — the ledger simply
gets wider, longer and a bigger vocabulary. Evaluating the closed form for all four is one command
apart, and the totals are:

| config | d | L | heads (kv) | V | h | one block | blocks | tied embedding | total |
|---|---|---|---|---|---|---|---|---|---|
| A-260K | 64 | 5 | 8 (4) | 512 | {{num:a260k.params.hidden_dim}} | {{num:a260k.params.per_layer}} | {{num:a260k.params.blocks}} | {{num:a260k.params.emb}} | {{num:a260k.params.total}} |
| B-1M | 128 | 6 | 4 (4) | 2048 | {{num:b1m.params.hidden_dim}} | {{num:b1m.params.per_layer}} | {{num:b1m.params.blocks}} | {{num:b1m.params.emb}} | {{num:b1m.params.total}} |
| C-11M | 384 | 6 | 6 (6) | 2048 | {{num:c11m.params.hidden_dim}} | {{num:c11m.params.per_layer}} | {{num:c11m.params.blocks}} | {{num:c11m.params.emb}} | {{num:c11m.params.total}} |
| D-26M | 512 | 8 | 8 (8) | 2048 | {{num:d26m.params.hidden_dim}} | {{num:d26m.params.per_layer}} | {{num:d26m.params.blocks}} | {{num:d26m.params.emb}} | {{num:d26m.params.total}} |

<figure>
{{#include ../../../figures/19-2-the-ledger-at-four-sizes.en.svg}}
</figure>

Figure 19-2 · the same ledger at four sizes: the shares of embedding, attention and MLP are shown as
bars, the totals at the right

Three details the table teaches that one config could not. First, the hidden width is *rounded*, not
computed exactly: $h = \operatorname{round}(8d/3 / m) \cdot m$, and A-260K's config has `multiple_of: 4` while the three later ones
have 64 — so A-260K's $170.7$ becomes 172 and B-1M's $341.3$ becomes 320, not 384. A reader re-deriving
B-1M's count by hand and landing a few thousand off has probably rounded to the wrong multiple.
Second, the share bars are not constant: embedding is 12.6% at A-260K, rises to 18.8% at B-1M (wide
vocabulary, narrow model), then falls to 6.9% and 4.0% as depth and width outgrow it; attention rises
from 23.6% to 32.3% because every later config also drops GQA for full multi-head — $n_{kv} = n_{head}$ —
so the key and value projectors cost as much as the query ones. The MLP's share dips at B-1M for the
same two reasons stacked together, and returns to about two thirds. Third, the three statements still
agree: the formula, `sum(p.numel() ...)`, and the report header — the C-11M report's config line reads
{{num:era_b.c11m.params}} tied params, exactly the closed form's total.

The step from 260K to 11.4M also settles a question this book could only assert at 260K: whether the
size buys loss. C-11M, evaluated on the same gpt4-clean validation bytes as A-260K, reaches val bpb
{{num:era_b.c11m.val_bpb}} against A-260K's {{num:era_b.a260k_clean.val_bpb}} — about 1.85× lower per
byte, and below the 0.70 gate the baseline missed. Two caveats keep the comparison honest: C-11M uses
its own `tok2048` tokenizer ({{num:era_b.c11m.tokens_per_byte}} tokens per byte against A's
{{num:era_a.tok512.tokens_per_byte}}), which is why the comparison is in bits per byte and not in
perplexity; and the checkpoint is {{num:era_b.c11m.ckpt_mb}} MB, about three copies of the weights,
because the optimizer state travels with them.

## Three common misreadings

**Misreading 1 — "the parameter count is a scorecard".** A parameter count is a size, not a
quality. Two models of the same size can differ in loss by far more than two models that differ by a
few percent in size; and the choice of where to spend parameters — tied or untied embedding, how
many key/value heads — is a question to measure, not a number to maximise. Chapters 10 and 20 do
that measuring; the ledger's job is to make such comparisons possible on honest sizes, not to settle
them.

**Misreading 2 — "the formula is a summary written after the model is built".** It is a function in
the code, called by the tests, and its value can be computed before any tensor exists — which is
what the what-ifs above do. A summary cannot predict; this can, and the test that it agrees with the
instantiated model is what keeps the prediction honest. The habit to take away is cheap: before
believing a size used in a trade-off argument — "twice as wide for the same budget" — evaluate the
formula for both candidates and see whether the budgets actually match.

**Misreading 3 — "the vocabulary is free".** The embedding term is $V \cdot d$: linear in the
vocabulary, not a rounding error. At A-260K's 512-word vocabulary it is
{{num:a260k.params.emb}} numbers (`share` {{num:a260k.params.share_emb}}%); its share of the model is
{{num:a260k.params.share_emb}}% at A-260K's 512-word vocabulary; at a 32,000-word vocabulary with
the same widths it is nine tenths of the model. Tying the output head to the
embedding is a decision about that same term — it removes one copy of it — which is why the tie flag
sits next to the vocabulary in every config. A large vocabulary buys shorter token sequences
(chapter 2) and pays for them in exactly this term; the trade is between sequence length and
embedding size, and the ledger is where both sides of it are visible at once.

### Self-check

1. Recompute the four terms of one block from Figure 19-1's shape column, and check their sum
   against the "one block" row.
2. Which of the three reconciliations (formula, tensors, report) would catch a wrong `n_kv_heads`
   in a config before any training runs?
3. The width-doubled what-if is {{num:a260k.whatif.width128}} — a little over three and a half
   times {{num:a260k.params.total}}. Explain the factor with the quadratic and linear terms of the
   formula.
4. In the 32,000-word what-if, what happens to the *share* of the block terms, and why?
5. A paper reports "35M parameters" for a model with a 32K vocabulary and width 128. Which term of
   the formula do you check first, and why?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| A-260K total, untied total | {{num:a260k.params.total}} / {{num:a260k.params.untied}} | `configs/a260k.yaml`; `tests/test_model.py` |
| terms: q+o, k+v, MLP, norms per block | {{num:a260k.params.qo}} / {{num:a260k.params.kv}} / {{num:a260k.params.mlp_layer}} / {{num:a260k.params.norm_layer}} | chapter 7's ledger (`facts/handcalc.toml`) |
| one block, five blocks, final norm, embedding | {{num:a260k.params.per_layer}} / {{num:a260k.params.blocks}} / {{num:a260k.params.head}} / {{num:a260k.params.emb}} | `facts/handcalc.toml` |
| key + value with two kv heads | {{num:a260k.params.kv_half}} | this chapter's hand count |
| what-if: width doubled / vocabulary 32,000 | {{num:a260k.whatif.width128}} / {{num:a260k.whatif.vocab32k}} | this chapter's hand count |
| B-1M / C-11M / D-26M totals | {{num:b1m.params.total}} / {{num:c11m.params.total}} / {{num:d26m.params.total}} | `configs/{b1m,c11m,d26m}.yaml`; closed form = tensors |
| C-11M report header params, val bpb | {{num:era_b.c11m.params}} / {{num:era_b.c11m.val_bpb}} | `reports/2026-04-25-c11m.md` |
| A-260K val bpb on the same gpt4-clean bytes | {{num:era_b.a260k_clean.val_bpb}} | `reports/2026-04-18-a260k-gpt4clean.md` |
| report header count | {{num:era_a.a260k.params}} | `reports/2024-05-25-a260k-baseline.md` |
| config hash on the report's config line | `config_hash e5f43981…` | `reports/2024-05-25-a260k-baseline.md` |
