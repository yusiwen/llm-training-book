<!--
status: draft
kind: demo
evidence: configs/a260k.yaml; tests/test_model.py
-->

# 7 · What 260K parameters are

## The question

The model card says 260,032 parameters. Where are they — and why exactly that number?

## Intuition first

Every parameter in this model is one number of a weight matrix, and there are only a few kinds of
matrix in it (Figure 7-1). Read the ledger from the top.

The **embedding** is a table with one row per vocabulary entry: {{num:era_a.tok512.vocab}} rows of
width 64, which is {{num:a260k.params.emb}} numbers. It turns a token id into a vector, and it is the
only part of the model that knows the vocabulary exists. Then come **five identical blocks**. Each
block opens with an RMSNorm, whose parameters are a gain vector of one number per width, 64 numbers
per norm; then an **attention** with four matrices — query and output at full width, key and value
narrower because the model uses grouped-query attention with four key/value heads instead of eight —
{{num:a260k.params.attn_layer}} numbers in all; then a second RMSNorm; then an **MLP** of the SwiGLU
kind, three matrices of shape 64 by {{num:a260k.params.hidden_dim}}, so each matrix is
{{num:a260k.params.mlp_matrix}} numbers and the three together are {{num:a260k.params.mlp_layer}}. One
block holds {{num:a260k.params.per_layer}} parameters and the five blocks hold
{{num:a260k.params.blocks}}. The model ends with one more RMSNorm gain, {{num:a260k.params.head}}
numbers, and the output head that turns a width-64 vector into a score for every vocabulary entry —
which is **tied** to the embedding table: the same {{num:a260k.params.emb}} numbers, read backwards,
not a second copy. Add the pieces: {{num:a260k.params.emb}} + {{num:a260k.params.blocks}} +
{{num:a260k.params.head}} = {{num:a260k.params.total}}.

<figure>
{{#include ../../../figures/07-1-parameter-ledger.en.svg}}
</figure>

Figure 7-1 · Where the 260K parameters sit: most of them are the MLP's, and the embedding is counted once

What the matrices do is worth a sentence each, because the count is only interesting if the shapes
mean something. Inside one block: the first norm rescales the width-64 vector that arrives; `wq` and
`wk` turn it into queries and keys, `wv` into values, and `wo` maps the attended result back to width
64; the second norm does the same job before the MLP, whose two up-matrices (`gate`, `up`) widen 64 to
{{num:a260k.params.hidden_dim}} and whose down-matrix comes back to 64. Attention reads and writes
width 64 four times per block; the MLP reads and writes it three times through a wider middle. Every
parameter of the model is inside one of those maps, and no parameter lives anywhere else.

A number worth carrying in your head: at four bytes per float32 number, a copy of the weights is
roughly one mebibyte — 260,032 numbers is not a big file. Half precision halves it. This is the reason
the book can ask you to inspect checkpoints in later chapters without ceremony: the whole model fits in
the space of a photograph. It also means that "a bigger model" is always a statement about shapes, and
the ledger formula tells you exactly which shape grew.

The shares are the part to remember. The MLPs take {{num:a260k.params.mlp_total}} parameters —
{{num:a260k.params.share_mlp}}% of the model; attention takes {{num:a260k.params.attn_total}} —
{{num:a260k.params.share_attn}}%; the tied embedding is {{num:a260k.params.share_emb}}%, and every
norm gain in the model put together is {{num:a260k.params.share_norm}}%. In words: this is mostly a
stack of small MLPs with an attention layer attached to each, not the other way round.

The config's name, `a260k`, is a rounding of the title: {{num:a260k.params.total}} parameters is
"260K" to three significant figures. That naming habit — the name repeats the ledger, rounded — is
what makes a report header readable at a glance: when a chapter says the run was A-260K, the reader
knows which ledger to open. It also carries a small trap: two models named by size can sit on either
side of a rounding boundary, so the exact sum is the thing to compare, never the name.

Two design choices are visible in the arithmetic before any training happens. The hidden width of the
MLP is {{num:a260k.params.hidden_dim}}, not a round 64 or 128: the rule in the code is $8d/3$ rounded
to a multiple of four, which for width 64 lands on {{num:a260k.params.hidden_dim}}; it is the width
that the three SwiGLU matrices share. And the key and value matrices are half the size of query and
output ({{num:a260k.params.kv}} against {{num:a260k.params.qo}}) because four key/value heads of width
{{num:a260k.params.head_dim}} make a {{num:a260k.params.kv_dim}}-wide projection instead of a 64-wide
one: chapter 16 is where that decision is explained; here it shows up as a number.

There are no bias vectors anywhere: every linear layer is created with `bias=False`, and RMSNorm has a
gain but no bias. So the ledger has very few "invisible" parameters — the rows of Figure 7-1 are the
whole model, and the model's memory footprint in a checkpoint is essentially this count times the bytes
per number.

Why a ledger at all, if the code can print the count in one line? Because the printed number is only
checkable when you know what it is made of. "260,032 parameters" is a claim that can be wrong in a
hundred ways — a missing tie, an extra bias, a hidden width off by four — and the way to notice is to
have the sum in front of you, term by term, the way Figure 7-1 has it. A model card that says
"260,032" without a ledger is a slogan; one that shows the terms is a measurement.

**Update of 2026-04-26 — the ledger keeps its shape at three larger sizes.** The repo now also ships
`b1m` ({{num:b1m.params.total}}), `c11m` ({{num:c11m.params.total}}) and `d26m`
({{num:d26m.params.total}}) configurations; chapter 19 lays all four ledgers side by side. The pattern this chapter draws at 260K survives the climb: the MLP takes about two thirds of the
parameters at every size, the vocabulary term is 512 words here and 2048 in the three larger configs
(so the embedding's share first rises, at B-1M, then falls as depth wins), and the hidden width is
rounded to a multiple of `multiple_of` — 4 here, 64 there, which is why B-1M's hidden width is 320 and
not 384.

## The formula

The ledger has a closed form, shorter than its table:

$$ N = L\left(2d^2 + 2\\,d\\,d_{kv} + 3\\,d\\,h + 2d\right) + d + V\\,d $$

where $d$ is the width (64), $L$ the number of blocks (5), $d_{kv}$ the total key/value width
({{num:a260k.params.kv_dim}}), $h$ the MLP hidden width ({{num:a260k.params.hidden_dim}}), $V$ the
vocabulary ({{num:era_a.tok512.vocab}}), and the last two summands are the final norm gain ($d$) and
the tied embedding ($V d$). One summand per weight matrix: $2d^2$ for query and output, $2 d d_{kv}$
for key and value, $3 d h$ for gate, up and down, $2d$ for the two norm gains inside a block. Plugging
the config in:

$$ 5 \times ({{num:a260k.params.qo}} + {{num:a260k.params.kv}} + {{num:a260k.params.mlp_layer}} + {{num:a260k.params.norm_layer}}) + {{num:a260k.params.head}} + {{num:a260k.params.emb}} = {{num:a260k.params.total}} $$

With `tie_embedding` false the last term doubles, which is where the untied figure
{{num:a260k.params.untied}} in the table below comes from.

The figure puts the two counts on one horizontal scale: the same 260K model with the table
counted once on top, and twice underneath, and the difference is exactly one more table —
{{num:a260k.params.emb}} numbers, which is {{num:a260k.params.share_emb}}% of the tied model.

<figure>
{{#include ../../../figures/07-2-tied-vs-untied-embedding.en.svg}}
</figure>

Figure 7-2 · tied vs untied embedding — the same 260K model: one table of {{num:a260k.params.emb}}
numbers read twice makes {{num:a260k.params.total}} parameters; a second table makes
{{num:a260k.params.untied}}

The formula is not a summary written after the fact: it is a function in the code, and a test asserts
that it agrees with the instantiated model for every shipped configuration. That assertion is what
makes the chapter possible — the arithmetic in Figure 7-1 and the code's own count are two independent
computations that have to meet.

It also says why the shares look the way they do at this size. With $h \approx 8d/3$, the MLP term
$3dh$ is about $8d^2$; the attention term, with $d_{kv} = d/2$, is $2d^2 + d^2 = 3d^2$. The MLP is
therefore the large term at any width, and the term that grows with the vocabulary is the embedding —
{{num:a260k.params.share_emb}}% here at a 512-word vocabulary, and the dominant term if the same
widths were paired with a large vocabulary. Changing the vocabulary moves one summand; changing the
width moves all of them. Both moves are computable before any run: given a config, the ledger gives
its size without training anything, which is how a plan can rank candidate sizes without spending a
GPU-hour on each.

## Where to look in TinyLLM

In `configs/a260k.yaml`, the six numbers that decide the whole count sit in the first lines:
`d_model: 64`, `n_layer: 5`, `n_head: 8`, `n_kv_heads: 4`, `vocab_size: 512`, `multiple_of: 4`,
`tie_embedding: true`. In `tinyllm/config.py`, the closed form is one function:

```python
def count_parameters_formula(cfg: Config) -> int:
    """Closed-form parameter count of the Llama model (see PLAN section 4.1)."""
    m = cfg.model
    d = m.d_model
    per_layer = (
        2 * d * d  # q, o
        + 2 * (d * m.n_kv_heads * m.head_dim)  # k, v
        + 3 * d * m.hidden_dim  # gate, up, down
        + 2 * d  # two RMSNorm gains
    )
    head = d + (m.vocab_size * d if m.tie_embedding else 2 * m.vocab_size * d)
    return m.n_layer * per_layer + head
```

The matrices are declared in `tinyllm/model.py`: `RMSNorm` holds `self.weight` and nothing else;
`CausalSelfAttention` creates `wq`, `wk`, `wv`, `wo` with `bias=False`; `SwiGLU` creates `gate`, `up`,
`down`; and `Block` places `norm1`, `attn`, `norm2`, `mlp` in that order. When the head is tied, the
last linear map is `F.linear(x, self.tok_emb.weight)` — the embedding matrix reused, so it is counted
once.

The assertion that keeps all of this honest lives in `tests/test_model.py`:

```python
def test_param_count_matches_formula_tiny():
    cfg = _cfg(64, 2, 8, 4, 128, 4, True)
    model = Llama(cfg)
    assert sum(p.numel() for p in model.parameters()) == count_parameters_formula(cfg)
    assert count_parameters_formula(cfg) == 2 * 45_440 + 64 + 128 * 64
```

The second assertion is a hand-computed check on a toy model: two blocks of `45_440`, the final norm
`64`, and a 128-word embedding. It is the arithmetic of this chapter, run on a model small enough to
build in a test.

Two more helpers in the same module are worth knowing as you read the config. `ModelConfig` exposes
`head_dim` (width divided by head count) and `hidden_dim` (the $8d/3$ rule rounded to `multiple_of`),
so the formula never repeats those rules — the config computes them once and both the model and the
count read them. `validate()` refuses configurations whose shapes do not line up: the head count must
divide the width, the vocabulary and the number of layers must be positive, and so on. A parameter
count is then a property of a config that the code has already checked is constructible.

## The lab

From the TinyLLM checkout, one command prints the closed form and the instantiated model side by side:

```
python -c "from tinyllm.config import load_config, count_parameters_formula as f; from tinyllm.model import Llama; c = load_config('configs/a260k.yaml'); m = Llama(c); print(f(c), sum(p.numel() for p in m.parameters()))"
```

It prints `{{num:a260k.params.total}} {{num:a260k.params.total}}`: formula and tensor sum agree. If
the two numbers ever differ, stop — one of them is not the model you think it is. Then
run `pytest tests/test_model.py -q`, where the untied variant and the other configurations are checked
too. Look at the shapes the test prints if you add `p.shape` to the loop: every matrix that appears there
is one of the terms in the formula, and any shape that does not fit one of the terms is a bug. Finally
do the ledger by pencil: write the four terms of one block, add them to get
{{num:a260k.params.per_layer}}, multiply by five for {{num:a260k.params.blocks}}, add
{{num:a260k.params.head}} and {{num:a260k.params.emb}}, and compare with the title of the chapter. If
your sum misses by {{num:a260k.params.norm_layer}} or by {{num:a260k.params.head}}, you forgot the norm
gains — the most common slip, because they are the smallest rows of the figure. Round your sum to three figures at the end and you have the model's name, 260K.

## Three common misreadings

**Misreading 1 — "the model is mostly its vocabulary".** The embedding is {{num:a260k.params.share_emb}}%
of this model; the five blocks are the rest. The vocabulary term is the one that scales with $V$, so at
a 512-word vocabulary it is modest — and it is the term that would take over if the same widths were
paired with a large vocabulary. Guessing a parameter count from "vocabulary times width" is off by a
factor of eight here.

**Misreading 2 — "attention is the expensive part — that is why transformers are big".** At this size
attention is {{num:a260k.params.share_attn}}% of the parameters and the MLP is
{{num:a260k.params.share_mlp}}%. Attention is the part that mixes *positions*, and it is the part whose
cost grows with the sequence length; the parameters of this model are mostly the MLP's three matrices.
Both statements are true and they are about different things — chapter 22 measures the time side, where
the balance is different again. The habit to keep is to say *which* budget a claim is about: parameter
count, memory of the cache, or milliseconds per step. They rank the components differently, and none of
them is "the model".

**Misreading 3 — "tie_embedding is a rounding detail".** Without it the model would have
{{num:a260k.params.untied}} parameters instead of {{num:a260k.params.total}}: one more matrix the size
of the vocabulary times the width, read once at the input and once at the output. For a small
vocabulary that is {{num:a260k.params.share_emb}}%; on a large vocabulary the same choice would be the
largest single saving in the model. It also means there is one fewer matrix to keep in a checkpoint,
which is why this chapter makes the checkpoint's size predictable before you ever load one.

### Self-check

1. From the formula, which four terms add up to the {{num:a260k.params.per_layer}} numbers of one
   block?
2. Why are the key and value matrices smaller than query and output, and by what factor?
3. With `tie_embedding: false`, how many parameters would A-260K have?
4. The formula has one summand that does not scale with the width. Which one, and how does its share
   change between a 512-word and a 32K-word vocabulary?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| total parameters | {{num:a260k.params.total}} | `configs/a260k.yaml` (`count_parameters_formula`) |
| embedding (tied) | {{num:a260k.params.emb}} | `configs/a260k.yaml`; `tests/test_model.py` |
| attention, MLP, norms per block | {{num:a260k.params.attn_layer}} / {{num:a260k.params.mlp_layer}} / {{num:a260k.params.norm_layer}} | `configs/a260k.yaml` |
| one block, five blocks | {{num:a260k.params.per_layer}} / {{num:a260k.params.blocks}} | `configs/a260k.yaml` |
| one MLP matrix | {{num:a260k.params.mlp_matrix}} | `configs/a260k.yaml` |
| MLP hidden width, kv width, head width | {{num:a260k.params.hidden_dim}} / {{num:a260k.params.kv_dim}} / {{num:a260k.params.head_dim}} | `configs/a260k.yaml`; `tinyllm/config.py` |
| shares: MLP / attention / embedding / norms | {{num:a260k.params.share_mlp}}% / {{num:a260k.params.share_attn}}% / {{num:a260k.params.share_emb}}% / {{num:a260k.params.share_norm}}% | this chapter's hand count |
| untied total | {{num:a260k.params.untied}} | `tests/test_model.py` |
| the report's figure for the model | {{num:era_a.a260k.params}} | `reports/2024-05-25-a260k-baseline.md` |
