<!--
status: draft
kind: demo
evidence: tests/test_attention.py; tinyllm/model.py
-->

# 16 · Attention and the causal mask

## The question

At position ten, how does the model pull information from positions one to nine — and what stops it
from taking one step ahead and reading position eleven?

## Intuition first

Everything so far treated a position as if it stood alone: the embedding gave it a vector, the MLP
would transform that vector, and the next-token table of chapter 3 would be read off the end. The one
piece of the model that lets a position *look at other positions* is attention, and it works by three
linear maps and one masked average.

For a single head, on a sequence of length $T$: every position produces a **query** (what am I
looking for?), a **key** (what do I have to offer?) and a **value** (what would I pass on?). Compare
each query with every key by a dot product, divide by $\\sqrt{d_k}$ to keep the numbers in a sane
range, **block the pairs that look into the future**, run a softmax over each row, and take the
weighted average of the values. Five steps, two of them carrying the entire chapter: the mask, and
the fact that everything else is just the softmax row of chapter 3.

<figure>
{{#include ../../../figures/16-2-one-head-five-steps.en.svg}}
</figure>

Figure 16-2 · One attention head in five steps, with the shape of each intermediate

Figure 16-2 gives the shapes for this project's model: a `512`-token window, a head width of `8`, so a
query matrix of $512 \\times 8$, a score grid of $512 \\times 512$, and an output back at
$512 \\times 8$ per head. The grid is the expensive part: for every head, $T^2$ scores are computed
and thrown through a softmax. At a {{num:era_a.a260k.block_size}}-token window that grid has
512 × 512 cells per head, and this is why attention's cost grows with the square of the sequence
length — chapter 22's throughput figures depend on the window as much as on the width.

The mask is the only step whose job is not arithmetic. A position at index $i$ may look at $j$ only if
$j \\le i$; every cell above the diagonal of the grid is set to $-\\infty$ before the softmax, so its
weight becomes zero and the row of allowed weights still sums to one (Figure 16-1).

<figure>
{{#include ../../../figures/16-1-the-causal-mask.en.svg}}
</figure>

Figure 16-1 · The causal mask on four words, and the leak test that would catch a broken mask

Read Figure 16-1 as a table of permissions. Row `a` — the third word — sees `once`, `upon` and itself;
it cannot see `time`, which is still in the future from where that row sits. Read it again as a
sentence: "position $i$ sees positions $1..i$". That sentence is the definition of a causal language
model, and the whole point of a masked grid is to enforce it.

How would you know the mask is right? Not by reading the mask array — by testing the invariant it
exists for. Change the tokens in the tail of a sequence, and the logits at every position *before* the
change must be identical, because those positions could not see the tail. That is exactly what the
project's leak test asserts: it runs the model twice on a sequence, changes the last few tokens in
the second copy, and compares the two outputs at the earlier positions. If a mask bug ever let a
position peek at the future, the two outputs would differ there and the test would fail. The side
panel of Figure 16-1 is the test in three lines: one change, one comparison, one conclusion.

What each step does to the shapes and the senses, in one pass. Step one takes a query (one vector)
and produces a row of scores — one score per key position, so the row has $T$ entries. Step two
divides the row by a constant, which changes nothing about the ranking but keeps the largest scores
from saturating the softmax. Step three sets some of those scores to $-\infty$ — not to zero: to
$-\infty$, so that later exponentiating can only produce zero. Step four is the softmax of chapter 3,
applied row by row: non-negative weights summing to one. Step five uses those weights to average the
value vectors: the output of the head at position $i$ is a mixture of the values of positions $1..i$,
with the weights the softmax produced. Every position's output is therefore a convex combination of
the values it was allowed to see — which is the sense in which attention "moves information between
positions" and the sense in which it is still just arithmetic on rows.

A second piece of bookkeeping is that this project does not run eight separate heads of the same
width: it runs **8 query heads** and only **4 key/value heads**, a pattern called grouped-query
attention. The keys and values are projected to a width of {{num:a260k.params.kv_dim}} instead of 64
and shared between pairs of query heads — chapter 7 counted the parameters that saves;
the broadcasting is done by `F.scaled_dot_product_attention(..., enable_gqa=...)` in `tinyllm/model.py`
— a refactor of 2025-10-21; before it the code repeated the key/value heads by hand with
`repeat_interleave`, because `enable_gqa=` needs torch 2.5 or newer and the 2024 stack ran torch 2.3.
For this chapter it only changes a shape: the score grid is still per query head, and the mask is
the same grid for every head.

## The formula

Write the five steps as one line for a single head, with $Q$ shaped $T \\times d_k$, $K$ and $V$
shaped $T \\times d_k$, and a mask $M$ that is $0$ where $j \\le i$ and $-\\infty$ above:

$$ \\mathrm{Attn}(Q, K, V) = \\mathrm{softmax}\\!\\left(\\frac{Q K^\\top}{\\sqrt{d_k}} + M\\right) V $$

The mask is added to the scores before the softmax, not applied to the weights after it. That order
matters: adding $-\\infty$ gives those cells exactly zero weight, and the softmax then renormalises
the remaining cells so that the row still sums to one. Zeroing cells after the softmax would leave a
row that sums to less than one, and the output would shrink for no reason. The scaling by
$\\sqrt{d_k}$ is there because a dot product of two $d_k$-dimensional vectors has a variance that
grows with $d_k$; dividing keeps the scores in a range where the softmax is neither flat nor a
one-hot spike — with a head width of 8 the scale factor is $\\sqrt{8}$.

The multi-head version is the same line run several times with different projections, the outputs
concatenated back to width 64, and one more linear map (`wo`) applied. In this project that map is
the only place the heads are mixed: before it, each head is an independent average over the same
masked grid.

## Where to look in TinyLLM

In `tinyllm/model.py`, `CausalSelfAttention.__init__` is where the four projections and the head
counts live — and the narrower key/value width is visible in the arguments:

```python
self.wq = nn.Linear(cfg.d_model, cfg.n_head * self.head_dim, bias=False)
self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
self.wo = nn.Linear(cfg.n_head * self.head_dim, cfg.d_model, bias=False)
```

Its `forward` reshapes to `(batch, heads, T, head_dim)`, applies RoPE to queries and keys (chapter
17), concatenates the cached keys and values when a cache is given (chapter 18), and then hands the
matrices to `F.scaled_dot_product_attention(q, k, v, is_causal=..., enable_gqa=...)` (the 2024 code
expanded `k` and `v` with `repeat_interleave` instead; both compute the same thing, and the manual
reference in `tests/test_attention.py` is what makes swapping them safe). The order of
those operations is not arbitrary: RoPE rotates queries and keys *before* the dot product, so the
scores see positions; the cache is concatenated before the dot product as well, so a cached key is
attended to exactly like a fresh one; and dropout is applied to the output after `wo`, not to the
scores — the config's {{num:era_a.a260k.dropout}} is a dropout on the block's outputs, which is a
different experiment from dropping attention weights (chapter 11). The flag
`is_causal` is how the mask is asked for without building $M$ explicitly: PyTorch applies the same
upper-triangle rule inside the fused kernel. The code sets it only while there is no past cache and
the sequence is longer than one token; during cached generation a single query attends to everything
in the cache, which is causal by construction because the cache holds only the past.

The five steps of Figure 16-2 are written out by hand in `tests/test_attention.py`, as the reference
the fast path is tested against:

```python
scores = (q @ k.transpose(-1, -2)) / math.sqrt(attn.head_dim)
mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(mask, float("-inf"))
probs = torch.softmax(scores, dim=-1)
y = probs @ v
```

`torch.triu(..., diagonal=1)` is the upper triangle strictly above the diagonal — the cells that must
be blocked. Note what the reference function is for: it is the slow, explicit version of the five
steps, used as the oracle that the fused `scaled_dot_product_attention` path is checked against. A
project that only called the fused kernel would have no way to notice if it was passing the wrong
mask; a project that keeps the five-line version in a test can compare the two to $10^{-5}$. The same file contains the leak test quoted beside Figure 16-1: perturb the tail, assert
that the head of the sequence has not moved, and assert that the tail itself did move (otherwise the
perturbation was a no-op and the test proves nothing).

## The lab

From the TinyLLM checkout, run the attention tests and read the leak test's own output:

```
python -m pytest -q tests/test_attention.py
```

They should all pass; the exact count changes as the suite grows, so read the numbers in your own
output rather than this page. Then do the experiment of Figure 16-1 by hand in a Python prompt: build
the little model with a small config, run it twice on the same 24 ids with the last few changed, and
print `(out1 - out2).abs().max()` on the first positions and on the tail. On the head it should be
zero up to floating-point noise; on the tail it should be large. That difference — zero where the
mask allows nothing through, nonzero where it should — is the whole of what "causal" means in code.

## Three common misreadings

**Misreading 1 — "the mask is applied after the softmax".** It is applied to the scores, before: the
future cells are $-\\infty$, the softmax turns them into $0$ and renormalises the rest. Applying it
after the softmax would leave rows summing to less than one and silently shrink the output — a bug
that still trains, just worse, which is why the leak test compares outputs instead of inspecting the
mask.

**Misreading 2 — "attention weights explain the model".** A row of attention weights is an average —
a weighting of positions the model chose to mix — not a statement of why an output token was chosen.
The weights of one head are one of many parallel averages, and the model's output goes through
residual additions, MLPs and further layers after them. Reading a single head's weights as an
explanation is the classic mistake of interpretability; the book keeps them for what they are, a
mechanism. One practical corollary: a head's weights are not unique either — several different
weightings of the same value vectors can produce near-identical outputs, so a picture of attention
that looks tidy is not evidence of a rule the model follows.

**Misreading 3 — "the causal mask only matters while generating".** Training is where the mask bites:
a batch of $T$ positions trains all of them at once, and without the mask every position would be
predicting the next token from a table that has already seen it — the loss would drop and the
generated text would be nonsense. The leak test runs on the training-shaped forward pass, because
that is the path where a broken mask leaks.

### Self-check

1. Which position can `time` (the fourth word) see in Figure 16-1, and why can `a` not see it?
2. Why is the mask added to the scores instead of being applied to the softmax output?
3. What is the shape of the score grid for one head at a 512-token window, and how many heads share
   each key/value head in this model?
4. The leak test asserts two things: the head did not move, and the tail did. Why does it need the
   second assertion?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| width, heads, key/value heads | 64 / 8 / 4 | `configs/a260k.yaml` |
| head width, key/value width | {{num:a260k.params.head_dim}} / {{num:a260k.params.kv_dim}} | `configs/a260k.yaml`; chapter 7's ledger |
| window and score-grid size | {{num:era_a.a260k.block_size}} / 512 × 512 | `configs/a260k.yaml` |
| the five steps, as code | `_manual_attention` | `tests/test_attention.py` |
| the leak test | `test_causal_leakage` | `tests/test_attention.py` |
| causal path through SDPA | `is_causal` | `tinyllm/model.py` |
