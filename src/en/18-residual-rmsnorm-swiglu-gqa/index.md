<!--
status: draft
kind: demo
evidence: tinyllm/model.py; tests/test_norm.py; tests/test_cache.py
-->

# 18 · Residual, RMSNorm, SwiGLU, GQA

## The question

Attention and RoPE give a block the part that mixes positions. What is everything else in the block —
and why does a stack of five identical copies learn anything at all?

## Intuition first

Four pieces stand around the attention of chapter 16: the residual addition that the block is built
on, the normalisation it starts with, the MLP it feeds, and the sharing rule in its keys and values.
Figure 18-1 draws the skeleton around them.

<figure>
{{#include ../../../figures/18-1-why-depth-trains-at-all.en.svg}}
</figure>

Figure 18-1 · One block: every sublayer reads the residual stream after a normalisation and adds its result back to the line

Read the figure as a single wire with two loops hanging off it. That wire is the **residual stream**:
the token's vector, entering at the left, passing through every block and out to the final
normalisation and the logits. Each block does not replace the vector; it computes a change —
`x = x + attention(norm(x))`, then `x = x + mlp(norm(x))` — and adds the change back. That single
choice is why a five-block stack trains at all. Deeper stacks train for the same reason. Without an addition to fall back on, the output of a
block is some arbitrary nonlinear function of its input, and a gradient has to thread through all of
it; with the addition, there is always a path that is the identity, so the signal and the gradient
can travel the whole depth untouched and each sublayer only has to learn a *correction* on top of
what is already there. Chapter 9's training step works because of this line; without it, the first
few blocks of a deep stack would stop helping.

Putting the **normalisations** on the branches rather than on the wire is the other half of the
design, usually called pre-norm. In a post-norm block the normalisation would sit on the stream after
each addition, which means every block rescales what the block before it produced; in pre-norm the
stream is only ever added to, and its scale drifts upward with depth — which is why there is one
final RMSNorm between the last block and the logits, to bring the accumulated sum back to a scale
the head can read. You can see that structure in Figure 18-1: the wire is untouched until the very
end, and the normalisations are all inside branches except the last one. A block adds `attention(norm(x))`, not `norm(x + attention(x))`:
the stream itself is never squashed, and every sublayer sees a vector with a controlled scale. The
normalisation is **RMSNorm**: divide the vector by the root of the mean of its squares (plus a small
epsilon), then multiply by a learned gain vector. There is no mean subtraction and no bias — the
LayerNorm recipe would subtract the mean and add a shift, and dropping both turns out to work while
saving the bookkeeping. A vector of width 64 has one gain per channel: two gains per block, 128
numbers per block (chapter 7's ledger).

The **MLP** is a SwiGLU: two up-projections side by side, one passed through a smooth gate and
multiplied with the other, then a down-projection back to width 64,

```text
down( silu(gate(x)) * up(x) )
```

Why the hidden width is $8d/3$: a SwiGLU has three matrices where a plain two-layer MLP has two, so
to keep roughly the same parameter budget the hidden layer is made two-thirds as wide (three times
two-thirds is two). The rule in the code — $8d/3$, rounded to a multiple of `multiple_of` — is that
parity argument made concrete. It is also why the MLP stays the largest term in chapter 7's ledger
even after the cut: three matrices of $64 \times {{num:a260k.params.hidden_dim}}$ still hold twice
what the two attention matrices of query and output hold.

The gate is what makes it more than a two-layer perceptron: one path can switch the other on and
off, per channel. The price is a third matrix — three of shape 64 by 172 instead of two wider ones —
which is why chapter 7 found the MLP to be {{num:a260k.params.share_mlp}}% of the model's parameters
and the hidden width to be {{num:a260k.params.hidden_dim}} rather than a round 64 or 128 ($8d/3$
rounded to a multiple of four).

The sharing rule is **grouped-query attention**, and Figure 18-2 shows it for this model: eight
query heads, four key/value heads, each key/value head serving a pair of query heads.

<figure>
{{#include ../../../figures/18-2-gqa-and-the-kv-cache.en.svg}}
</figure>

Figure 18-2 · Eight query heads in pairs sharing four key/value heads, and what that makes the key/value cache cost

The code's side of the sharing is a single keyword: SDPA's `enable_gqa=` (torch 2.5 and newer), which
broadcasts the four key/value heads over the eight query heads. The 2024 code did the same broadcast
by hand with `repeat_interleave`; a refactor of 2025-10-21 replaced it, and `tests/test_attention.py`
checks the built-in against a manual attention, which is what makes the two paths interchangeable.

Seen from the parameter ledger, GQA halves the key and value matrices: their width is
{{num:a260k.params.kv_dim}} (four heads of {{num:a260k.params.head_dim}}) instead of 64, so `k` and
`v` between them hold {{num:a260k.params.kv}} numbers where `q` and `o` hold {{num:a260k.params.qo}}.
Seen from inference, the same choice has a second effect, and it is the panel on the right of the
figure: the keys and values are the tensors you keep from earlier positions while generating, and
they get smaller by exactly the same factor.

What a cache costs, counted the way chapter 7 counted parameters. Per token and per layer the cache
holds a key and a value for each of the four key/value heads of width {{num:a260k.params.head_dim}}:
{{num:a260k.kv.elems_layer}} numbers.
Over five layers that is {{num:a260k.kv.elems_token}} numbers per token, or
{{num:a260k.kv.bytes_token_fp32}} bytes in fp32. A full {{num:era_a.a260k.block_size}}-token window
is {{num:a260k.kv.elems_window}} numbers — {{num:a260k.kv.bytes_window_fp32}} bytes in fp32 and
{{num:a260k.kv.bytes_window_bf16}} in bf16. Put next to the model's 260,032 parameters, the cache at
full window is a bit more than half as many numbers as the whole model has: small here, and yet the
one quantity that grows with the window and the number of layers, which is why chapter 22 is about
memory as much as about milliseconds.

Figure 18-3 is the fork the cache sits on. In **training**, a forward pass sees all positions of the
window at once — one matrix of queries against one matrix of keys under the causal mask of chapter
16, every position scored in parallel. In **inference**, one new token arrives at a time; it writes
one new key and one new value per layer, they are appended to the cache, and the single query against
the whole cached keys produces the next token. Same weights, same arithmetic, two very different
shapes of work.

<figure>
{{#include ../../../figures/18-3-the-training-inference-fork.en.svg}}
</figure>

Figure 18-3 · Training scores every position of a window at once; inference appends one token and grows the cache by a column

## The formula

Four lines, one per piece. The residual update is

$$ x \\leftarrow x + F\\!\\left(\\mathrm{Norm}(x)\\right) $$

and its importance is in the derivative: $\\partial(x + F)/\\partial x = I + \\partial F/\\partial x$ — an
identity term that survives every layer, so the product of the blocks' derivatives cannot collapse to
zero merely because a block's own map does. RMSNorm is

$$ \\mathrm{RMSNorm}(x) = \\frac{x}{\\sqrt{\\tfrac{1}{d}\\sum_{i=1}^{d} x_i^2 + \\epsilon}} \\odot g $$

with one gain $g_i$ per channel and $\\epsilon = {{num:era_a.a260k.rmsnorm_eps}}$ inside the square
root (so a zero vector stays zero instead of dividing by zero). The MLP is

$$ \\mathrm{FFN}(x) = W_{\\text{down}}\\big(\\mathrm{SiLU}(W_{\\text{gate}} x) \\odot W_{\\text{up}} x\\big) $$

and the cache is one multiplication to size:

$$ \\text{bytes per token} = 2 \\cdot L \\cdot n_{kv} \\cdot d_k \\cdot \\text{bytes per number} = 2 \\cdot 5 \\cdot 4 \\cdot 8 \\cdot 4 = {{num:a260k.kv.bytes_token_fp32}} $$

where the two is for the key and the value, $L$ is the layer count, and the rest is the shape the
GQA choice gave the cache. Change any single factor — more layers, more kept heads, a longer window
— and the product moves in a straight line.

## Where to look in TinyLLM

`RMSNorm` in `tinyllm/model.py` is four lines of arithmetic and one line of care:

```python
xf = x.float()
var = xf.pow(2).mean(dim=-1, keepdim=True)
xn = xf * torch.rsqrt(var + self.eps)
return (xn * self.weight.float()).to(x.dtype)
```

The cast to float32 is why the same code is safe under bf16 autocast: the mean and the reciprocal
square root are taken in the wider format and the result is cast back. `SwiGLU`'s `forward` is one
line — `return self.down(F.silu(self.gate(x)) * self.up(x))` — and `Block.forward` is the residual
stream in three lines:

```python
h, kv = self.attn(self.norm1(x), cos, sin, past_kv=past_kv)
x = x + h
x = x + self.mlp(self.norm2(x))
return x, kv
```

Note what the block returns: the new `x` (the stream, with both additions) and the `kv` pair of its
attention. `Llama.forward` threads the list of `kv` pairs through the blocks: with `use_cache=True` it
collects them into `present`, and a later call passes them back as `past_kv`, which the attention of
chapter 16 concatenates onto its fresh keys and values.

`tests/test_norm.py` checks RMSNorm against a hand-written reference, checks that a zero-gain-free
weight of ones gives an output with unit root-mean-square, and checks that eps keeps a zero vector at
zero. `tests/test_cache.py` is the training/inference fork turned into assertions: for a small
config, generation with a cache must give exactly the same token ids as generation without one (for
several seeds and both sampling and greedy decoding), the cache tensor's length must grow by one per
token, and a sequence past `max_seq_len` must raise `ValueError`. The line that carries the fork's
promise is one assertion: `assert torch.equal(a, b)` — if the two paths ever disagree, the cache is
wrong, not the model. Note what the test does not check: it does not compare cache sizes or
timings, because those are performance properties, not correctness ones — a cached path that is
slower than recomputation would still be right. Chapter 22 is where the timings live.

## The lab

From the TinyLLM checkout:

```
python -m pytest -q tests/test_norm.py tests/test_cache.py
python -c "print(2*5*4*8, 2*5*4*8*4, 2*5*4*8*4*512)"
```

The first runs the checks above; the second prints `320 1280 655360`, which are the numbers of Figure
18-2's panel in the order they were derived: numbers per token, fp32 bytes per token, fp32 bytes for
the full window. Change the layer count or the number of key/value heads and the printout follows;
that is the point of doing the count by hand rather than trusting a table in a paper.

## Three common misreadings

**Misreading 1 — "RMSNorm is just LayerNorm with a shorter name".** LayerNorm subtracts the mean of
each row and adds a bias vector; RMSNorm does neither, dividing only by the root-mean-square and
multiplying by a gain. The difference is measurable (the two produce different outputs on the same
vector) and worth remembering when reading a paper's ablation: switching between them changes the
model even when the parameter count barely moves.

**Misreading 2 — "GQA is only about saving parameters".** It saves parameters, and it saves the key
and value cache at inference by the same factor — the two savings in Figure 18-2 are the same choice
seen from training and from serving. It is a trade rather than a free lunch: fewer key/value heads
means fewer independent ways to represent "what to offer" per position, which is why a model that has
four of them is an experiment to check against eight, not an obvious improvement.

**Misreading 3 — "training uses the KV cache too".** Training runs the full window and relies on the
causal mask; no cache is kept, and the fork of Figure 18-3 is about which of the two shapes a
computation has. The cache is an inference-time structure — the tensor that makes the second
generation step cost a single query instead of a whole window — and `test_cache.py` proves only that
using it does not change the answer.

### Self-check

1. Why does the residual addition make a deep stack trainable? Refer to the derivative in the
   formula section.
2. In RMSNorm, what would subtracting the row mean do — and what does the epsilon inside the square
   root protect against?
3. Write the per-token cache size for A-260K from the formula, then change the number of key/value
   heads to eight and say which factor moved.
4. Which of the two panels of Figure 18-3 does `Llama.forward(..., use_cache=True)` belong to, and
   what does the test compare to prove it is harmless?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| width, layers, heads, kv heads | 64 / 5 / 8 / 4 | `configs/a260k.yaml` |
| head width, kv width | {{num:a260k.params.head_dim}} / {{num:a260k.params.kv_dim}} | `configs/a260k.yaml` |
| MLP hidden width, share | {{num:a260k.params.hidden_dim}} / {{num:a260k.params.share_mlp}}% | `configs/a260k.yaml`; chapter 7 |
| eps of RMSNorm | {{num:era_a.a260k.rmsnorm_eps}} | `configs/a260k.yaml` |
| cache: numbers per layer, per token, per window | {{num:a260k.kv.elems_layer}} / {{num:a260k.kv.elems_token}} / {{num:a260k.kv.elems_window}} | this chapter's hand count |
| cache: fp32 bytes per token, per window; bf16 per window | {{num:a260k.kv.bytes_token_fp32}} / {{num:a260k.kv.bytes_window_fp32}} / {{num:a260k.kv.bytes_window_bf16}} | this chapter's hand count |
| the norm and cache tests | `test_rmsnorm_*`, `test_kv_cache_*` | `tests/test_norm.py`, `tests/test_cache.py` |
| window | {{num:era_a.a260k.block_size}} | `configs/a260k.yaml` |
