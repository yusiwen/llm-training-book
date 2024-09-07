<!--
status: draft
kind: demo
evidence: tests/test_rope.py; tinyllm/model.py
-->

# 17 · RoPE: relative position

## The question

Attention compares a query with a key by a dot product. How does that comparison know how far apart
the two positions are — and why does the answer depend only on the distance?

## Intuition first

Chapter 16's attention has a hole in it: a dot product does not care about order. Feed it the same
multiset of vectors in any order and every score comes out the same, so "the dog bit the man" and
"the man bit the dog" would be the same sequence of tables to a model that has no position
information at all. Something has to put position into the query and the key before they are
compared.

The project's choice is **RoPE**, rotary position embedding, and it does the least invasive thing
possible: instead of adding a position vector to the input, it *rotates* the channels of each query
and key, in pairs, by an angle that grows with the position. Pair $i$ of a head of width $d$ is
rotated by $m \\theta_i$, where $m$ is the position, $\\theta = {{num:era_a.a260k.rope_theta}}$ is
the base, and the frequencies are $\\theta_i = \\theta^{-2i/d}$. With this project's head width of
{{num:a260k.params.head_dim}}, that is four pairs with frequencies {{num:rope.freq0}},
{{num:rope.freq1}}, {{num:rope.freq2}} and {{num:rope.freq3}} — one that turns fast and three that
turn more and more slowly.

To picture it: a head's eight channels are four independent dials, and at each position every dial is turned by its own angle. Per step, the fastest dial turns one radian and the slowest a thousandth. A query at position five and a key at position three have been turned by angles whose difference is exactly two steps' worth on each dial, and the score they produce sees only that difference.

Two consequences follow, and both are visible in Figure 17-1. First, rotation preserves length: a
rotated query has the same norm as the original, so RoPE adds no scale for the softmax to absorb.
Second — the point of the whole design — the dot product of a rotated query at position $m$ and a
rotated key at position $n$ depends only on the difference $m - n$:

<figure>
{{#include ../../../figures/17-1-rope-depends-only-on-m-minus-n.en.svg}}
</figure>

Figure 17-1 · RoPE rotates query and key by position; the angle between them is (m − n)·θ, so the dot product depends only on the distance

Seen from the other side, RoPE is what chapter 16's masked average needs to become a language
model: the softmax row is a weighted average of values, and without a positional term every
permutation of the same tokens produces the same rows. Adding a learned position vector to the
embedding would also fix the permutation problem, and was the earlier recipe; rotation is chosen
because it puts the position into the *score* rather than into the content, and the score is where
the model compares two positions anyway. A by-product is that there are no position parameters to
train or to cap at the window length: the angle is a formula.

The figure's right-hand panel is a hand calculation anyone can check: take a query and a key both
equal to the pattern $(1,1,1,1,0,0,0,0)$ — one unit in the first half of each pair, zero in the
second — and rotate both. Each pair becomes a unit vector at angle $m\\theta_i$ and $n\\theta_i$; the
contribution of pair $i$ to the dot product is $\\cos((m-n)\\theta_i)$, and the dot product is the sum
of four cosines: {{num:rope.dot_d0}} at distance zero, {{num:rope.dot_d1}} one position apart,
{{num:rope.dot_d2}} two apart. Compute it at $(m, n) = (1, 0)$, at $(2, 1)$ or at $(5, 4)$ and the
answer is the same {{num:rope.dot_d1}} every time; that is the relative property, not a numerical
coincidence.

The four frequencies are a geometric ladder: each is the previous one divided by about ten
({{num:rope.freq0}} → {{num:rope.freq1}} → {{num:rope.freq2}} → {{num:rope.freq3}}), which is what
$\theta^{-2i/d}$ gives when $\theta = 10000$ and $d = 8$: exponents 0, one quarter, one half, three
quarters. Only the ratio matters for the relative property; the base $\theta$ sets the scale of the
ladder and is a hyperparameter of the architecture, recorded in every config exactly because
changing it changes what "nearby" means.

Why the slow and fast pairs together? A fast pair ($\\theta_i = {{num:rope.freq0}}$, one radian per
position) wraps around many times inside a {{num:era_a.a260k.block_size}}-token window and therefore
tells nearby positions apart; a slow pair ($\\theta_i = {{num:rope.freq3}}$) barely turns a fraction
of a radian across the whole window and therefore encodes "how far along are we" at a coarse scale.
Using several frequencies at once gives the dot product both a fine and a coarse ruler for the
distance — the same idea as writing a number in several digits rather than one.

## The formula

For a pair $(x, y)$ of channels in a vector at position $m$, the rotation is the two-dimensional
rotation matrix applied to the pair:

$$ \\begin{pmatrix} x' \\\\ y' \\end{pmatrix} = \\begin{pmatrix} \\cos m\\theta_i & -\\sin m\\theta_i \\\\ \\sin m\\theta_i & \\cos m\\theta_i \\end{pmatrix} \\begin{pmatrix} x \\\\ y \\end{pmatrix} $$

Rotations compose: applying $R_m$ to a query and $R_n$ to a key, then taking the dot product, is the
same as leaving the query alone and rotating the key by $R_{n-m}$,

$$ \\left\\langle R_m q,\\ R_n k \\right\\rangle = \\left\\langle q,\\ R_{n-m} k \\right\\rangle $$

which is a one-line proof that the score depends only on $n - m$. Written per pair: with
$q = (a, b)$ and $k = (c, d)$ the dot product is $(ac + bd)\\cos((n-m)\\theta_i) + \\text{a sine term}$
— still a function of the gap alone. No parameters are added anywhere: $\\theta$ is a constant, the
table of cosines and sines is computed once from the position index, and the model's parameter count
of chapter 7 is unchanged.

The sine term that the per-pair expansion hides is not decoration: for a pair, the dot product
becomes $(ac + bd)\cos((n-m)\theta_i) + (ad - bc)\sin((n-m)\theta_i)$, where $(a,b)$ is the
rotated query pair and $(c,d)$ the key pair. The cosine term compares the pairs as they are; the
sine term compares them crosswise, which is what lets a rotation encode a *direction* of distance as
well as a magnitude. A model with only the cosine term would see "one apart" and "one apart the
other way" as identical, which is wrong for text: what comes before is not what comes after.

Two caveats belong beside the formula. First, RoPE applies to queries and keys only, never to
values: rotating a value would rotate the output vector itself, and nothing asks for that. Second,
the code in this project builds its cosine and sine tables up to `max_seq_len` (512 here): the
rotation formula has no built-in "end", but the table does, and a sequence longer than the table is
an index error rather than a graceful extrapolation. Chapter 21's discussions of longer windows
start from that table.

## Where to look in TinyLLM

`tinyllm/model.py` has the whole mechanism in two small functions. `precompute_rope` builds the
tables right after the model is constructed:

```python
exponent = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim
inv_freq = 1.0 / (theta**exponent)
positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
freqs = torch.outer(positions, inv_freq)
return freqs.cos().to(dtype), freqs.sin().to(dtype)
```

Four lines: the exponents $2i/d$ as a range, the inverse frequencies, the outer product of position
and frequency (the angle table), and its cosine and sine. Note that the angle for position $m$ and
pair $i$ is a plain product — no learned parameters, nothing to train. `apply_rope` then rotates a
head tensor, pairing the first half of the channel vector with the second half:

```python
half = x.shape[-1] // 2
x1, x2 = x[..., :half], x[..., half:]
c = cos[None, None, :, :].to(dtype=x.dtype)
s = sin[None, None, :, :].to(dtype=x.dtype)
return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
```

That is the rotation matrix of the formula section, written for a whole batch and all heads at once.
Chapter 16's `forward` calls it on `q` and `k` before `scaled_dot_product_attention`: the order is
the whole mechanism.

The table is built once per device and cached on the model, and the forward pass slices it:

```python
    def _rope(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if device not in self._rope_cache:
            self._rope_cache[device] = precompute_rope(
                self.cfg.max_seq_len, self.cfg.head_dim, self.cfg.rope_theta, device=device
            )
        return self._rope_cache[device]
```

and then `cos = cos_full[past_len : past_len + t]`, the same for `sin`, where `past_len` is how many
positions are already in the cache. That slice is why cached generation works at all: the token that
arrives at generation step $k$ gets the rotation of position $k$, not of position zero. Just before
that, `forward` refuses `past_len + t > max_seq_len` with a `ValueError` — the window limit enforced
in code, not in prose.

`tests/test_rope.py` is the specification, in three tests: position 0 is the identity rotation and
the tables stay within [−1, 1]; the relative property holds (shift both sequences by four positions
and the logits of the shifted sub-block are the same); and the norm of every vector is preserved.
The middle test is the one that matters here: it is the relative property expressed as a
comparison of matrices, with a tolerance of $10^{-5}$. Notice how it is written: it does not check a
single dot product but shifts the whole sequence by four positions and compares the shifted block of
the logits to the unshifted one. Tests that check an invariant on a block of outputs are harder to
fool than tests that check one formula.

## The lab

From the TinyLLM checkout, the tests first:

```
python -m pytest -q tests/test_rope.py
```

then the Figure 17-1 calculation in one line:

```
python -c "import torch; from tinyllm.model import precompute_rope, apply_rope; cos, sin = precompute_rope(8, 8); pat = torch.tensor([1.,1.,1.,1.,0.,0.,0.,0.]); q = pat.expand(1,1,8,8).clone(); qr = apply_rope(q, cos, sin); print([round(float((qr[0,0,m]*qr[0,0,n]).sum()), 3) for m,n in ((1,0),(2,1),(5,4),(3,3))])"
```

It prints `[3.535, 3.535, 3.535, 4.0]`: the same {{num:rope.dot_d1}} at every pair of positions
one apart, and {{num:rope.dot_d0}} when the two positions are the same. Change `theta` to a different
base and the numbers move; change the positions and they do not, as long as the distance is the
same. One anchor is worth remembering: at distance zero the two rotations cancel and the dot product
must be the plain one — for the pattern above, the squared norm {{num:rope.dot_d0}}. If a change to
the code ever makes the same-position value anything other than that, the table is wrong before any
training happens.

## Three common misreadings

**Misreading 1 — "RoPE adds a position vector to the embedding".** That is the older recipe
(absolute learned or sinusoidal embeddings added to the input); RoPE adds nothing and learns
nothing. It rotates the query and key channels, in pairs, with an angle computed from the position.
The evidence is in the parameter count: chapter 7's arithmetic is unchanged by RoPE being there, and
`precompute_rope` has no `nn.Parameter` in sight.

**Misreading 2 — "the dots at distance one are the same because the vectors are the same".** They
are the same because the rotations compose: the angle *between* the rotated query and the rotated key
depends only on the difference of the positions, whatever the absolute positions are. That is why
the same code gives the same score for a distance of one at position 0→1 and at position 4→5 — the
quantities that survive the rotation are the norms and the relative angle.

**Misreading 3 — "RoPE removes the context-window limit".** The formula has no upper limit in it,
but the implementation does: `precompute_rope` is called with `max_seq_len` and builds a table with
that many rows. A {{num:era_a.a260k.block_size}}-token window is what this model's table covers;
running further is an index error (or, in projects that extend the table, an extrapolation question
that needs its own measurement). The relative property is what makes that extension question
interesting in the first place.

### Self-check

1. With four pairs and the base {{num:era_a.a260k.rope_theta}}, which pair turns fastest and which
   slowest?
2. Why is the dot product of rotated query and key a function of $m - n$ only? Give the one-line
   reason.
3. What happens to the norm of a query vector when RoPE is applied, and why does the project's test
   check that?
4. The code builds its tables up to `max_seq_len`. What would it take to support a longer window?
5. Why does `forward` slice the cosine table at `past_len` rather than at zero during cached
   generation?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| base θ | {{num:era_a.a260k.rope_theta}} | `configs/a260k.yaml` |
| head width | {{num:a260k.params.head_dim}} | `configs/a260k.yaml` |
| four paired frequencies | {{num:rope.freq0}}, {{num:rope.freq1}}, {{num:rope.freq2}}, {{num:rope.freq3}} | `tinyllm/model.py` (`precompute_rope`) |
| hand-computed dot: same, one apart, two apart | {{num:rope.dot_d0}} / {{num:rope.dot_d1}} / {{num:rope.dot_d2}} | this chapter's hand calculation |
| the relative test, the norm test | `test_rope_relative_property`, `test_rope_preserves_norm` | `tests/test_rope.py` |
| window the table is built for | {{num:era_a.a260k.block_size}} | `configs/a260k.yaml` |
