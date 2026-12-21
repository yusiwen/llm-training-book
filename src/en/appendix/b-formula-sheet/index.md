<!--
status: draft
kind: demo
evidence: facts/handcalc.toml
-->

# Appendix B · Formula sheet and hand-calculation pages

## The question

What are the formulas this book uses, where is each one derived — and can a beginner check the
arithmetic with a pencil?

The book makes one argument in four bricks: conditional probability, the negative log of the
true token, an average over positions, and gradient descent. Every chapter after chapter 1 is a
choice about *which tokens the average runs over and over what data*, written in that same
language. This appendix is the index and the workbench for that argument. The formula sheet
collects the core expressions in one place, each row pointing at the chapter where the symbols
are defined and the argument is made. The hand-calculation pages then walk four tiny tables with
numbers small enough to check on a calculator: the single step of experiment E2, the label mask
of E6, the reward-model pair of chapter 32 and the DPO pair of chapter 34. Nothing here is a new
measurement. A formula is a pointer to its chapter; a worked page is a model of arithmetic a
chapter has already done, with the values recorded in `facts/handcalc.toml`.

## Intuition first

Picture a workshop wall. Each tool hangs in the order a job uses it, and beside every hook is a
card naming the chapter that shows how the tool was made. The wall is not a second workshop: you
do not learn to build a table from a wall of tools. It is where you go when you remember the
shape of a formula but not its symbols, or when you want to see the book's whole argument at a
glance. The chapter is the teacher; the card is the index.

Read the sheet in four groups. The first is the objective: a softmax turns scores into a row of
probabilities (chapter 3), the chain rule multiplies row entries along a sequence (chapter 3),
the negative log of the true token turns that product into a sum, and the average of those costs
is cross-entropy (chapter 4). Perplexity, bits per byte and the tokens-per-byte ratio are not new
quantities; they are the same loss read on different rulers (chapters 4 and 6). The second group
is the machinery: the gradient of the loss with respect to a logit is prediction minus label, the
step moves every parameter against its gradient (chapter 8), AdamW rescales that step with two
running averages and a weight decay (chapter 9), and the closed form for a parameter count tells
you the size of the model before you build it (chapters 7 and 19). The third group is what
happens inside the model and inside a masked window: attention's scaled softmax (chapter 16), the
RoPE rotation (chapter 17), and the SFT loss whose denominator counts only the response tokens
(chapter 28). The fourth group is post-training: Bradley–Terry turns a preference pair into a
logistic loss (chapter 32), the KL-regularised objective is reward minus a leash (chapter 33),
DPO replaces the reward with an implicit log-ratio (chapter 34), and GRPO replaces the critic
with a group mean and standard deviation (chapter 35). Two rows of accounting close the sheet:
the $6ND$ compute estimate (chapter 20) and the epochs division (chapters 24 and 27).

The worked pages belong beside the sheet for the same reason a recipe belongs beside a list of
ingredients. They are deliberately small: four words, five targets, two pairs of scores. Small
numbers make every step visible, and the arithmetic is chosen so that some answers are exact:
E6's probabilities are powers of two, so its two losses are whole multiples of $\ln 2$; the
reward-model and DPO pairs reuse a margin of $0.80$, so the same logistic value appears in two
chapters. None of the four pages trains anything. Each is a pencil check that the formula says
what the chapter claims it says.

## The formula

The sheet has one row per core formula. "Derived in" names the chapter where the symbols are
defined and the argument is made; the formula column is a reminder, not a replacement for that
chapter. Read every symbol in the third column before using a row.

| # | Formula | Symbols | Derived in |
|---|---|---|---|
| 1 | $p_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}$ | $z_i$ is the logit of entry $i$; $V$ is the vocabulary; $p_i$ is its probability | 3 |
| 2 | $p(w_1 \cdots w_T) = \prod_{t=1}^{T} p(w_t \mid w_{<t})$ | the probability of a sequence is the product of its conditional next-token probabilities | 3 |
| 3 | $\mathcal{L} = \frac{1}{N} \sum_{t=1}^{N} -\ln p(w_t \mid w_{<t})$ | $N$ is the number of scored targets; $w_t$ is the token that actually came next | 4 |
| 4 | $\text{ppl} = e^{\mathcal{L}}$ | perplexity is the loss exponentiated; the same number on a branching-factor axis | 4, 6 |
| 5 | $\text{bpb} = \frac{\mathcal{L}}{\ln 2} \cdot \frac{T}{B}$ | $T$ tokens over $B$ bytes of raw text; $T/B$ is the tokens-per-byte ratio | 6 |
| 6 | $\frac{\partial L}{\partial z_i} = p_i - y_i$, $\theta \leftarrow \theta - \eta \frac{\partial L}{\partial \theta}$ | $y$ is the one-hot label; $\eta$ is the learning rate; the update is plain descent | 8 |
| 7 | $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$, $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$ | $g_t$ is the batch gradient; $m$, $v$ are its running mean and squared mean | 9 |
| 8 | $\theta_t = \theta_{t-1} - \eta_t \left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda \theta_{t-1}\right)$ | $\hat m$, $\hat v$ are bias-corrected; $\lambda$ is weight decay | 9 |
| 9 | $N = L\left(2d^2 + 2 d d_{kv} + 3 d h + 2d\right) + d + V d$ | $L$ blocks of width $d$; $d_{kv}$ key/value width; $h$ MLP width; $V$ vocabulary; tied embedding | 7, 19 |
| 10 | $\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$ | $d_k$ is head width; $M$ is $0$ where $j \le i$ and $-\infty$ above; the scale keeps scores in range | 16 |
| 11 | $\begin{pmatrix} x' \\\\ y' \end{pmatrix} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\\\ \sin m\theta_i & \cos m\theta_i \end{pmatrix} \begin{pmatrix} x \\\\ y \end{pmatrix}$ | pair $i$ of a vector at position $m$; $\theta_i = 10000^{-2i/d}$; applied to $q$ and $k$ only | 17 |
| 12 | $\mathcal{L}\_{\text{SFT}} = \frac{\sum m\_t (-\ln p\_\theta(x\_t \mid x\_{<t}))}{\sum m\_t}$ | $m_t = 1$ if $t$ is in the response, else $0$; the denominator counts scored targets only | 28 |
| 13 | $L = -\ln\sigma(\Delta) = \ln(1 + e^{-\Delta})$, $\Delta = r(x,y_+) - r(x,y_-)$ | $\sigma(z) = 1/(1+e^{-z})$; $y_+$ chosen, $y_-$ rejected; $\frac{dL}{d\Delta} = \sigma(\Delta) - 1$ | 32 |
| 14 | $\max_\theta \mathbb{E}[r_\phi(x,y)] - \beta  \mathrm{KL}(\pi_\theta \Vert \pi_{\text{ref}})$ | $y$ sampled from $\pi_\theta$; $r_\phi$ is the frozen reward model; $\beta$ is the leash | 33 |
| 15 | $\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) e^{r(x,y)/\beta}$, $L_{\text{DPO}} = -\ln\sigma(\beta[\Delta_w - \Delta_l])$ | $\Delta_w = \ln\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)}$, similarly $\Delta_l$; $Z$ cancels for a pair | 34 |
| 16 | $A_i = \frac{r_i - \mathrm{mean}(r_1,\dots,r_G)}{\mathrm{std}(r_1,\dots,r_G)}$ | $G$ sampled answers for one prompt; $r_i$ is the checker's score; no learned critic | 35 |
| 17 | $C \approx 6 N D$ FLOPs, $\text{epochs} = \frac{\text{steps} \times \text{batch} \times \text{block}}{N_{\text{scored}}}$ | $N$ parameters, $D$ tokens seen; $N_{\text{scored}}$ is the masked token count | 20, 24, 27 |

Rows 3–5 are one number in three rulers. Take the A-260K pass on gpt4-clean: its loss is
{{num:cmp.a260k.val_loss}} nats per token, so its perplexity is
$e^{\mathcal{L}}$ = {{num:cmp.a260k.val_ppl}} and its validation bytes convert with
$T/B$ = {{num:splits.val.tpb}} tokens per byte. Dividing the loss by $\ln 2 =
{{num:metrics.ln2}}$ and multiplying by $T/B$ gives {{num:era_b.a260k_clean.val_bpb}} bits per
byte. Recompute it from the printed loss alone and you get
{{num:metrics.a260k.bpb_recomputed}}, one unit in the last place away: the report computes bpb
from the unrounded mean and rounds only for display. That small gap is the reason the formula
sheet keeps all three rulers side by side instead of quoting one and hiding the conversion.

Rows 6–8 are the training step. The logit gradient $p - y$ is bounded between $-1$ and $+1$, and
it is zero on a token the model already predicts perfectly; chapter 8's toy shows it once:
label `a` has $p = {{num:toy4.p_true}}$, so its gradient is $-{{num:toy4.grad.a}}$. The plain
step moves the parameter by $\eta$ times that gradient; AdamW replaces $\eta$ with a
per-parameter rescaled step, using $\beta_1 = {{num:era_a.a260k.beta1}}$,
$\beta_2 = {{num:era_a.a260k.beta2}}$ and weight decay
$\lambda = {{num:era_a.a260k.weight_decay}}$ in this project, and the global gradient norm is
capped at {{num:era_a.a260k.grad_clip}} before the update. The learning rate in
`configs/a260k.yaml` is {{num:era_a.a260k.lr}}, warmed up over the first
{{num:era_a.a260k.warmup_iters}} steps and decayed to a floor of
{{num:era_a.a260k.min_lr_ratio}} of the base value.

Row 9 is a closed form you can evaluate before building anything. For A-260K, $L = 5$,
$d = 64$, $d_{kv} = {{num:a260k.params.kv_dim}}$ (four KV heads of width
{{num:a260k.params.head_dim}}), $h = {{num:a260k.params.hidden_dim}}$ and
$V = {{num:era_a.tok512.vocab}}$ give the total {{num:a260k.params.total}}; one block carries
{{num:a260k.params.per_layer}} of it, of which the two norm gains contribute
{{num:a260k.params.norm_layer}}. Untie the embedding and the same widths give
{{num:a260k.params.untied}}.

Rows 10–11 are the inside-model pair. Attention's scale is $1/\sqrt{d_k}$, with head width
{{num:a260k.params.head_dim}} in A-260K, and the causal mask is added before the softmax so the
blocked entries become exactly zero and the row renormalises. RoPE rotates pairs of channels by
an angle that is a plain product of position and frequency; the four frequencies of chapter 17
are {{num:rope.freq0}}, {{num:rope.freq1}}, {{num:rope.freq2}} and {{num:rope.freq3}}, and a
query and key with the same pattern give dot products {{num:rope.dot_d0}} at distance zero,
{{num:rope.dot_d1}} at distance one and {{num:rope.dot_d2}} at distance two. The rotation has
no learned parameters: the parameter count of row 9 is unchanged.

Rows 12–16 are one shape in four settings. Cross-entropy prices a token; SFT prices the same
token but sums the counts only over response positions; Bradley–Terry prices a pair through
$-\ln \sigma(\Delta)$; DPO prices a pair through the same logistic of a log-ratio margin scaled
by $\beta$; GRPO prices a sampled answer through a clipped ratio weighted by its group-standardised
advantage. The KL term of row 14 is the leash on all three preference objectives: chapter 33
sets $\beta$ between reward and divergence, DPO writes the optimal policy as the reference
tilted by $e^{r/\beta}$ and renormalised, and GRPO keeps the same clip range and reference.
Chapter 27's epochs division is the accounting row: $N_{\text{scored}}$ for SFT is the sum of
response lengths, not the sum of all token positions, so the same step budget is a different
number of epochs when the mask changes.

## Where to look in TinyLLM

The sheet is checked in three different places, and it is worth saying which row belongs to
which kind of check.

| Formula row | Where it lives | What to read |
|---|---|---|
| 1, 2, 3, 12 | `tinyllm/model.py` | `cross_entropy` with `ignore_index=-1`; `Llama.forward` shifts logits against labels |
| 10 | `tinyllm/model.py` | `CausalSelfAttention.forward` builds `q`, `k`, `v` per head and passes the causal mask |
| 11 | `tinyllm/model.py` | `precompute_rope`, `apply_rope`; the tables are built once from position and frequency |
| 4, 5 | `tinyllm/evaluate.py` | `add_bpb` exponentiates loss for ppl and computes bpb from tokens, bytes and $\ln 2$ |
| 6, 7, 8 | `tinyllm/train.py`, `tinyllm/lr.py` | `build_optimizer`, `clip_grad_norm_` inside the step loop, `lr_at` for the schedule |
| 9 | `tinyllm/config.py`, `tests/test_model.py` | `count_parameters_formula`; tests compare it with the instantiated tensors |
| 13–16 | — (chapters 32–35) | definitions from the literature and the hand calculations below; no trainer in the package yet |
| 17 | chapters 20, 24, 27 | arithmetic over reports and manifests; no single function owns it |

Three kinds of evidence meet on this page. The objective rows are pinned by code and by tests:
`tests/test_model.py` asserts that the closed-form count equals the tensor sum for every shipped
config, and `tests/test_model.py::test_masked_labels_ignore_index` pins the masked mean against
a hand-computed cross-entropy. The metric rows are pinned by `tinyllm/evaluate.py`'s `add_bpb`,
which is a literal transcription of row 5. The preference rows are different: the package has no
reward model, no PPO, no DPO and no GRPO code, so their check is the literature citation in the
chapter plus the pencil arithmetic of this appendix. Saying which kind of check a row has is part
of reading it honestly: a formula tested against tensors is a stronger claim than a formula
checked on two pairs of made-up scores, even when both are right.

## The lab

Four hand-calculation pages follow. E2 and E6 have scripts in the book repository; the reward
model and DPO pages are pencil exercises built on `facts/handcalc.toml`. Every numbered value below is a marker in the facts file, so the page cannot drift from the recorded arithmetic. Run the
two scripts from the book repository root:

```
python3 experiments/E2_gradient_step.py
python3 experiments/E6_mask_loss.py
```

### E2 · one step on the four-word table

The table of chapter 3 has four words and a prefix-blind row $p = ({{num:toy4.p_once}},
{{num:toy4.p_upon}}, {{num:toy4.p_true}}, {{num:toy4.p_time}})$, summing to
{{num:toy4.row_sum}}. The true next token is `a`, so the label is one-hot: $y = 
({{num:toy4.y_once}}, {{num:toy4.y_upon}}, {{num:toy4.y_one}}, {{num:toy4.y_time}})$.
Subtract prediction from label and you have the gradient with respect to the four logits:
$p - y = (+{{num:toy4.grad.once}}, +{{num:toy4.grad.upon}}, -{{num:toy4.grad.a}},
+{{num:toy4.grad.time}})$. The loss before the step is $-\ln {{num:toy4.p_true}}$ =
{{num:toy4.loss_before}} nats, well below the uniform-table line
$\ln 4 = {{num:toy4.uniform_baseline}}$ nats.

Take one step with learning rate $0.5$. Every logit moves against its own gradient, which raises
the logit of `a` and lowers the three others; after the softmax the true token's probability is
{{num:toy4.p_true_after}} and the loss is {{num:toy4.loss_after}} nats. The tangent check is the
same arithmetic in the other direction: the slope of the loss along that direction at the start
is $-{{num:toy4.slope}}$, so a straight tangent would predict
{{num:toy4.tangent_pred}} at step $0.5$ — a little lower than the actual
{{num:toy4.loss_after}}, because the curve bends upward away from its tangent. The script prints
exactly these values:

```
table:  once 0.05  upon 0.50  a 0.30  time 0.15
gradient p - y:  +0.050  +0.500  -0.700  +0.150
after step (lr 0.5):  p(a) 0.300 -> 0.424
loss 1.204 -> 0.857
matches facts/handcalc.toml: p_true 0.30, p_true_after 0.424, loss 1.204 -> 0.857
```

### E6 · the mask toy

The SFT page uses five targets whose probabilities are powers of two: $1/2$, $1/2$ for the
prompt, then $1/4$, $1/8$, $1/16$ for the response. Their per-target negative logs are
{{num:e6.neglog.1}}, {{num:e6.neglog.2}}, {{num:e6.neglog.3}}, {{num:e6.neglog.4}} and
{{num:e6.neglog.5}} nats. Sum all five and divide by {{num:e6.targets.all}}: the all-tokens mean
is {{num:e6.all.nats}} nats, a perplexity of {{num:e6.all.ppl}}. Now set the two prompt labels to
$-1$: the sum loses the two $\ln 2$ terms and the denominator drops to
{{num:e6.targets.resp}}; the response-only mean rises to {{num:e6.resp.nats}} nats and its
perplexity is {{num:e6.resp.ppl}}. The ratio of the two means is {{num:e6.ratio}}. In exact
terms with $\ln 2 = {{num:metrics.ln2}}$ the all-tokens mean is $(11/5)\ln 2$ and the
response-only mean is $3\ln 2$.

The lesson is the denominator. Masking does not merely drop the prompt's two terms from the
numerator; it drops them from the count, so the average is taken over a different set of
positions. The response targets are the unlikely ones here, so removing the easier prompt makes
the reported loss go **up**, even though the model did not change at all. The script's output:

```
per-target -log p (nats): 0.693147  0.693147  1.386294  2.079442  2.772589
all tokens   : 5 targets  mean 1.524924 nats  ppl 4.594793
response only: 3 targets  mean 2.079442 nats  ppl 8.000000
labeled -1   : 2 prompt targets (excluded from both the sum and the count)
ratio response/all: 1.363636
exact: all = (11/5) ln 2, response = 3 ln 2 (ppl 8); matches facts/handcalc.toml e6.*
```

### The Bradley–Terry pair (chapter 32)

The reward-model page is two pairs in arbitrary reward units. For pair 1 the chosen score is
{{num:rm.pair1.chosen}} and the rejected score is {{num:rm.pair1.rejected}}, so the margin is
$\Delta = {{num:rm.pair1.margin}}$. Exponentiate the negative margin:
$e^{-0.80} = {{num:rm.pair1.exp}}$; add one to get the denominator
{{num:rm.pair1.denom}}; its logarithm is the loss {{num:rm.pair1.loss}} nats. The model's own
probability that the chosen response wins is the reciprocal,
$\sigma(\Delta) = {{num:rm.pair1.sigma}}$, and the gradient with respect to the margin is
$\sigma(\Delta) - 1 = {{num:rm.pair1.grad}}$, a push of {{num:rm.pair1.push}} on each score in
opposite directions.

For pair 2 the model ranks the pair the wrong way: chosen {{num:rm.pair2.chosen}}, rejected
{{num:rm.pair2.rejected}}, margin {{num:rm.pair2.margin}}. Now $e^{1.20} =
{{num:rm.pair2.exp}}$, the denominator is {{num:rm.pair2.denom}}, the loss is
{{num:rm.pair2.loss}} nats, $\sigma(\Delta) = {{num:rm.pair2.sigma}}$, and the gradient is
{{num:rm.pair2.grad}} — a push of {{num:rm.pair2.push}}. Average the two losses and you get
{{num:rm.mean.loss}} nats. At margin zero the loss is the coin-flip value
$\ln 2 = {{num:rm.tie.loss}}$; at margin $2.0$ it has fallen to {{num:rm.margin2.loss}}. Notice
that adding the same constant to both scores leaves the margin, the loss and the gradient
unchanged: only differences are constrained.

### The DPO pair (chapter 34)

Start with the identity. Let $\beta = {{num:dpo.beta}}$, the three reference probabilities be
$({{num:dpo.id.pref1}}, {{num:dpo.id.pref2}}, {{num:dpo.id.pref3}})$ and the rewards be
$({{num:dpo.id.r1}}, {{num:dpo.id.r2}}, {{num:dpo.id.r3}})$. Multiplying each reference
probability by $e^{r/\beta}$ gives weights {{num:dpo.id.w1}}, {{num:dpo.id.w2}} and
{{num:dpo.id.w3}}; their sum is $Z = {{num:dpo.id.z}}$, so $\ln Z = {{num:dpo.id.lnz}}$ and
$\beta \ln Z = {{num:dpo.id.const}}$. Divide by $Z$ and the optimal policy is
$({{num:dpo.id.opt1}}, {{num:dpo.id.opt2}}, {{num:dpo.id.opt3}})$. Inverting,
$\beta \ln(\pi^*/\pi_{\text{ref}})$ gives the three log-ratios {{num:dpo.id.lr1}},
{{num:dpo.id.lr2}} and {{num:dpo.id.lr3}}; add $\beta \ln Z$ and the rewards come back as
{{num:dpo.id.r1}}, {{num:dpo.id.r2}} and {{num:dpo.id.r3}}. For the pair (response 1, response 3)
the log-ratio gap is {{num:dpo.id.lrdiff}}, so the implicit margin is
{{num:dpo.id.margin}} — exactly the reward difference {{num:dpo.id.rdiff}}. The constant
$\beta \ln Z$ cancels in a pair.

Now follow one pair as the policy moves. At initialisation the policy equals the reference, so
both log-ratios are zero, the gap is zero, the margin is zero, $\sigma = {{num:dpo.init.sigma}}$,
the loss is {{num:dpo.init.loss}} nats and the gradient is {{num:dpo.init.grad}}, a push of
{{num:dpo.init.push}} on each log-ratio. After a little training, with chosen log-ratio
{{num:dpo.mid.lrw}} and rejected log-ratio {{num:dpo.mid.lrl}}, the gap is {{num:dpo.mid.delta}},
the margin {{num:dpo.mid.margin}}, $\sigma = {{num:dpo.mid.sigma}}$, the loss
{{num:dpo.mid.loss}} and the push {{num:dpo.mid.push}}. At the optimal policy of the identity
toy the log-ratios are {{num:dpo.moved.lrw}} and {{num:dpo.moved.lrl}}: gap {{num:dpo.moved.delta}},
margin {{num:dpo.moved.margin}}, $\sigma = {{num:dpo.moved.sigma}}$, loss
{{num:dpo.moved.loss}}, push {{num:dpo.moved.push}} — the same loss as chapter 32's right-way
pair, because both paths price a margin of $0.80$ with the same logistic function.

The coefficient $\beta$ sets how much a log-ratio gap is worth. Hold the gap at
{{num:dpo.moved.delta}} and sweep: at $\beta = {{num:dpo.beta.low}}$ the margin is
{{num:dpo.sweep.b01.margin}}, $\sigma = {{num:dpo.sweep.b01.sigma}}$, loss
{{num:dpo.sweep.b01.loss}}; at $\beta = {{num:dpo.beta.mid}}$ the margin is
{{num:dpo.sweep.b025.margin}}, $\sigma = {{num:dpo.sweep.b025.sigma}}$, loss
{{num:dpo.sweep.b025.loss}}; at $\beta = {{num:dpo.beta.high}}$ the margin is
{{num:dpo.sweep.b10.margin}}, $\sigma = {{num:dpo.sweep.b10.sigma}}$, loss
{{num:dpo.sweep.b10.loss}}. Three habits carry you through any page of this kind: check the
units, check what the denominator counts, and check which direction the gradient pushes.

## Three common misreadings

**"The formula sheet is a second derivation."** It is an index. A row strips a formula down to
its symbols and names the chapter that explains why the symbols are there; the chapter's
argument, its worked example and its caveats do not fit in a cell. If a row and its chapter ever
disagree, the chapter is right and the sheet has a bug.

**"A hand calculation is a toy, so it says nothing about a real run."** A hand calculation is a
check on the arithmetic, not a forecast of a training result. E2's three-decimal trajectory
({{num:toy4.p_true}} to {{num:toy4.p_true_after}}, loss {{num:toy4.loss_before}} to
{{num:toy4.loss_after}}) is repeated exactly by its script, and E6's two means are exact
multiples of $\ln 2$; those exact answers tell you the formulas were implemented as written. The
real runs are checked separately: chapter 4's recombination lands at {{num:e1.a260k.recombined}}
against the reported {{num:cmp.a260k.val_loss}}, and chapter 6's bpb recomputation lands one unit
in the last place from the report. Do not ask a made-up pair for a prediction; ask it whether
your subtraction was right.

**"Perplexity, bits per byte, epochs and compute are independent measurements."** They are
conversions and divisions on one loss or one token count. Perplexity is $e^{\mathcal{L}}$; bpb is
$\mathcal{L}/\ln 2$ times tokens per byte; epochs is tokens seen divided by the tokens in the
split that the mask scores; $6ND$ is an estimate of the FLOPs of a forward-backward pass. None
of them adds information about the model that the loss and the counts did not already carry.
That is why comparing bpb across two tokenizers requires the same validation bytes, why an SFT
loss cannot be compared with a pretraining loss, and why a compute estimate is not a measurement
of wall-clock time.

### Self-check

1. Which formula turns a product of token probabilities into a sum, and in which chapter is it
   derived?
2. Write bits per byte from a loss and a tokens-per-byte ratio. Why can the A-260K loss
   {{num:cmp.a260k.val_loss}} not be converted to bpb with C-11M's tokens-per-byte ratio?
3. In E6, why does the mean loss rise from {{num:e6.all.nats}} to {{num:e6.resp.nats}} when
   the two prompt targets are masked?
4. For the wrong-way reward-model pair, compute the margin, the loss and the gradient; which
   score is moved up and which down?
5. At DPO initialisation the loss is {{num:dpo.init.loss}} and the gradient is
   {{num:dpo.init.grad}}. Why does $\beta \ln Z$ not appear in the pair loss?

## Evidence used in this appendix

| Quantity | Value | Source |
|---|---|---|
| formula-sheet rows / worked pages | 17 / 4 | this appendix |
| E2 loss before the step | {{num:toy4.loss_before}} | `facts/handcalc.toml` (`toy4.loss_before`); chapter 3 |
| E2 loss after one step | {{num:toy4.loss_after}} | `facts/handcalc.toml` (`toy4.loss_after`); chapter 8; E2 |
| E6 all-tokens mean / response-only mean | {{num:e6.all.nats}} / {{num:e6.resp.nats}} | `facts/handcalc.toml` (`e6.all.nats`, `e6.resp.nats`); chapter 28; E6 |
| RM pair 1 loss / pair 2 loss | {{num:rm.pair1.loss}} / {{num:rm.pair2.loss}} | `facts/handcalc.toml`; chapter 32 |
| DPO margin / loss at that margin | {{num:dpo.moved.margin}} / {{num:dpo.moved.loss}} | `facts/handcalc.toml`; chapter 34 |
| A-260K parameters (closed form) | {{num:a260k.params.total}} | `facts/handcalc.toml`; chapters 7 and 19 |
