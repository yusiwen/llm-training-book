<!--
status: draft
kind: demo
evidence: experiments/E2_gradient_step.py; facts/experiments/E2.md; facts/handcalc.toml
-->

# 8 · Gradient descent

## The question

The loss is a number. What tells a model which way to move its numbers so that the loss goes down?

## Intuition first

Take the four-word table of chapter 3 and do what a training loop does, once, by hand. The row is
p = ({{num:toy4.p_once}}, {{num:toy4.p_upon}}, {{num:toy4.p_true}}, {{num:toy4.p_time}}) over
`once`, `upon`, `a`, `time`; the true next token is `a`, so the label is the one-hot vector y =
({{num:toy4.y_once}}, {{num:toy4.y_upon}}, {{num:toy4.y_one}}, {{num:toy4.y_time}}). Subtract them:
p − y = (+{{num:toy4.grad.once}}, +{{num:toy4.grad.upon}}, −{{num:toy4.grad.a}}, +{{num:toy4.grad.time}})
(Figure 8-2). That vector is the gradient of the loss with respect to the four logits — the numbers
that stand in for the table before the softmax.

<figure>
{{#include ../../../figures/08-2-gradient-is-p-minus-y.en.svg}}
</figure>

Figure 8-2 · p, y and p − y for the toy row: the gradient is the gap between prediction and label

Read the signs; there are only two. On `a`, the entry the model should have raised, p is smaller than y, so the gradient
is negative and the update will push that logit *up*. On the other entries p is larger than y (they
should have been near zero), so the gradient is positive and the update pushes them *down*. The
gradient is not an opinion about the whole row; it is a per-entry instruction: "less of this, more of
that", proportional to how wrong each entry was.

One step is then one line of arithmetic. With learning rate 0.5, every logit moves against its
gradient: z ← z − 0.5 (p − y). The true entry climbs from {{num:toy4.p_true}} to
{{num:toy4.p_true_after}}, and the loss falls from {{num:toy4.loss_before}} to
{{num:toy4.loss_after}} nats. That is the whole of gradient descent, done once; everything else in a training loop is bookkeeping around it. `experiments/E2_gradient_step.py`
runs exactly this computation and asserts the three numbers; the lab below is that script.

How far should a step go? Figure 8-1 plots the loss as a function of the step size along the
gradient direction — not one weight this time, but the whole direction, scaled by a factor α that
runs from no step to a full step and beyond. The curve is convex: it falls fastest at α = 0, where
the dashed tangent has slope −{{num:toy4.slope}}, and flattens as α grows. A step of 0.5 lands on
{{num:toy4.loss_after}}; the straight tangent line would have predicted {{num:toy4.tangent_pred}},
a little lower, because the curve bends upward away from its tangent. That gap is the first hint
that the step size matters: the tangent is a local promise, and a large enough step outruns it.

<figure>
{{#include ../../../figures/08-1-one-parameter-two-steps.en.svg}}
</figure>

Figure 8-1 · The loss along the gradient direction: it starts at {{num:toy4.loss_before}}, the tangent at zero is dashed, and a step of half goes to {{num:toy4.loss_after}}

What a gradient is when the model has {{num:era_a.a260k.params}} parameters instead of four logits:
each parameter gets its own partial derivative — the answer to "if I nudge just this number, by
epsilon, what happens to the loss?" — and the gradient is the list of all of them. It is the same
length as the parameter list, it is stored in the same shape (`p.grad` in PyTorch), and the update is
the same line applied elementwise. The four-word table is not a simplification of a different kind
of object; it is the object with the other entries left out.

In a real run the same thing happens to every parameter at once, with two differences of bookkeeping.
First, the loss is averaged over a batch of positions instead of being one position's surprise, so
the gradient is an average of many p − y vectors, one per position. Second, the optimiser is not
plain descent: the project's training loop uses AdamW, which rescales each parameter's step by a
running estimate of the gradient's size, and clips the global gradient norm before stepping. Both
are knobs on the same idea — "move against the gradient" — and chapter 9 walks through one real
training step line by line. Here the plain version is the thing to understand: everything else is
dressing on this one line.

One number from the real run to keep beside the toy: the learning rate in `configs/a260k.yaml` is
{{num:era_a.a260k.lr}}, with a linear warmup over the first {{num:era_a.a260k.warmup_iters}} steps.
It is five hundred times smaller than the toy's 0.5, and that is not timidity: a real model has
{{num:era_a.a260k.params}} parameters and a large vocabulary, and a step that overshoots its local
tangent makes the loss go up, not down.

## The formula

For a single position with logits $z$, label $y$ (one-hot) and the softmax row $p$, the loss is the
cross-entropy $L = -\ln p_{\text{true}}$. Differentiating with respect to the logit $z_i$ gives a
remarkably clean result:

$$ \frac{\partial L}{\partial z_i} = p_i - y_i $$

so the gradient of the loss with respect to the logits is exactly the gap between prediction and
label. The step of plain gradient descent is then, for every parameter $\theta$ of the model,

$$ \theta \leftarrow \theta - \eta\\,\frac{\partial L}{\partial \theta} $$

with $\eta$ the learning rate; for the toy, $\theta$ is one of the four logits and the formula
reproduces the numbers of Figure 8-2 term by term. Two consequences are worth spelling out because
they explain why this objective is pleasant to train. The gradient lies between −1 and +1 per entry
(it is a difference of two probabilities), so no single position can produce a huge gradient; and the
gradient of a position that the model already predicts perfectly is near zero, so the training signal
concentrates on the positions the model still gets wrong.

Why p − y, in three steps of reasoning without the calculus: the loss is the negative log of the
probability the softmax gave to the true token, so raising the true logit by a little raises that
probability and lowers the loss; the derivative of −ln p with respect to p is −1/p; and the softmax's
own derivative brings a p_i in, so the two multiply and leave p_i − y_i. The result is worth
memorising because it says the gradient is a difference of two distributions: the distribution the
model currently believes and the distribution the data says (one-hot). When they agree, the gradient
is zero; when they disagree, its entries say by how much. Chapter 4 of this book unpacks the
logarithm that sits behind the derivative; here the formula is the working object.

The same line, applied to all positions of a batch and averaged, is the algorithm: draw a batch, run
the forward pass, compute the loss, call `backward()`, subtract $\eta$ times the gradient from every
parameter, repeat. Nothing in that loop knows what a word is.

## Where to look in TinyLLM

In `experiments/E2_gradient_step.py` — the book's own script — the four lines that matter are the
ones this chapter did by hand:

```python
p = softmax(LOGITS)
y = [1.0 if i == TRUE else 0.0 for i in range(len(WORDS))]
grad = [pi - yi for pi, yi in zip(p, y)]
z2 = [z - LR * g for z, g in zip(LOGITS, grad)]
```

In TinyLLM the same four ideas live inside `tinyllm/train.py`'s step loop, spelled as framework
calls: `optimizer.zero_grad(set_to_none=True)` clears the previous step's gradients; the forward
pass returns the loss (`_, loss, _ = model(idx, labels=labels)`); `loss.backward()` fills every
parameter's `.grad` with $\partial L / \partial \theta$; `torch.nn.utils.clip_grad_norm_` rescales
the whole gradient if its norm exceeds the configured threshold; and `optimizer.step()` applies the
update. The learning rate for each step is not a constant: it comes from `tinyllm/lr.py`, which
warms up linearly and then decays — chapter 10 is where the sweep over that choice lives. The
optimiser itself is built in `build_optimizer`, an AdamW with the betas and weight decay from the
config; nothing else in that file changes the algorithm itself.

Clipping deserves one paragraph because it looks like a detail and behaves like a safety valve.
After `backward()` fills every `.grad`, the training loop computes the norm of the whole gradient
vector and, if it exceeds {{num:era_a.a260k.grad_clip}}, rescales the vector so the norm equals the
threshold. The direction of the step is unchanged; only its length is capped. So a single unlucky
batch — one whose gradient is ten times larger than usual — cannot throw the weights across the
valley, and the learning rate keeps its meaning from step to step. Without it, one bad batch early in
a run can undo an hour of descent; with it, the loss curve has spikes but not cliffs.

One habit that pays off here: when a loss curve is flat or spiking, read the code in this order —
loss, backward, clip, step — and check whether each of the four is being called exactly once per
step, with the batch the gradient was computed on. Gradient descent is simple enough that almost
every failure to descend is bookkeeping rather than mathematics.

## The lab

From the book repository (not the TinyLLM checkout — the script is ours), run the step:

```
python3 experiments/E2_gradient_step.py
```

It prints the two rows of Figure 8-2, the step's effect on the true token and the loss, and then the
assertions:

```
table:  once 0.05  upon 0.50  a 0.30  time 0.15
gradient p - y:  +0.050  +0.500  -0.700  +0.150
after step (lr 0.5):  p(a) 0.300 -> 0.424
loss 1.204 -> 0.857
matches facts/handcalc.toml: p_true 0.30, p_true_after 0.424, loss 1.204 -> 0.857
```

Then change one thing at a time and predict the outcome before running. Set `LR` to 0.1: the true
entry climbs a little, the loss drops a little. Set it to 2.0: in this toy the loss keeps falling,
because the curve of Figure 8-1 stays convex all the way out — a one-position toy has a soft valley,
not a brittle one. Negate the sign in `z2 = [z + LR * g ...]`: the loss rises. This is the cheapest
way to really feel what the update rule does, and the reason the script is written with the arithmetic
exposed instead of calling a framework: copy the four lines into any notebook and they still run.

## Three common misreadings

**Misreading 1 — "the gradient is the direction to move".** The gradient points uphill: it is the
direction in which the loss rises fastest. Descent moves *against* it, hence the minus sign. Flipping
that sign is the classic first bug, and the lab above makes it visible in one run: the loss goes up.

**Misreading 2 — "the gradient of the loss is with respect to the probabilities".** The clean formula
$p - y$ is the derivative with respect to the *logits*, not the probabilities. With respect to a
probability the loss $L = -\ln p_{\text{true}}$ has derivative $-1/p_{\text{true}}$, which grows
without bound as the probability goes to zero — a measurement of why logits are the things the step
touches. For this chapter the takeaway is simply: know which quantity you are differentiating against,
and notice that nothing in this section mentions a prompt, an instruction set, or a reward — one
objective, one gradient, and every later chapter about change is a change to that objective.

**Misreading 3 — "a bigger learning rate learns faster".** In the toy, along the exact gradient
direction, a larger step does keep lowering the loss — the curve of Figure 8-1 is convex throughout.
So the toy cannot show you the failure. A real model can: with many parameters the loss is not a
single valley along a straight line, the gradient changes as soon as you move, and a step larger
than the local curvature allows lands on higher ground — which is why the real config uses
{{num:era_a.a260k.lr}}, warms up over {{num:era_a.a260k.warmup_iters}} steps, and why chapter 10
tunes the rate by sweeping it rather than trusting a rule of thumb. The lesson from the figure is
not "bigger is worse" but "the tangent is a local promise, and the promise expires".

### Self-check

1. Write out p − y for the toy row. Which entry is negative, and what does the update do to that
   logit?
2. The tangent at α = 0 has slope −{{num:toy4.slope}}. Why is the actual loss at a step of 0.5
   higher than the tangent predicts?
3. What are the four framework calls, in order, inside one step of `train.py`'s loop?
4. Why does the training loop clip the gradient norm, and what does clipping leave unchanged?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| p and y | {{num:toy4.p_once}} / {{num:toy4.y_one}} | `facts/handcalc.toml` (`toy4.*`) |
| gradient p − y | +{{num:toy4.grad.once}} / +{{num:toy4.grad.upon}} / −{{num:toy4.grad.a}} / +{{num:toy4.grad.time}} | `facts/experiments/E2.md` |
| after one step: p, loss | {{num:toy4.p_true_after}} / {{num:toy4.loss_after}} | `experiments/E2_gradient_step.py` |
| slope of the loss along the gradient | {{num:toy4.slope}} | `experiments/E2_gradient_step.py` |
| tangent prediction at step 0.5 | {{num:toy4.tangent_pred}} | `facts/handcalc.toml` |
| learning rate, warmup of the 260K run | {{num:era_a.a260k.lr}} / {{num:era_a.a260k.warmup_iters}} | `configs/a260k.yaml` |
| parameters of the 260K model | {{num:era_a.a260k.params}} | `reports/2024-05-25-a260k-baseline.md` |
