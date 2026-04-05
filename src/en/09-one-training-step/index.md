<!--
status: draft
kind: measured
evidence: reports/2024-05-25-a260k-baseline.md; configs/a260k.yaml; tinyllm/train.py
-->

# 9 · One training step

## The question

Step 100 has finished and step 101 has not started. What exactly happens in between?

## Intuition first

Chapter 8 did gradient descent once, on four logits. A training step does the same thing once, on
every parameter of the model at once, inside a loop that runs {{num:era_a.a260k.iters}} times. The
six boxes of Figure 9-1 are the step; the artefacts underneath are what it leaves behind.

<figure>
{{#include ../../../figures/09-1-one-training-step.en.svg}}
</figure>

Figure 9-1 · One training step: batch, forward, loss, backward, clip, step — and the log line and report it leaves

Read the numbers of the real run into the boxes. The **batch** is {{num:era_a.a260k.batch_size}}
windows of {{num:era_a.a260k.block_size}} token ids: one step consumes
{{num:a260k.tokens_per_step}} tokens, and {{num:era_a.a260k.iters}} steps consume
{{num:era_a.a260k.train_tokens}} of them, the number printed in the baseline report. The **forward**
pass runs the model on that batch under bf16 autocast on the GPU, with the loss itself computed in
fp32. The **loss** is the average surprise over all predicted positions of all those windows — one
scalar, the same formula as chapter 3 but averaged over tens of thousands of positions. **Backward**
fills `.grad` on every one of the {{num:era_a.a260k.params}} parameters with the average of the
per-position gradients of chapter 8. **Clip** rescales the whole gradient vector if its norm exceeds
{{num:era_a.a260k.grad_clip}}. **Step** applies the AdamW update with the learning rate of that
step — {{num:era_a.a260k.lr}} at full strength, reached after a linear warmup of
{{num:era_a.a260k.warmup_iters}} steps and then decayed towards
{{num:era_a.a260k.min_lr_ratio}} of that value.

Two of the boxes are about hardware more than about mathematics, and they are worth a sentence
each. The forward pass on a batch produces a logits tensor of shape (batch, block, vocabulary) —
{{num:era_a.a260k.batch_size}} by {{num:era_a.a260k.block_size}} rows of
{{num:era_a.tok512.vocab}} scores, which is tens of millions of floats alive at once; the loss
collapses all of them into one number. And *autocast* means the matrices of the forward pass are
computed in bf16 while the loss and its backward arithmetic are kept in fp32: bf16 trades mantissa
precision for speed and memory, and the loss is where the tiny differences are summed, so it keeps
the wider format. The report's header records the dtype for exactly this reason.

The order of the boxes is as important as their content, and the order is where most bugs live.
Gradients accumulate: `zero_grad` has to come before `backward`, or a step adds yesterday's gradient
to today's. Clipping has to come after `backward` (there is nothing to clip before) and before
`step` (a step taken then clipped is a step in the wrong direction). And logging comes after the
step, so the loss printed beside step $s$ is the loss that produced step $s$, not the one that step
$s$ will produce next.

Nothing in those six boxes is new mathematics; the whole chapter is bookkeeping. It matters anyway,
because most disagreements about a training run are about bookkeeping: which batch, which loss, which
gradient, whose average, when it was scaled, on which device. The baseline report's header line is
the bookkeeping made visible: {{num:era_a.a260k.ms_per_iter}} ms per iteration,
{{num:era_a.a260k.tok_per_s}} tokens per second, {{num:era_a.a260k.wall}} of wall clock in total —
which is {{num:era_a.a260k.ms_per_iter}} milliseconds multiplied by {{num:era_a.a260k.iters}} steps,
give or take the overhead of saving and evaluating. If your own run disagrees with that, the six
boxes say where to look.

What does a step leave behind? A line in `log.jsonl`: the step number, the tokens consumed so far,
the learning rate used, the batch loss, the gradient norm — and, when the step lands on the
evaluation interval (every {{num:era_a.a260k.eval_interval}} steps), the validation loss and bits
per byte. Every {{num:era_a.a260k.log_interval}} steps (and at the first and last step) a line is
appended with speed and memory as well: tokens per second, a TFLOP/s estimate, peak GPU memory,
elapsed seconds. At the end of the run come the checkpoint and `report.md`, the file this book's
numbers are copied from. That is why the artefacts box of Figure 9-1 is part of the figure: a run
that fits on a GPU is only as good as the line it leaves.

The literature calls this loop "training" and compresses it into a loss curve; the curve is a
summary of `log.jsonl`, one point per logging step. When a figure later in this book shows a loss
curve, the reader can assume every point on it came out of the structure of Figure 9-1 — a batch
loss at a logged step — and that any validation curve on the same figure came out of the evaluation
interval instead. If a paper does not say which of the two its curve is, it has not told you what
the figure means.

Two counting distinctions make the rest of the book easier to read. A **step** (also called an
iteration) is one optimizer update over the whole batch — {{num:a260k.tokens_per_step}} tokens
above. An **epoch** is one pass over the training split, which is a different unit entirely and does
not appear in the project's configs: the project counts steps and tokens, and the report prints
tokens. And the **loss logged at step 101** is the batch loss of that step's windows, not the
validation loss: the validation loss is measured only at the evaluation interval, on the split that
training never sees (chapters 13 and 14 keep that split honest).

## The formula

The last box is the only one with an update rule of its own. AdamW, in the form the project uses,
keeps two running arrays the size of the parameter vector — a momentum estimate $m$ and a squared
gradient estimate $v$ — and updates each parameter by

$$ m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 $$

$$ \theta_t = \theta_{t-1} - \eta_t\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\\,\theta_{t-1}\right) $$

where $g_t$ is the batch gradient of chapter 8 (the average of $p - y$ over the batch), $\hat m$ and
$\hat v$ are the bias-corrected versions of $m$ and $v$ (divided by $1-\beta^t$), $\eta_t$ is the
learning rate of this step and $\lambda$ the weight decay. With the project's numbers,
$\beta_1 = {{num:era_a.a260k.beta1}}$, $\beta_2 = {{num:era_a.a260k.beta2}}$ and
$\lambda = {{num:era_a.a260k.weight_decay}}$: the momentum averages the last few gradients, the
second moment averages their squares, and dividing by $\sqrt{\hat v}$ turns the step into
"per-parameter scaled" — parameters whose gradients have been large move less, parameters that have
barely moved get a larger share.

The learning rate is not constant, and the schedule is inside the loop rather than around it:
`lr_at(step, ...)` returns a linearly increasing rate for the first
{{num:era_a.a260k.warmup_iters}} steps, then a cosine decay down to
{{num:era_a.a260k.min_lr_ratio}} of the base value. Warmup is a practical answer to the fact that
early gradients are noisy and AdamW's second-moment estimate is not yet meaningful; the cosine tail
is the standard endgame in which steps get small enough to settle. Chapter 10 takes the schedule and
the rate apart, and sweeps them.

## Where to look in TinyLLM

`tinyllm/train.py`'s `train_steps` is the loop, and its first lines are the schedule and the
gradient reset:

```python
for step in range(steps):
    lr = lr_at(step, t.lr, t.warmup_iters, t.iters, t.min_lr_ratio)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
```

Then, inside the same iteration, the forward pass runs under `torch.autocast` — bf16 on the
appropriate devices — and the loss it returns is scaled and back-propagated; on the CUDA path a
`GradScaler` handles the fp16 case, while the plain path calls `scaled.backward()` directly. After
the backward pass comes the clip and the optimizer step:
`torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)` returns the norm it measured (that
is the `grad_norm` field of the log line), and `optimizer.step()` applies the AdamW update.
`build_optimizer` is where the betas, the weight decay and the initial learning rate from the config
are handed to `torch.optim.AdamW`.

**Update of 2026-04-04 — gradient accumulation and an explicit eval cadence.** `train_steps` now
takes `train.grad_accum` micro-batches per optimizer step. The default is 1, so every earlier run in
this book is unchanged; when it is larger, the inner loop runs `for micro in range(t.grad_accum)`,
scales each micro-batch's loss by `loss / t.grad_accum` before back-propagation, and steps the
optimizer once at the end — so the accumulated gradient is the mean over the effective batch of
`batch_size × grad_accum` samples. Tokens per step becomes a product of three factors:

$$ \text{tokens per step} = \text{batch} \times \text{block} \times \text{grad\\_accum} $$

The loop's docstring says the same thing and adds the eval rule: "Each optimizer step consumes
`train.grad_accum` micro-batches and scales each micro loss by 1 / grad_accum before backward.
`tokens` counts every micro-batch token. eval_fn(step) -> metrics dict is called at
`train.eval_interval` and at the final step." `tests/test_grad_accum.py` (new with that change) is
the specification: five steps with batch 2, block 8 and `grad_accum` 3 report `tokens == 5 * 2 * 8 *
3`, the eval callback is recorded at steps `[1, 3, 4]` — every `eval_interval` of 2 plus the final
step — and the log's last line carries the full token count. A reader comparing reports before and
after this change should read `tokens/iter` off the config's three factors rather than assuming
`batch × block`.

`tinyllm/lr.py` is small enough to read in full; the schedule is these lines:

```python
    if warmup_iters > 0 and step < warmup_iters:
        return base_lr * (step + 1) / warmup_iters
    decay_steps = max(1, total_iters - warmup_iters)
    progress = min(1.0, max(0.0, (step - warmup_iters) / decay_steps))
    min_lr = base_lr * min_lr_ratio
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
```

Two details there are worth noticing because they appear in reports without comment: the warmup
returns `base_lr * (step + 1) / warmup_iters`, so step 0 already uses a non-zero rate; and the
decay bottoms out at `min_lr` rather than zero, so the last steps still move. `configs/a260k.yaml`
sets the seed ({{num:era_a.a260k.seed}}) that `seed_everything` uses to make the synthetic batches
and the shuffling reproducible — which is what lets the gate's smoke test demand two runs agreeing
to one part in a million.

## The lab

The gate's smoke test is a complete, tiny training run — twenty steps on CPU — and the easiest way to
watch one step leave its artefact. Run the two commands that `scripts/verify.sh` runs:

```
python -m tinyllm.train --config runs/_smoke/smoke.yaml --synthetic --device cpu --out_dir runs/_smoke/run1 > runs/_smoke/run1.txt
python -m tinyllm.train --config runs/_smoke/smoke.yaml --synthetic --device cpu --out_dir runs/_smoke/run2 > runs/_smoke/run2.txt
```

(The `smoke.yaml` is written by `verify.sh` itself; running `bash scripts/verify.sh` does both runs
and prints the comparison.) Each run ends with `FINAL_LOSS` {{num:era_a.gate.smoke_loss}}, and the
gate asserts the two agree to `1e-6`; the whole gate — style, {{num:era_a.gate.tests}} tests and the
two smokes — took {{num:era_a.gate.wall_seconds}} s on a CPU machine. Open
`runs/_smoke/run1/report.md` and `runs/_smoke/run1/log.jsonl` afterwards: they are the artefacts of
Figure 9-1, in miniature — an evaluation row, a few log lines, a final loss. Read the JSON lines
top to bottom and name each field against the six boxes: the batch loss after the step, the learning
rate that step used (you can watch the warmup in the first two lines), the gradient norm measured
before clipping, the tokens counted so far.

Then make one change: copy the smoke config, raise `iters` and watch `FINAL_LOSS` move while the two
runs still agree. That is the contract the whole book's numbers rest on: a step is deterministic, a
log is a list of steps, and a report is a summary of the log.

## Three common misreadings

**Misreading 1 — "the learning rate is applied per token (or per example)".** One optimizer update
happens per step, after the loss has been averaged over all {{num:a260k.tokens_per_step}} tokens of
the batch. The gradient used is the average, so the batch size does not change the scale of the
step's target, only how noisy the estimate is. Confusing "token" with "step" is the most common way
to misread a learning-rate table in a paper. It is also why an experiment that changes the batch
size and keeps the learning rate fixed does *not* keep the learning rate equivalent — the average
is over more tokens, so each token's vote is diluted, and the table of learning rates has to be read
together with the batch it was tuned for (chapter 10 does that comparison).

**Misreading 2 — "the loss printed in the log is the validation loss".** The number in `log.jsonl`
on every logged step is the batch loss on that step's windows — training data the model is being
fit to. The validation loss appears only on the evaluation steps (every
{{num:era_a.a260k.eval_interval}} here) and in the report. A falling batch loss with a flat
validation loss is the picture of overfitting (chapter 11); a rising batch loss with a falling
validation loss means something is wrong.

**Misreading 3 — "AdamW is gradient descent with a fancy name".** Three things are different from
chapter 8's plain step, and each is visible in the report: the step length is scaled per parameter
by the running second moment, so a parameter with a noisy large gradient moves less than one with a
small steady gradient; momentum smooths the direction across steps; and weight decay is added
directly to the parameter, not to the gradient, which is what makes it decoupled in AdamW. The
learning rate is then a scale on all of that, not the size of the raw step.

### Self-check

1. How many tokens does one step of the 260K run consume, and how does that number appear in the
   baseline report?
2. What is logged at every logged step, and what appears only at the evaluation interval?
3. Why does the warmup return `base_lr * (step + 1) / warmup_iters` instead of `base_lr * step / ...`?
4. In AdamW, what does dividing by $\sqrt{\hat v_t}$ do to a parameter whose gradients have been
   large?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| batch, block, tokens per step | {{num:era_a.a260k.batch_size}} × {{num:era_a.a260k.block_size}} = {{num:a260k.tokens_per_step}} | `configs/a260k.yaml`; `facts/handcalc.toml` |
| steps, training tokens | {{num:era_a.a260k.iters}} / {{num:era_a.a260k.train_tokens}} | `reports/2024-05-25-a260k-baseline.md` |
| learning rate, warmup, min-lr ratio | {{num:era_a.a260k.lr}} / {{num:era_a.a260k.warmup_iters}} / {{num:era_a.a260k.min_lr_ratio}} | `configs/a260k.yaml` |
| betas, weight decay, clip | {{num:era_a.a260k.beta1}} / {{num:era_a.a260k.beta2}} / {{num:era_a.a260k.weight_decay}} / {{num:era_a.a260k.grad_clip}} | `configs/a260k.yaml` |
| log interval, eval interval, seed | {{num:era_a.a260k.log_interval}} / {{num:era_a.a260k.eval_interval}} / {{num:era_a.a260k.seed}} | `configs/a260k.yaml` |
| ms per iteration, tokens per second, wall | {{num:era_a.a260k.ms_per_iter}} / {{num:era_a.a260k.tok_per_s}} / {{num:era_a.a260k.wall}} | `reports/2024-05-25-a260k-baseline.md` |
| smoke: final loss, gate wall time, tests | {{num:era_a.gate.smoke_loss}} / {{num:era_a.gate.wall_seconds}} s / {{num:era_a.gate.tests}} | `reports/2024-06-22-gate.md` |
| validation loss of the run | {{num:era_a.a260k.val_loss}} | `reports/2024-05-25-a260k-baseline.md` |
| gradient accumulation and eval cadence | `test_grad_accum_tokens_and_eval_cadence` | `tests/test_grad_accum.py` |
