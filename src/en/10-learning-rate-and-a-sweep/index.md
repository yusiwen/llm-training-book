<!--
status: draft
kind: demo
evidence: tinyllm/lr.py; tests/test_lr.py; reports/2025-02-08-lr-sweep.md
-->

# 10 · Learning rate and a sweep

## The question

Chapter 8's update is $\theta \leftarrow \theta - \text{lr}\cdot g$: the learning rate is the step
length. How does the step length change over training — and how do you compare two of them so that
the comparison means something?

## Intuition first

A fixed step length is a compromise nobody wants to keep: early on, a freshly initialised model's
gradient points somewhere crude and a small step is safer; late in training, a large step keeps
walking past the minimum. So the learning rate is not a number but a **schedule**, and this project
uses the common two-piece one: a short linear **warmup** from near zero up to the configured
`lr`, then a **cosine** decay down to a floor of `min_lr_ratio` times it. Figure 10-2 draws the
schedule of the sweep's two runs from `tinyllm/lr.py`.

<figure>
{{#include ../../../figures/10-2-warmup-and-cosine.en.svg}}
</figure>

Figure 10-2 · The schedule of the sweep: 100 steps of linear warmup to the base rate, then a cosine down to a tenth of it at step 3,000

Read the pieces: the first step takes `base_lr / warmup_iters` (at the sweep's settings,
{{num:exp.lr_sweep.steps}} steps and warmup {{num:exp.lr_sweep.warmup}}, that is a hundredth of the
base rate); the rate rises linearly to the full `lr` at the last warmup step, holds it for the
joining point, then follows a half cosine down to the floor — {{num:exp.lr_sweep.floor_high}} for the
base {{num:exp.lr_sweep.lr_high}} run, {{num:exp.lr_sweep.floor_low}} for the {{num:exp.lr_sweep.lr_low}}
one, which is the dashed curve in the figure: same shape, scaled. The cosine's slope is zero at both
ends, so the decay starts gently out of the warmup and arrives gently at the floor rather than
slamming into it. Warming up is the hedge against the first few steps of a random model; the
project's baseline of chapter 0 warmed up over 1,000 of its 100,000 steps, the sweep over 100 of
3,000 — the same shape chosen for a run twenty times shorter.

**The sweep is an experiment**, and the report of 2025-02-08 is the model for how to write one down.
Two configs, `configs/exp/lr3e-4.yaml` and `configs/exp/lr1e-3.yaml`, are the same A-260K
architecture and the same training budget; they differ in one field, `lr`. Both run {{num:exp.lr_sweep.steps}}
steps with batch 128 and block 512 on the same frozen validation split
({{num:era_a.val.tokens}} tokens, {{num:era_a.val.bytes}} bytes), evaluate every
{{num:exp.lr_sweep.eval_interval}} steps, and fix `seed {{num:exp.lr_sweep.seed}}`. One variable
changed, everything else held equal: that is what makes the comparison a measurement instead of an
anecdote. The report even prints the exact command line for each row of its table, with `lr<X>` standing for the two
config paths, so anyone can re-run one arm with a single substitution. Figure 10-1 shows what came back.

<figure>
{{#include ../../../figures/10-1-the-sweep-is-an-experiment.en.svg}}
</figure>

Figure 10-1 · Val bpb after 3,000 steps at the two learning rates — and the full-budget baseline far below both

The faster rate is ahead at this budget: validation loss {{num:exp.lr_sweep.loss_1e3}} against
{{num:exp.lr_sweep.loss_3e4}}, which in bits per byte is {{num:exp.lr_sweep.bpb_1e3}} against
{{num:exp.lr_sweep.bpb_3e4}} — a difference of {{num:exp.lr_sweep.delta_bpb}} bpb. The peak rate was
also the faster run in wall time, but only trivially so (three minutes forty-six against three
minutes forty-eight), so speed does not confound the comparison of the two runs. Training loss tells the same story
as validation loss here ({{num:exp.lr_sweep.train_1e3}} against {{num:exp.lr_sweep.train_3e4}}): no
sign of the train/validation gap that chapter 11 will be about — at three thousand steps the model
is underfitted, not overfitted.

And here is the sentence that makes the report worth trusting: both numbers sit far above the
{{num:era_a.a260k.val_bpb.a2000}} bpb of the full 100,000-step baseline, because three thousand steps
is three percent of that schedule; the report says so itself, and adds that the sweep compares the
two rates at equal step budget only — it does **not** re-select the baseline's learning rate. A
short run can answer "which of these two learns faster at this budget"; it cannot answer "which one
ends lower at 100,000 steps", and the report does not pretend otherwise. Learning to write that
paragraph as carefully as the numbers is the point of this chapter.

One habit that makes a sweep readable: write down the table columns before the numbers. The report
gives each row its `lr`, its config hash, wall time, final train loss, and then three views of the
same validation measurement — loss, perplexity and bits per byte (chapter 6 is the chapter that
says why all three appear: they are monotone transforms of one another and each has an audience).
Wall time is there to be checked as much as reported: two runs with the same settings should take
about the same time, and if they do not, the comparison has a confound to explain before it has a
winner.

## The formula

Three lines from `lr_at`, one per regime:

$$ \text{lr}(t) = \begin{cases} \text{base} \cdot \dfrac{t+1}{W}, & t < W \\\\[6pt] \text{min} + \tfrac12\left(\text{base} - \text{min}\right)\left(1 + \cos\left(\pi\\, p\right)\right), & t \ge W \end{cases} \qquad p = \frac{t - W}{\max(1, T - W)} $$

with $W$ the warmup steps, $T$ the total steps, $\text{min} = \text{ratio} \cdot \text{base}$, and
$p$ clamped to $[0, 1]$. Check the joins: at $t = W - 1$ the warmup gives $\text{base}\cdot W / W =
\text{base}$; at $t = W$ the progress is zero so the cosine is $\cos 0 = 1$ and the rate is
$\text{base}$ again; at $t = T$ the progress is one, $\cos\pi = -1$, and the rate is $\text{min}$.
Keeping the floor above zero (`min_lr_ratio = {{num:exp.lr_sweep.min_lr_ratio}}` here) is itself a
choice worth naming: a cosine that decays all the way to zero would spend the tail of the run
making steps of size zero, while a floor of a tenth keeps a small but live learning rate until the
last step. The ratio is in every config next to `lr` for that reason.

The clamp is why the test asserts the rate stays at the floor past the end of the schedule — a
decayed run stopped early and queried at step 200 of a 110-step schedule gets the floor, not a
negative cosine.

## Where to look in TinyLLM

`tinyllm/lr.py` imports nothing but `math` and its docstring names the two regimes: the docstring names the two regimes, and `lr_at` is a dozen
lines of arithmetic with no state. `tests/test_lr.py` pins it in three tests: warmup linear and
strictly increasing, ending exactly at the base rate; cosine strictly inside $(0.5\,\text{base},
\text{base})$ at the midpoint, ending at $0.1\,\text{base}$ and staying there past the total; and
`warmup_iters = 0` starting at the base rate with no warmup at all.

`tinyllm/train.py` calls it once per step, before the forward pass:

```python
lr = lr_at(step, t.lr, t.warmup_iters, t.iters, t.min_lr_ratio)
for group in optimizer.param_groups:
    group["lr"] = lr
```

Two details in the trainer matter for reading a sweep. First, the step is 0-indexed and the rate is
computed *before* the optimizer step, so `lr_at(0, …)` is the rate of the very first parameter
update — the tiny warmup value, not the base. Second, the trainer keeps a second loss average that
excludes the warmup rows (`loss_excl_warmup`, with `warmup_steps_excluded` counted for you), because
the first steps of a schedule deliberately run on a near-random model; folding them into a running
mean would mix two different regimes. The log line and the report row print both.

`configs/exp/lr1e-3.yaml` is the config the sweep ran, and reading it top to bottom is a lesson in
how little has to change between two experiments: identical model section, identical data section,
and in `train:` only `lr: 1.0e-3` differs from its twin (whose `name` and `lr: 3.0e-4` are the only
other edits). The report's table prints each config's hash —
`842a2b48…` for the low rate and `8b88d56f…` for the high one — which is chapter 19's ledger idea
doing its work: the two hashes say the configs really were different, and the diff of the two files
says they were different in exactly one place.

The end-of-run line that prints it is worth seeing once, because it shows how a number's label can
carry its own warning:

```python
LOSS_EXCL_WARMUP {stats['loss_excl_warmup']:.6f} (excluded {stats['warmup_steps_excluded']} warmup rows; ...)
```

`excluded N warmup rows` tells any reader of the log exactly how many steps were dropped and from
where — the same honesty as the report's limitation paragraph, at the granularity of a log line.

## The lab

From the TinyLLM checkout, read the schedule at the six points that matter (start, a warmup step,
the last warmup step, the join, the middle, the end):

```
python -c "from tinyllm.lr import lr_at; print([round(lr_at(s, 1e-3, 100, 3000), 7) for s in (0, 50, 99, 100, 1500, 3000)])"
```

It prints six rates: a hundredth of the base at step 0, half the base plus a hair at step 50, the
base at the last warmup step and again at the join, a little above half the base at the midpoint,
and the floor {{num:exp.lr_sweep.floor_high}} at the end. Change `warmup_iters` to 0 and the first step jumps to the
base; change `min_lr_ratio` to 0.5 and the floor moves to half the base. Then

```
python -m pytest -q tests/test_lr.py
```

runs the three tests quoted above.

## Three common misreadings

**Misreading 1 — "the learning rate is a number in the config".** The number in the config is the
*peak*: the schedule turns it into a curve with a start, a ramp, a decay and a floor. Two runs with
the same `lr` and different `warmup_iters` or `iters` see different learning rates at the same step;
this is why the report prints the schedule line (`3,000 iters, warmup 100, cosine to 10% lr`) before
its table, and why the test checks the schedule rather than the config value.

**Misreading 2 — "the sweep shows 1e-3 is the best learning rate".** A sweep is a question with a
budget written into it. This one shows 1e-3 learns faster than 3e-4 under this budget, this schedule
and this data. The report itself draws the boundary: both runs
are at three percent of the baseline's schedule — three thousand steps against one hundred thousand, and the sweep "does not re-select the 1e-3 baseline
lr". A one-budget comparison is one row of a bigger table; a sweep that answered "which lr is best
overall" would have to run to the full budget at each rate (and chapter 21 or 20's comparisons are
where that sort of question is attacked).

**Misreading 3 — "warmup is superstition".** Warmup is a deliberate ramp on the first updates of a
not-yet-trained model; the code makes it visible and cheap to vary (the `warmup_iters = 0` case is a
test, not an accident). Whether a particular warmup length helps is a thing to measure — but the
reason it exists, and the reason `warmup_steps_excluded` is printed next to the loss, is that the
first few steps are a different regime from the rest of training and a careful report says so.
Setting `warmup_iters` to zero is one line in a config and one branch in `lr_at`; running both and
comparing is the only way to know what it buys at this scale.

A last practical note about *which* losses to compare. Training loss is computed on the batches the
model just trained on — over the run it drifts downward faster than the model generalises — while
validation loss is computed on the frozen split with the same measurement recipe each time the
report evaluates. A sweep is decided on validation numbers; train loss is printed beside them so a
reader can see whether the two are moving together or drifting apart. At 3,000 steps the two runs in
Figure 10-1 track each other closely, which is what "not overfitting yet" looks like in a table.

### Self-check

1. From the formula, what are the rate at step 0 and the rate at the last warmup step, for the
   sweep's settings?
2. Why is the cosine's zero slope at both ends worth a sentence in a report?
3. Two runs differ only in `lr`; each prints a config hash. What does comparing the hashes tell you
   that reading the two configs does not?
4. A reader asks "so is 1e-3 the right learning rate?" — answer in two sentences using the report's
   own limitation paragraph and the three-percent fact.
5. Why does the trainer keep `loss_excl_warmup` as well as `loss_mean`?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| sweep budget and knobs | {{num:exp.lr_sweep.steps}} steps, warmup {{num:exp.lr_sweep.warmup}}, eval every {{num:exp.lr_sweep.eval_interval}}, seed {{num:exp.lr_sweep.seed}} | `reports/2025-02-08-lr-sweep.md` |
| the two rates (base and floor) | {{num:exp.lr_sweep.lr_low}} / {{num:exp.lr_sweep.lr_high}}; floors {{num:exp.lr_sweep.floor_low}} / {{num:exp.lr_sweep.floor_high}} | report; schedule arithmetic |
| val loss at 3k steps | {{num:exp.lr_sweep.loss_3e4}} vs {{num:exp.lr_sweep.loss_1e3}} | `reports/2025-02-08-lr-sweep.md` |
| val bpb at 3k steps | {{num:exp.lr_sweep.bpb_3e4}} vs {{num:exp.lr_sweep.bpb_1e3}} | `reports/2025-02-08-lr-sweep.md` |
| val ppl at 3k steps | {{num:exp.lr_sweep.ppl_3e4}} vs {{num:exp.lr_sweep.ppl_1e3}} | `reports/2025-02-08-lr-sweep.md` |
| gap at 3k steps | {{num:exp.lr_sweep.delta_bpb}} bpb | report |
| final train loss | {{num:exp.lr_sweep.train_3e4}} vs {{num:exp.lr_sweep.train_1e3}} | report |
| full-budget baseline for scale | {{num:era_a.a260k.val_bpb.a2000}} bpb | `reports/2024-05-25-a260k-baseline.md` |
| validation split | {{num:era_a.val.tokens}} tokens / {{num:era_a.val.bytes}} bytes | `reports/2025-02-08-lr-sweep.md` |
| the schedule and its tests | `lr_at`, `test_warmup_linear`, `test_cosine_decay`, `test_no_warmup` | `tinyllm/lr.py`; `tests/test_lr.py` |
| config hashes of the two runs | `842a2b48…`, `8b88d56f…` | `reports/2025-02-08-lr-sweep.md` |
