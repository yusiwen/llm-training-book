<!--
status: draft
kind: demo
evidence: — (literature)
-->

# 29 · What a real SFT run shows

## The question

You have the data (chapter 27) and the objective (chapter 28). You run the fine-tune. What will
the log look like — and which of its numbers will mislead you?

This is a route chapter: **SFT has not been run in this repository**. What follows is the
literature's account of a supervised fine-tuning run, with TinyLLM's contracts and its Phase 2
plan as the frame. None of the curves in Figure 29-1 is measured; the chapter says so, and so does
the figure. Nor does the chapter prescribe a learning rate or an epoch count for TinyLLM: a
prescription without a run would be folklore, and this book keeps the two apart.

## Intuition first

A training log for a fine-tune has the same columns as a pretraining log (chapter 9): a loss, a
gradient norm, a learning rate, and an evaluation printed at intervals. What changes is which of
them carry information. The loss is on pairs; the gradient norm spikes whenever the pair batch
hits formatting it has not seen; the learning rate is small; and the evaluation is only meaningful
if it is on instructions the run did not train on. A log that shows these four columns and one
evaluation on training pairs tells you almost nothing about whether the fine-tune worked.

Five things show up in almost every real SFT run, and all five are about watching the right
number.

<figure>
{{#include ../../../figures/29-1-what-a-real-sft-run-looks-like.en.svg}}
</figure>

Figure 29-1 · What a real SFT run looks like — **schematic, not measured**: the SFT loss on the
pairs falls fast and flattens (overfitting the pairs is normal), while the pretraining validation
loss, re-measured on the same story split after the fine-tune, rises (forgetting)

*The SFT loss falls fast, and overfitting the pairs is normal.* With on the order of a thousand
curated pairs (LIMA, Zhou et al., 2023) or a few hundred thousand synthetic rows
(smol-smoltalk, Allal et al., 2025) the scored token count is small next to pretraining's
(chapter 27's "epochs" arithmetic), so a run of one to three epochs drives the training loss very
low — often towards where E4's toy went (chapter 11). That is not a warning sign; it is the loss
doing exactly what it is asked on data it sees repeatedly. The number that would tell you whether
the fine-tune *worked* is not this loss; it is an evaluation on prompts the model did not train on
(chapter 30).

*A much smaller learning rate than pretraining.* A fine-tune is a short trip from a good point,
not a search from scratch: the weights already encode the language, and the job is to move them
enough that the response distribution changes. Large learning rates (relative to pretraining)
destroy that starting point — the same argument chapter 8 makes about a single step, now over
hundreds of steps. TinyLLM's contract keeps the choice explicit: Phase 2 adds its own config
(`configs/sft-c11m.yaml`), a new file rather than an edit to the pretraining configs.

*One to three epochs.* Compare with pretraining's epoch count: chapter 24 measured 1.69 epochs for
C-11M over the whole corpus. SFT datasets are small, so one pass is often far too little; the usual
recipe is a handful of epochs with early stopping on a held-out set — held out from *instructions*,
not stories.

*Forgetting, and the number that shows it.* After fine-tuning, re-measure the pretraining
validation loss (the {{num:splits.val.stories}}-story val split of chapter 6). It typically rises:
the network has spent capacity on the pair format and moved away from the story distribution. This
is "catastrophic forgetting" in the literature's words (Kirkpatrick et al., 2017) and the same
tension chapter 11's E4 showed in a single story — at scale it is a small rise on the base
distribution that the SFT loss does not see. The standard mitigations are simple and all of them
have a cost: a lower learning rate, fewer steps, a fraction of pretraining batches mixed back into
the SFT batches, or a parameter-efficient adapter instead of full fine-tuning. InstructGPT's
recipe (Ouyang et al., 2022) is the canonical description of a fine-tune stage that reports both
what it learned and what it lost.

*Loss values are not comparable across stages.* Chapter 28's arithmetic is enough to see why: the
pretraining loss averages over all tokens of stories, the SFT loss over response tokens only. A
report that prints "loss" without saying which objective produced it cannot be compared with
anything, including its own earlier runs.

How would you notice forgetting without a pretraining re-measure? Three ways, all of them
already in this book. The val bpb of chapter 6 is a quick proxy: score the fine-tuned checkpoint
on the {{num:splits.val.stories}}-story val split with `tinyllm/evaluate.py` and compare with the
base model's {{num:era_b.c11m.val_bpb}}. The prompt pack of chapter 1 is the qualitative check: if
`Once upon a time` continues worse than it did before the fine-tune, something was traded away.
And chapter 24's memorisation probe is the extreme control: a fine-tuned model that can no longer
reproduce a known 8-token training span has lost part of the base distribution outright. None of
the three is a substitute for the pretraining val loss, but each is a number the repository can
compute today, on any checkpoint, with code that already exists.

## The formula

Three lines make the run's bookkeeping exact. The SFT loss is chapter 28's masked mean; the
forgetting is a difference of pretraining losses measured before and after:

$$ \mathcal{L}\_{\text{SFT}}(\theta) = \frac{\sum\_p -\ln p\_\theta(x\_t \mid x\_{<t}) m\_t}{\sum\_p m\_t}, \qquad \Delta\_{\text{forget}} = L\_{\text{pre}}(\theta\_{\text{after}}) - L\_{\text{pre}}(\theta\_{\text{before}}) $$

where the sums run over the pair positions and $m_t$ is 1 on response tokens. If the batches mix
a fraction $\lambda$ of pretraining data, the step's objective is a convex combination:

$$ \mathcal{L}(\theta) = (1 - \lambda) \\, \mathcal{L}\_{\text{SFT}}(\theta) + \lambda \\, \mathcal{L}\_{\text{pre}}(\theta) $$

with $\lambda = 0$ the pure fine-tune and $\lambda = 1$ no fine-tune at all; the interesting choices
are small nonzero $\lambda$, and the trade is visible in the two evaluations: larger $\lambda$
keeps $L_{\text{pre}}$ closer to its base value and slows the SFT-side learning. Epochs are
chapter 27's sum:

$$ \text{epochs} = \frac{\text{steps} \times \text{batch} \times \text{block}}{N_{\text{scored}}} $$

Nothing in these three lines is specific to TinyLLM; what is specific is that the repository does
not have the data to fill them yet. A defensible Phase 2 report would print: the SFT loss on
pairs, the SFT loss on a held-out instruction set, the pretraining val loss before and after (the
number whose difference is $\Delta_{\text{forget}}$), and the epoch count — and would say which
mask produced each number.

A concrete reading of the mixing weight: with $\lambda$ equal to one tenth, one batch in ten is
pretraining text and nine are pairs, so the run's pair steps shrink by the same tenth while the
base distribution keeps being refreshed. The number to watch in that run is not the SFT loss (it
will still fall) but the pretraining val loss *and* the held-out instruction evaluation together;
if the second stalls while the first stabilises, $\lambda$ is too large. That two-sided reading is
what makes the choice empirical instead of folklore, and it is the sort of thing a Phase 2 report
would settle once for TinyLLM's scale.

## Where to look in TinyLLM

The Phase 1 → Phase 2 contract in `TinyLLM-plan` PLAN §6 is the thing to read, and it is mostly a
list of what Phase 1 *kept* so that the fine-tune is purely additive: Phase 2 adds
`tinyllm/sft.py`, `scripts/build_sft_data.py` and `configs/sft-c11m.yaml`, plus tests, reports and
new commits (a v0.2.0 bump), and edits no Phase 1 code. The pieces that do exist in this repository
are the ones the contract names: the byte-fallback tok2048 tokenizer (instruction text encodes
without `<unk>`, chapter 14), the reserved test rows, the archived `runs/archive/c11m-v0.1.pt`
checkpoint with `--init-from` (weights only, fresh optimizer, step 0; `init_from_checkpoint()`
checks config and tokenizer sha, chapter 27), and the masked loss with `labels = -1`
(`cross_entropy(...)`, `tests/test_model.py::test_masked_labels_ignore_index`, chapter 28).
`data/processed/{val,test}.jsonl` keep one JSON object per story — the raw-text form the contract
names as the input for templating.

One correction belongs here because the previous chapter got it wrong and the contract says
otherwise: the reserved rows 5,000–9,999 are held for **Phase 2 evaluation**, not as the source of
the training pairs ("never read by any Phase 1 script, report, or tokenizer sample" is the
contract's wording; `data/manifest.json`'s `row_splits.reserved` is the machine-readable record).
Chapter 27's prose and its self-check have been corrected in this commit; the figure card now reads
"held for phase 2 evaluation". The pair set itself is derived by templating story text from the
corpus, which is why the contract also keeps the per-story `.jsonl` around.

And what a run would actually show is not in the repository at all: `README.md` and `CHANGELOG.md`
both say post-training is future work, out of scope for v0.1. So the honest answer to "what does a
real SFT run show" today is a figure stamped *schematic — not measured* and a list of numbers a
report would have to print.

## The lab

Read the contract on paper, then check it against the repository. No training, no network:

```
grep -n "init-from" tinyllm/train.py | head -5
grep -n "ignore_index" tinyllm/model.py | head -5
python3 -c "import json; d=json.load(open('data/manifest.json')); print(d['row_splits'])"
```

Then write the four lines a Phase 2 report must contain — SFT loss on pairs, SFT loss on held-out
instructions, pretraining val loss before, pretraining val loss after — and next to each the mask
that produced it. If you cannot say which mask produced a number, the number is not reportable
(chapter 28). The exercise has a second half: propose $\lambda$ and the epoch count, and say which
of the two evaluations would move first if $\lambda$ were too large.

## Common misreadings

**Misreading 1 — "the SFT loss is almost zero, so the model is excellent at following
instructions".** The loss is measured on the pairs the model trained on. E4 showed how fast a
small model can drive one window to nearly zero (chapter 11) without becoming better at anything
else; the same arithmetic applies to a pair set seen several times. The evidence that a fine-tune
works is on instructions held out of training (chapter 30's plan), not on its training loss. Driving the training loss to near zero and answering a held-out instruction correctly are two
different things; only the second can serve as the verdict, and the training loss only says the model
has learned those few thousand pairs by heart.

**Misreading 2 — "forgetting means the fine-tune was too long".** Forgetting is a trade-off, not
only an accident of schedule: lowering the learning rate, mixing a small $\lambda$ of pretraining
batches and spending fewer epochs all push it down at the price of a slower SFT side. A report
that prints $\Delta_{\text{forget}}$ lets a reader see the trade; one that does not has hidden it. Chapter 11's dropout is the same kind of trade: give up a little fit for a little generalisation, buy
regularisation with noise. Forgetting is a trade too, just on other sides: the base distribution
rises a little while the answer distribution moves. Neither is a bug; what the report should print
is the price of the trade.

### Self-check

1. Why does an SFT run's training loss fall so fast, and what number should be watched instead?
2. Write $\Delta_{\text{forget}}$ and name the two evaluations whose difference it is.
3. What does the mixing weight $\lambda$ trade off? What would you expect to see in both
   evaluations as it rises?
4. What are the reserved rows for, and why must the training pairs not come from them?
5. Which files does the Phase 1 → Phase 2 contract say Phase 2 adds, and which Phase 1 artifacts
   does it rely on (name at least three)?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| Phase 2 additions | `tinyllm/sft.py`, `scripts/build_sft_data.py`, `configs/sft-c11m.yaml`, v0.2.0 | `TinyLLM-plan` PLAN §6 (Phase 1 → Phase 2 contract) |
| reserved rows (Phase 2 evaluation) | {{num:splits.reserved.stories}} | `data/manifest.json` `row_splits.reserved` |
| val split of the pretraining re-measure | {{num:splits.val.stories}} stories | `data/manifest.json`; chapter 6 |
| the base model's score before any fine-tune | val bpb {{num:era_b.c11m.val_bpb}} | `reports/2026-05-06-compare.md` |
| init point | `--init-from runs/archive/c11m-v0.1.pt` | `tinyllm/train.py`; `README.md` |
| the mask | `cross_entropy(..., ignore_index=-1)` | `tinyllm/model.py`; `tests/test_model.py` |
| what a run would show | schematic, not measured | Figure 29-1; `README.md` roadmap ("out of scope for v0.1") |
| literature | InstructGPT (Ouyang et al. 2022); LIMA (Zhou et al. 2023); SmolLM2/smol-smoltalk (Allal et al. 2025); EWC (Kirkpatrick et al. 2017) | cited in the text |
