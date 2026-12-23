<!--
status: draft
kind: measured
evidence: reports/2026-12-23-sft-c11m.md; reports/2026-12-23-sft-c11m-100k.md; reports/2026-12-24-sft-d26m-2b-100k.md; reports/2026-12-24-sft-bins.md; configs/sft-checklist.yaml; experiments/E7_sft_contract.py
-->

# 31 · Evaluating after SFT

## The question

The fine-tune is over. How do you know it worked — and how do you know it did not break the
model it started from?

TinyLLM has run SFT and scored an instruction checklist on every run (chapter 29). This chapter
names the two rulers a report needs — the story ruler and the instruction ruler — and then reports
what the implementation and the measured runs actually show. The figure below stays a schematic
of the design; the numbers in the tables are measured.

## Intuition first

A fine-tune is like teaching someone who already reads fluently to fill in a form. Two things
have to be true afterwards: the form is filled correctly, and the person can still read. One exam
cannot grade both. The reading exam tests something that was already there; the form is a new
skill that the old exam never asks about.

The pretraining ruler — validation loss in bits per byte on held-out stories (chapter 6) — is the
reading exam. It averages $-\ln p$ over every position of the story split, so it answers exactly
one question: does the model still assign sensible probability to story text? After SFT that is
worth measuring, because the fine-tune can move the model away from the story distribution; the
change is chapter 29's $\Delta_{\text{forget}}$. But val bpb cannot see the new skill. A story
split contains no role markers, no turn end and no instruction. A model that continues every
story beautifully while ignoring every question gets the same val bpb as one that answers
correctly. The story ruler is blind to the form.

The SFT loss is blind in the other direction. It is an average over response tokens of the pairs
(chapter 28), and chapter 29 explained why it falls fast and stays low whether or not the model
learned anything general. Neither number can judge the fine-tune alone. You need a second ruler:
a held-out instruction checklist, scored item by item.

What goes on that checklist? Three buckets, because three different failures are being counted.
*Format compliance* asks whether the reply wears the template of chapter 26: starts with the
assistant role marker, ends with the turn-end token, contains no second role header, and stops on
its own instead of running to the token budget. This check is mechanical — a tokenizer can answer
it. *Instruction following* asks whether the reply does what the prompt asked. For TinyLLM's
templated story pairs, the prompt asks for a story about a subject; a pass is a story on that
subject, not a continuation of some other story. This needs a rubric. *Off-distribution* counts
what happens on prompts the story corpus cannot answer — the capital of France, why the sky is
blue, list three animals, write Python code. The bucket is modelled on the safety literature's
refusal rate, where a model is trained to decline; in TinyLLM's data there are no refusals to
imitate, so the bucket mostly catches degeneration and story-shaped non-answers and must be read
that way. Counting the three separately matters: a single "pass rate" would give a stray role
marker and an empty answer the same weight. The implemented checklist has
{{num:eval.checklist.prompts}} items — {{num:eval.checklist.format}} format,
{{num:eval.checklist.instruction}} instruction, {{num:eval.checklist.off_distribution}}
off-distribution (E7).

Figure 31-1 draws the two rulers side by side: the checklist as three buckets, and the strip that
val loss on stories can actually see.

<figure>
{{#include ../../../figures/31-1-a-checklist-not-a-loss.en.svg}}
</figure>

Figure 31-1 · A checklist, not a loss — the {{num:eval.checklist.prompts}}-item checklist read as
three buckets (format compliance, instruction following, off-distribution), beside the one thing
val bpb on stories can see: whether the base distribution survived; **schematic**

Two practical rules follow immediately. First, every fine-tuned checkpoint is scored on **both**
axes: the checklist gives the three bucket rates, and a fresh val bpb on the
{{num:splits.val.stories}}-story validation split gives $\Delta_{\text{forget}}$ against the base
checkpoint. Reporting only one axis is how a fine-tune that follows format and forgets stories,
or keeps stories and never follows format, gets called a success. Second, the checklist is scored
on **two models, the same items**: the base checkpoint and the SFT checkpoint, with the same
decoding settings. The base model is not a formality. Chapter 1's fixed sample pack
(`reports/2026-07-25-samples.md`) and the five instruction-shaped prompts of E3
(`facts/experiments/E3.md`) are the qualitative baseline this book already has: asked
`Q: What is the capital of France?` followed by `A:`, C-11M continues with `Quick! He was so
excited to go to the capital...`, and over thirty-two new tokens its probability for the end-of-
turn token never rises above {{num:fig_25_1.eos_p_max}}. That is a base-model row: it fails
format compliance and instruction following, and it does not know when to stop. The measured
checklist was run on the fine-tuned checkpoints only — every SFT report shows
{{num:sft.checklist.pass_rows}} pass rows — so the base-model column is still the E3 baseline,
and scoring the base checkpoint on the same {{num:eval.checklist.prompts}} items is the obvious
next check. Ouyang et al. (2022) make the same point at a larger scale: an instruction-tuned
model is evaluated on prompts it was not trained on, against the base model and against
human-written answers.

## The formula

The checklist and the forgetting measurement are two short averages. For a bucket $b$ with $n_b$
items and per-item pass indicator $p_i \in \\{0, 1\\}$:

$$ r_b = \frac{1}{n_b} \sum_{i=1}^{n_b} p_i, \qquad \Delta_{\text{forget}} = L_{\text{pre}}(\theta_{\text{after}}) - L_{\text{pre}}(\theta_{\text{before}}) $$

Here $b$ ranges over the three buckets — format compliance, instruction following,
off-distribution — and their sizes add up to the {{num:eval.checklist.prompts}}-item checklist:
{{num:eval.checklist.format}} format prompts, {{num:eval.checklist.instruction}} instruction
prompts and {{num:eval.checklist.off_distribution}} off-distribution prompts. $r_b$ is the
bucket's pass rate, a number between 0 and 1. In the second line, $L_{\text{pre}}$ is the
pretraining loss on the story validation split, $\theta_{\text{before}}$ is the base checkpoint
and $\theta_{\text{after}}$ is the fine-tuned one; a positive $\Delta_{\text{forget}}$ means
the base distribution got worse, exactly chapter 29's quantity.

Work one illustration by hand. Suppose a run reports all {{num:eval.checklist.format}} format
items passing, two of the {{num:eval.checklist.instruction}} instruction items passing, and all
{{num:eval.checklist.off_distribution}} off-distribution items passing: $r_{\text{format}} = 1$,
$r_{\text{instruction}} = 2/4 = 1/2$, $r_{\text{off-distribution}} = 1$. Because the three
buckets are equal in size, the pooled rate over all {{num:eval.checklist.prompts}} items is
$(4 + 2 + 4)/12 = 10/12 = 5/6$, exactly the mean of the three bucket rates — and it still cannot
tell you which bucket failed. Chapter 31's first draft proposed buckets of 20, 20 and 10 items,
where pooling hid the weak bucket outright; the implemented checklist makes the buckets equal so
the pooled number is at least interpretable, and reports the three bucket rates anyway. On the
other axis, C-11M's val bpb {{num:era_b.c11m.val_bpb}} and its one-shot test bpb
{{num:test.c11m.bpb}} differ by {{num:test.c11m.bpb_delta}} bpb; A-260K's differ by
{{num:test.a260k.bpb_delta}}. That is the size of a split change with the weights untouched, so a
$\Delta_{\text{forget}}$ is only readable against that scale: the measured runs paid
{{num:sft.r0.delta_forget}} (C-11M) and {{num:sft.s2.delta_forget}} (D-26M 2B) bpb, both far
below the split's own gap.

## Where to look in TinyLLM

The two rulers live in two modules. The story ruler is `tinyllm/evaluate.py`: `evaluate_tokens()`
scores a `TokenizedSplit`, `add_bpb()` turns its loss into bits per byte using the manifest's
token and byte counts, `split_meta_from_manifest()` reads those counts, and the CLI's `--split`
has exactly two choices, `val` and `test`. Nothing there knows what a prompt is. The instruction
ruler is `tinyllm/sft.py`: `evaluate_pairs()` scores the held-out pair file with the masked
cross-entropy — one loss over the reserved rows' responses, the number the reduction is computed
from — and `run_checklist()` greedy-decodes the checklist prompts and applies the three-line rule
(ends with EOS, non-empty, and mentions an expected word when the item has one). The item list is
`configs/sft-checklist.yaml`: {{num:eval.checklist.prompts}} prompts in three buckets of
{{num:eval.checklist.format}} / {{num:eval.checklist.instruction}} /
{{num:eval.checklist.off_distribution}} (E7).

The data side is already divided for the job. `data/manifest.json` records `row_splits` as
`test [0, 5000)`, `reserved [5000, 10000)`, `val [10000, 20000)` and
`train [20000, 2732634)`, with `reserved_rows_skipped` equal to
{{num:splits.reserved.stories}}. The {{num:splits.test.stories}} test rows were scored once, in
`reports/2026-11-07-test-once.md`: the protocol was frozen before training, both A-260K and
C-11M were scored on rows 0–4,999, the numbers were never used for tuning or model selection,
and the report gives test bpb {{num:test.a260k.bpb}} for A-260K and {{num:test.c11m.bpb}} for
C-11M (C-11M test loss {{num:test.c11m.loss}} nats per token, a small positive val-to-test
delta). The {{num:splits.reserved.stories}} reserved rows 5,000–9,999 "remain reserved and were
never read by any Phase 1 script", as the report puts it, and `TinyLLM-plan` PLAN §6 says what
they are for: **Phase 2 evaluation**. They are now materialised as the
{{num:sft.data.heldout_pairs}}-pair held-out file ({{num:sft.data.heldout_dropped}} rows dropped
for the 512-token window): the masked loss on those pairs is the held-out instruction number the
reduction uses. The checklist prompts are a different kind of hold-out — fixed hand-written
prompts from `configs/sft-checklist.yaml`, not templated from any corpus story, so no prompt
shares a story with the training pairs.

Each SFT report carries the checklist as a table — id, bucket, pass yes/no, and the first 120
characters of the output — beside the held-out pair table and the story val re-check with
Δ_forget. In the six reports that include the checklist, every row is a pass
({{num:sft.checklist.pass_rows}} per report). The off-distribution rows are the honest part: the
model returns stories there too (a story about a capital, a story about a blue sky), because the
corpus had none of those forms — which is why the bucket is named off-distribution rather than
refusal.

## The lab

Read the checklist and a report, and recompute one number. No training, no network; run this in
`~/git/TinyLLM`:

```
cat configs/sft-checklist.yaml
python3 -m tinyllm.sft --help
../TinyLLM/.venv/bin/python ../llm-training-book/experiments/E7_sft_contract.py
```

The first shows the {{num:eval.checklist.prompts}} prompts and their buckets; E7 prints the
checklist counts and the pass rows of every SFT report. Open
`reports/2026-12-24-sft-d26m-2b-100k.md`: its checklist table has the 12 items, its held-out
table has the loss and reduction against the C-11M base, and its val section has the story
re-measure with Δ_forget. Recompute the reduction and Δ_forget from the report's own numbers;
then find the three bucket rates (all three are 1 in that run) and say what a single pooled
number would have hidden had one bucket failed.

The exercise that goes with it: score the base checkpoint on the same
{{num:eval.checklist.prompts}} items with `run_checklist()` and compare — the report column for
the base model is still missing (only E3's qualitative baseline exists), so the comparison is a
gap a reader can fill. Then compute $\Delta_{\text{forget}}$ by re-running the story ruler on
the same validation split of {{num:splits.val.stories}} stories. The fixed answer to "what does
val bpb tell you about the checklist?" is: nothing directly — it fills the second axis only, and
the two axes must be read together.

## Common misreadings

**Misreading 1 — "val bpb moved, so the fine-tune worked (or failed)".** Val bpb is the reading
exam. A small rise is $\Delta_{\text{forget}}$: the base distribution paid a price. It says
nothing about whether the format stuck or the instruction was followed; a model can lose bpb on
stories and still pass every format item, or keep its story bpb exactly and answer nothing
correctly. Read the checklist and the re-measured val bpb as two axes, never as one score with a
direction.

**Misreading 2 — "one pass rate is the evaluation".** A single percentage over the whole
checklist hides both the bucket and the item. With the implemented equal buckets the pooled rate
is only the mean of the three bucket rates; two runs with the same overall score can fail on
opposite buckets, and the pooled number cannot tell them apart. Report the per-item pass/fail
vector — which prompts failed and how — and the three bucket rates beside it. A short checklist
is also a smoke test, not a benchmark: with 12 items one item moves a bucket rate by a quarter,
so item-level reporting is the only way to see what changed. This is the same lesson as chapter 24's
memorisation probe: a single summary number can be right while the thing you meant to measure is
not what it measured.

**Misreading 3 — "held-out prompts are uncontaminated by definition".** Held out is a claim about
overlap, and overlap has to be checked. If a checklist prompt is a template over a story that
also appears in a training pair — or a near-duplicate of one — then a pass measures recall of
that story, not instruction following. The contamination check is a filter stage, not a footnote
(chapter 27): compare prompts and responses against the training pairs, drop any hit, and record
that the checklist prompts were derived from the reserved rows 5,000–9,999, which pretraining and
the pair build never read. That is also why the reserved rows exist: not as extra training data,
but so that the Phase 2 evaluation has something the model has never seen.

### Self-check

1. Why can validation bpb on stories not tell you whether the SFT model follows instructions?
   What can it tell you?
2. Name the three buckets of Figure 31-1 and give one thing that counts as a pass in each.
3. Write $r_b$ and $\Delta_{\text{forget}}$, and say which model pair each is measured between.
4. Why must the held-out checklist be scored on both the base model and the SFT model? What does
   E3 report for the base model's end-of-turn probability?
5. What are the reserved rows 5,000–9,999 used for now, and what hold-out argument covers the
   checklist's (hand-written) prompts?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| one-shot test bpb, A-260K / C-11M | {{num:test.a260k.bpb}} / {{num:test.c11m.bpb}} | `reports/2026-11-07-test-once.md` |
| C-11M test loss | {{num:test.c11m.loss}} nats per token | same report |
| val-to-test bpb delta, A-260K / C-11M | {{num:test.a260k.bpb_delta}} / {{num:test.c11m.bpb_delta}} | same report |
| C-11M base val bpb | {{num:era_b.c11m.val_bpb}} | `reports/2026-04-25-c11m.md`; chapter 19 |
| test stories / reserved rows / val stories | {{num:splits.test.stories}} / {{num:splits.reserved.stories}} / {{num:splits.val.stories}} | `data/manifest.json`; `reports/2026-03-21-splits.md` |
| reserved rows 5,000–9,999 | never read by any Phase 1 script; materialised as the {{num:sft.data.heldout_pairs}}-pair held-out file | `reports/2026-11-07-test-once.md`; `TinyLLM-plan` PLAN §6; `experiments/E7_sft_contract.py` |
| held-out pair loss, base → R0 / D1 / S2 | {{num:sft.base.heldout}} → {{num:sft.r0.heldout}} / {{num:sft.d1.heldout}} / {{num:sft.s2.heldout}} | `reports/2026-12-24-sft-bins.md`; chapter 29 |
| checklist (three buckets) | {{num:eval.checklist.prompts}} = {{num:eval.checklist.format}} + {{num:eval.checklist.instruction}} + {{num:eval.checklist.off_distribution}} | `configs/sft-checklist.yaml`; `experiments/E7_sft_contract.py` |
| checklist pass rows (every SFT report) | {{num:sft.checklist.pass_rows}} | `experiments/E7_sft_contract.py`; the reports' tables |
| Δ_forget: R0 / λ=0.1 / S2 | {{num:sft.r0.delta_forget}} / {{num:sft.lambda1.delta_forget}} / {{num:sft.s2.delta_forget}} bpb | `reports/2026-12-23-sft-c11m.md`; `-lambda01.md`; `reports/2026-12-24-sft-d26m-2b-100k.md` |
| base model end-of-turn probability (E3) | max {{num:fig_25_1.eos_p_max}} over 32 steps | `facts/experiments/E3.md` |
| story ruler | `evaluate_tokens()`, `add_bpb()`, `--split val\|test` | `tinyllm/evaluate.py` |
| instruction rulers | `evaluate_pairs()` (held-out pair loss), `run_checklist()`, `configs/sft-checklist.yaml` | `tinyllm/sft.py`; `configs/sft-checklist.yaml` |
| literature | InstructGPT (Ouyang et al. 2022); LIMA (Zhou et al. 2023) | cited in the text |
