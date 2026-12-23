<!--
status: draft
kind: demo
evidence: — (literature)
-->

# 31 · Evaluating after SFT

## The question

The fine-tune is over. How do you know it worked — and how do you know it did not break the
model it started from?

This is a literature chapter — **not run here**. TinyLLM has not run SFT, no instruction checklist
has been scored, and the figure is a schematic, not a measurement. What this chapter can do is
name the evaluations a Phase 2 report would need, and point at the one held-out evaluation the
repository can already compute.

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
planned templated story pairs, the prompt asks for a story about a subject; a pass is a story on
that subject, not a continuation of some other story. This needs a rubric and a reader (or two).
*Refusal rate* counts replies that decline, deflect or collapse: an empty answer, a repeated
token loop, a role header where the answer should be, a sentence that stops mid-word. The word
"refusal" comes from the safety literature, where a model is trained to decline; in TinyLLM's
planned data there are no refusals to imitate, so the bucket mostly catches degeneration and
must be read that way. Counting the three separately matters: a single "pass rate" would give a
stray role marker and an empty answer the same weight.

Figure 31-1 draws the two rulers side by side: the checklist as three buckets, and the strip that
val loss on stories can actually see.

<figure>
{{#include ../../../figures/31-1-a-checklist-not-a-loss.en.svg}}
</figure>

Figure 31-1 · A checklist, not a loss — the {{num:eval.checklist.prompts}}-prompt checklist read as
three buckets (format compliance, instruction following, refusal rate), beside the one thing val
bpb on stories can see: whether the base distribution survived; **schematic, not measured**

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
format compliance and instruction following, and it does not know when to stop. The SFT model
must be run on the same prompts and scored item by item; the improvement that matters is the
difference between the two columns, not the SFT column alone. Ouyang et al. (2022) make the same
point at a larger scale: an instruction-tuned model is evaluated on prompts it was not trained
on, against the base model and against human-written answers, because the training loss does not
say which of them is better.

## The formula

The checklist and the forgetting measurement are two short averages. For a bucket $b$ with $n_b$
items and per-item pass indicator $p_i \in \\{0, 1\\}$:

$$ r_b = \frac{1}{n_b} \sum_{i=1}^{n_b} p_i, \qquad \Delta_{\text{forget}} = L_{\text{pre}}(\theta_{\text{after}}) - L_{\text{pre}}(\theta_{\text{before}}) $$

Here $b$ ranges over the three buckets — format compliance, instruction following, refusal — and
their sizes add up to the {{num:eval.checklist.prompts}}-prompt checklist:
{{num:eval.checklist.format}} format prompts, {{num:eval.checklist.instruction}} instruction
prompts and {{num:eval.checklist.refusal}} refusal prompts. $r_b$ is the bucket's pass rate, a
number between 0 and 1. In the second line, $L_{\text{pre}}$ is the pretraining loss (the val bpb
of chapter 6) on the story validation split, $\theta_{\text{before}}$ is the base checkpoint and
$\theta_{\text{after}}$ is the fine-tuned one; a positive $\Delta_{\text{forget}}$ means the base
distribution got worse, exactly chapter 29's quantity.

Work one illustration by hand; it is arithmetic, not a measurement, because no checklist has been
scored. Suppose a run reports all {{num:eval.checklist.format}} format prompts passing,
16 of the {{num:eval.checklist.instruction}} instruction prompts passing, and 4 of the
{{num:eval.checklist.refusal}} refusal prompts passing. Then $r_{\text{format}} = 1$,
$r_{\text{instruction}} = 16/20 = 4/5$ and $r_{\text{refusal}} = 4/10 = 2/5$. The single number
over all {{num:eval.checklist.prompts}} items is $(20 + 16 + 4)/50 = 40/50 = 4/5$ — the same
value as the instruction bucket — and it hides that refusal is the weak one. On the other axis,
C-11M's val bpb {{num:era_b.c11m.val_bpb}} and its one-shot test bpb {{num:test.c11m.bpb}}
differ by {{num:test.c11m.bpb_delta}} bpb; A-260K's differ by {{num:test.a260k.bpb_delta}}.
That is the size of a split change with the weights untouched, so a $\Delta_{\text{forget}}$ is
only readable against that scale. A rise smaller than the split's own gap is not a verdict.

## Where to look in TinyLLM

The story ruler lives in `tinyllm/evaluate.py`. `evaluate_tokens()` scores a `TokenizedSplit`,
`add_bpb()` turns its loss into bits per byte using the manifest's token and byte counts,
`split_meta_from_manifest()` reads those counts, and the CLI's `--split` has exactly two choices,
`val` and `test`. Nothing in the module knows what a prompt is: there is no template, no
completion, no per-item pass/fail, and no place to put a bucket. A search for the words
`instruction`, `checklist` and `pass_rate` anywhere in `tinyllm/` finds nothing, and there is no
`sft.py` in the package. The instruction ruler does not exist yet; the story ruler is the only
evaluation code that does.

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
they are for: **Phase 2 evaluation**. That is the natural home of a held-out instruction
checklist once pairs exist. The pairs themselves would be derived by templating corpus text, so
an evaluation prompt templated from a reserved story is held out from the pairs by construction —
and the overlap check is what proves it.

The rest of the pieces are the ones earlier chapters already read. `tinyllm/model.py`'s
`generate()` accepts a prompt prefix and `cross_entropy(..., ignore_index=-1)` takes the label
mask, so a Phase 2 evaluation script has the two mechanisms it needs. `tinyllm/sample.py` and
`reports/2026-07-25-samples.md` fix a six-prompt pack and two decoders — the qualitative baseline
for any before/after comparison. `TinyLLM-plan` PLAN §6 lists what Phase 2 adds: `tinyllm/sft.py`,
`scripts/build_sft_data.py`, `configs/sft-c11m.yaml`, tests and reports. It names no evaluation
checklist, no `--instruction-split`, and no pass/fail format. The checklist in this chapter is a
proposal for that report, not an artifact that exists.

## The lab

Read the split map off the manifest and confirm that no instruction evaluator exists. No
training, no network; run this in `~/git/TinyLLM`:

```
python3 -c "import json; d=json.load(open('data/manifest.json')); print(d['row_splits']['test'], d['row_splits']['reserved'], d['reserved_rows_skipped'])"
grep -rni "instruction\|checklist\|pass_rate" tinyllm/ | wc -l
grep -n 'choices=\["val", "test"\]' tinyllm/evaluate.py
```

It prints `[0, 5000] [5000, 10000] 5000`, then `0`, then the `--split` line at
`tinyllm/evaluate.py` line 183. The first line is the row map in machine-readable form; the
second is the count of files in the package that mention an instruction evaluation; the third is
the whole of what `tinyllm/evaluate.py` can choose to score.

Now build the checklist on paper, because that is the exercise. Take the
{{num:eval.checklist.prompts}} prompts in three buckets:
{{num:eval.checklist.format}} format-compliance prompts, {{num:eval.checklist.instruction}}
instruction-following prompts and {{num:eval.checklist.refusal}} refusal prompts. For each bucket
write one sentence saying what "pass" means, and make it checkable; for format compliance, name
the exact tokens of chapter 26's template. Then score two models on the same items — the base
C-11M checkpoint and the hypothetical SFT checkpoint — and present the result as a per-item table
(prompt, base pass/fail, SFT pass/fail, note) plus the three bucket rates. In the table, mark
where each prompt came from and run the contamination check: no prompt may share a story or a
near-duplicate with the training pairs, which is why the prompts are drawn from the reserved
rows 5,000–9,999 and not from the corpus rows the pairs were templated from. Finally, compute
$\Delta_{\text{forget}}$ by re-running the story ruler on the same validation split of
{{num:splits.val.stories}} stories. The fixed answer to "what does val bpb tell you about the
checklist?" is: nothing directly — it fills the second axis only, and the two axes must be read
together.

## Three common misreadings

**Misreading 1 — "val bpb moved, so the fine-tune worked (or failed)".** Val bpb is the reading
exam. A small rise is $\Delta_{\text{forget}}$: the base distribution paid a price. It says
nothing about whether the format stuck or the instruction was followed; a model can lose bpb on
stories and still pass every format item, or keep its story bpb exactly and answer nothing
correctly. Read the checklist and the re-measured val bpb as two axes, never as one score with a
direction.

**Misreading 2 — "one pass rate is the evaluation".** A single percentage over the whole
checklist hides both the bucket and the item. In the worked example the overall rate is the same
as the instruction bucket, while refusal is at two fifths; two runs with the same overall score
can fail on opposite buckets. Report the per-item pass/fail vector — which prompts failed and
how — and the three bucket rates beside it. A short checklist is also a smoke test, not a
benchmark: with 50 items one item moves the overall rate by two percentage points, so item-level
reporting is the only way to see what changed. This is the same lesson as chapter 24's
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
5. What are the reserved rows 5,000–9,999 for, and how does drawing checklist prompts from them
   prevent contamination?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| one-shot test bpb, A-260K / C-11M | {{num:test.a260k.bpb}} / {{num:test.c11m.bpb}} | `reports/2026-11-07-test-once.md` |
| C-11M test loss | {{num:test.c11m.loss}} nats per token | same report |
| val-to-test bpb delta, A-260K / C-11M | {{num:test.a260k.bpb_delta}} / {{num:test.c11m.bpb_delta}} | same report |
| C-11M base val bpb | {{num:era_b.c11m.val_bpb}} | `reports/2026-04-25-c11m.md`; chapter 19 |
| test stories / reserved rows / val stories | {{num:splits.test.stories}} / {{num:splits.reserved.stories}} / {{num:splits.val.stories}} | `data/manifest.json`; `reports/2026-03-21-splits.md` |
| reserved rows 5,000–9,999 | never read by any Phase 1 script; held for Phase 2 evaluation | `reports/2026-11-07-test-once.md`; `TinyLLM-plan` PLAN §6 |
| base model end-of-turn probability (E3) | max {{num:fig_25_1.eos_p_max}} over 32 steps | `facts/experiments/E3.md` |
| proposed checklist (three buckets) | {{num:eval.checklist.prompts}} = {{num:eval.checklist.format}} + {{num:eval.checklist.instruction}} + {{num:eval.checklist.refusal}} | this chapter's design; not run |
| story ruler | `evaluate_tokens()`, `add_bpb()`, `--split val\|test` | `tinyllm/evaluate.py` |
| instruction evaluator | none — the grep returns 0 files; no `sft.py` | `tinyllm/` |
| literature | InstructGPT (Ouyang et al. 2022); LIMA (Zhou et al. 2023) | cited in the text |
