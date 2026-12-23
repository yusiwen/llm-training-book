<!--
status: draft
kind: demo
evidence: — (literature)
-->

# 27 · Where SFT data comes from

## The question

Supervised fine-tuning is pretraining on a different window (chapters 5 and 28). So where do the
windows come from — and what makes a source of instruction-response pairs usable?

This chapter is a route chapter: it cites sources and states their contracts; **it is not run
here**. TinyLLM's Phase 2 data has not been built, and no model in this book was fine-tuned. What
this chapter can do is make the design decisions visible, with the parts that *do* exist in the
repository.

## Intuition first

Three questions decide the data, and they are independent: where the pairs come from, how they are
filtered, and what the licence allows. Figure 27-1 draws the pipeline and three real sources
beside each other.

<figure>
{{#include ../../../figures/27-1-where-sft-data-comes-from.en.svg}}
</figure>

Figure 27-1 · Where SFT data comes from: raw source → filter & format → instruction pairs, with
three sources side by side — LIMA's {{num:lit.lima.examples}} human-curated examples,
HuggingFaceTB/smol-smoltalk's {{num:lit.smoltalk.rows}} synthetic rows (apache-2.0), and TinyLLM's
{{num:splits.reserved.stories}} reserved rows (CDLA-Sharing-1.0, Phase 2, not run)

*Human-curated.* LIMA (Zhou et al., 2023) trained a 65B model on {{num:lit.lima.examples}}
carefully chosen prompts and responses and found that this was enough to unlock instruction
following — the "less is more" result. The lesson is not "you only need a thousand examples for
anything"; it is that the marginal value of the *first* thousand well-chosen pairs is enormous:
they teach the format and the response style, which is what chapter 25 said the base model is
missing. Curating them means one person (or one rubric) judged every pair.

*Synthetic.* smol-smoltalk is the open example in this book's reference list: {{num:lit.smoltalk.rows}}
conversation rows generated with teacher models, built for sub-1B models by the SmolLM2 authors
and released as apache-2.0. Its point is the opposite pole from LIMA: quantity is cheap when a
teacher model generates the answers, and a small model needs many format examples to learn a
format. It is also the source with the most licence clarity in this figure, which is a design
feature, not a coincidence: synthetic data can be generated under terms its authors can state.

*Derived from your own corpus.* TinyLLM's roadmap says it plainly: Phase 2 is "SFT on C-11M using
template instruction pairs derived from the corpus; the `runs/archive/c11m-v0.1.pt` checkpoint is
the intended starting point." The source of the pairs is the same TinyStories corpus the base
model read (chapter 12), transformed by a template into questions and answers — while the reserved rows
5,000–9,999, {{num:splits.reserved.stories}} stories that pretraining was not allowed to see
(chapter 13), are kept for the *evaluation* of that fine-tune (the Phase 1 → Phase 2 contract
in `TinyLLM-plan` PLAN §6), not as its training pairs. This is the cheapest option in bytes and the one with the closest link to the book's
own evidence; it is also the one with the narrowest range: a story tells you what the model can
imitate, not that it can answer questions whose answers are nowhere in the corpus (chapter 25's
knowledge point).

A pair does not have to be one turn. A conversation is a list of messages — smol-smoltalk's
`messages` column has conversations from 2 to 58 messages long — and a multi-turn template
repeats the role block once per turn (chapter 26's format applied k times), with the mask scoring
every assistant turn and skipping every user turn. Multi-turn data costs more per example (more
roles to pay for) and teaches more (dialogues where the second answer depends on the first), which
is why synthetic conversation sets are usually multi-turn: a teacher model can generate a
follow-up trivially, a human curator cannot do it 460,000 times. For TinyLLM's Phase 2, derived
from stories, the natural unit is a single question and a single story as the answer: one turn,
one response, the cheapest shape.

Two design choices sit before the filter stage, and both are visible in the sources' own cards.
The first is *who wrote the response*: a person (LIMA), a teacher model (smol-smoltalk), or the
corpus itself turned into a question (TinyLLM's plan). The second is *what the question covers*:
tasks, open conversation, or story generation. A hand-curated set optimises coverage per example
and is small; a synthetic set optimises format coverage and is large; a corpus-derived set
optimises licence and alignment with the base model's own data (the model already reads the
corpus, so a templated story is a response it can imitate) at the price of task diversity.

The *filter* stage is where these sources become equal. Every source needs the same checks before
its rows count as pairs: role alternation (the template of chapter 26, exactly, on both sides of
fine-tuning), length (too short carries no response, too long busts the 512-token window),
duplicates and near-duplicates (a repeated pair is an over-weighted pair), contamination against
the evaluation splits (a pair that contains a val story is a leak) and the licence column. The
last one is not bookkeeping: the corpus TinyLLM's pairs are derived from is CDLA-Sharing-1.0 —
attribution required — while smol-smoltalk is apache-2.0. A pair carries its source's licence into
the fine-tuned model's distribution, and that is a decision someone has to make before training,
not after.

Quality filters come in two flavours and it is worth knowing which one a pipeline uses. Heuristic
filters are cheap and checkable: minimum and maximum length, role alternation, duplicates, and
contamination against the evaluation splits. Model-based filters (a judge model scoring responses
for helpfulness or correctness) are expensive, themselves biased by whatever judge you use, and
hard to reproduce — and they are also how "quality" is defined when the source is synthetic. For
a one-turn, corpus-derived set like TinyLLM's Phase 2, the heuristics are the whole filter: the
response is a story that already passed the corpus's own cleaning (chapter 12), the template is
fixed (chapter 26), and the contamination risk is controlled by construction — the reserved rows
were never in pretraining.

## The formula

An SFT dataset is a list of pairs plus a mask (chapter 28). Counting what it actually trains on
is three sums:

$$ N\_{\text{scored}} = \sum\_{i=1}^{n\_{\text{pairs}}} \left(|\text{prompt}\_i| \\, 0 + |\text{response}\_i|\right), \qquad \text{epochs} = \frac{\text{steps} \times \text{batch} \times \text{block}}{N\_{\text{scored}}} $$

The first sum is the mask in arithmetic: prompt tokens contribute nothing, response tokens count
once each. The second is the same budget arithmetic as pretraining (chapter 9) with the corpus
replaced by the scored tokens — and it is why pair length matters: 1,000 examples of 200 response
tokens are 200,000 scored tokens, a few steps at these batch sizes, so a LIMA-scale run is a
small number of epochs and the risk is **overfitting the pairs**, not under-training (chapter 29
shows the SFT-loss-dives diagnosis). {{num:lit.smoltalk.rows}} rows of a few hundred tokens each is
a corpus of hundreds of millions of scored tokens — the other direction entirely, where one or
two epochs is the normal schedule.

What the data cannot do is change the *form* of the loss: it is still $-\ln p$ over the response
positions, still estimated by counts in the pairs. Data whose responses are all one style teaches
one style; data whose responses never say "I don't know" cannot teach the model to say it. That
is why the licence and provenance columns in Figure 27-1 sit beside the sizes: they constrain
what you are allowed to put into the sum.

## Where to look in TinyLLM

Three things exist and one does not. `README.md`'s roadmap carries the Phase 2 sentence quoted
above; the same file's data note states the split — "rows 0-4,999 test, 5,000-9,999 reserved for
Phase 2, 10,000-19,999 val, 20,000+ train" — and `data/manifest.json` records it as machine data:
`row_splits.reserved = [5000, 10000)` with `reserved_rows_skipped` {{num:splits.reserved.stories}}
(chapter 13). `tinyllm/model.py`'s `cross_entropy` takes `ignore_index=-1` — the mask the SFT
formula needs is already in the loss — and `tests/test_model.py::test_masked_labels_ignore_index`
pins it: labels set to -1 on a prefix leave the loss unchanged by those positions (chapter 28's
E6 toy is the arithmetic side of the same fact). `tinyllm/train.py` has `--init-from` and
`init_from_checkpoint()`, which loads a checkpoint's weights and checks the config and the
tokenizer sha before letting it start at step 0 — that is the Phase 2 entry point, and it refuses
a tokenizer mismatch (chapter 14's identity rule doing its job).

What does **not** exist: any instruction pairs, any template function, any `sft.py`, and any
Phase 2 report. The repository is honest about it — "out of scope for v0.1" is the README's own
wording. This chapter therefore describes a plan with a contract, which is exactly what a route
chapter is allowed to be, and why nothing in its table has an experiment behind it.

## The lab

Read the contract off the repository itself — no training, no network:

```
python3 -c "import json; d=json.load(open('data/manifest.json')); print(d['row_splits']['reserved'], d['reserved_rows_skipped'])"
```

It prints the reserved range and how many rows were skipped; then read the roadmap in `README.md`
and the mask test in `tests/test_model.py`. The exercise is to decide, on paper: which of the
three sources in Figure 27-1 would you use for TinyLLM's Phase 2, and what would you check before
the first step? A defensible answer names the template (chapter 26), the pair source (template pairs derived
from the corpus, not the reserved rows — those are the Phase 2 evaluation set), the mask (`labels = -1` on the prompt), the init checkpoint (`--init-from
runs/archive/c11m-v0.1.pt`) and the licence of the corpus the pairs were derived from, plus the contamination check.

A little arithmetic to make the choice concrete. {{num:lit.lima.examples}} pairs of about two
hundred response tokens each is two hundred thousand scored tokens — at this book's batch of 64
by 512, roughly six optimizer steps per epoch (chapter 9's tokens-per-step). The same budget over
{{num:lit.smoltalk.rows}} pairs is a corpus of hundreds of millions of scored tokens. A pair set
derived from the training-area stories sits in between: a few thousand pairs, each an instruction plus
a story of about two hundred response tokens, is a few hundred thousand to a few million scored
tokens — small enough to epoch several times, big enough that a few hundred steps does not cover it.
The {{num:splits.reserved.stories}} reserved rows are not in that sum: they are the evaluation set
(chapter 13 fixed that).

## Common misreadings

**Misreading 1 — "more SFT data is always better".** The two poles in this figure are both
defensible: {{num:lit.lima.examples}} curated pairs unlocked instruction following in LIMA, and
{{num:lit.smoltalk.rows}} synthetic rows are what a sub-1B model's SFT recipe actually used. What
is wrong is treating the size as the only axis: a hundred thousand templated stories teach the
story format and little else (the "derived" source is restricted exactly this way), while a
thousand hand-picked pairs teach the format and the style but cover few tasks.

**Misreading 2 — "synthetic data is free".** It is cheap to generate and it is not free of
constraints: the teacher model's terms apply, the teacher's mistakes become the student's habits,
and the pairs can leak into a benchmark you meant to hold out (contamination is a filter stage,
not a footnote). smol-smoltalk's apache-2.0 licence is part of its value; a synthetic set with no
stated licence has no licence column you can fill in.

**Misreading 3 — "our own corpus is ours to reuse".** TinyLLM's corpus is
`karpathy/tinystories-gpt4-clean`, and the repository's licence line is "Dataset: TinyStories
family, CDLA-Sharing-1.0 (attribution required)" — reusing it for pairs still carries the
attribution. The reserved rows exist so that Phase 2 evaluation has a clean ruler pretraining never
touched — they are not the source of the training pairs: pairs come from training-area stories,
while the reserved rows never entered pretraining, which is what keeps the held-out-instruction
evaluation free of memorisation (chapter 24's probe measures that memorisation on the training side).

### Self-check

1. Name the three sources in Figure 27-1 and one property each that the other two do not have.
2. What are the {{num:splits.reserved.stories}} reserved rows kept for, and why must a pair set not
   be drawn from them?
3. Which line in `tinyllm/` implements the mask, and which test pins it?
4. Write the two sums of the formula and say what each one tells you about a schedule.
5. A colleague proposes LIMA's {{num:lit.lima.examples}} pairs as the Phase 2 dataset. Which
   chapter's evaluation (chapters 29–30's plan) would tell you whether it worked, and what would
   you hold out?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| LIMA: curated examples | {{num:lit.lima.examples}} | Zhou et al. 2023, arXiv:{{num:lit.lima.arxiv}} |
| smol-smoltalk: rows (train + test) | {{num:lit.smoltalk.rows}} (train {{num:lit.smoltalk.train}}) | HuggingFaceTB/smol-smoltalk dataset card, apache-2.0, arXiv:{{num:lit.smoltalk.arxiv}} |
| TinyLLM reserved rows for Phase 2 | {{num:splits.reserved.stories}} | `data/manifest.json` `row_splits.reserved`; `reports/2026-03-21-splits.md` |
| Phase 2 plan | SFT on C-11M, template pairs from the corpus, `--init-from` checkpoint | `README.md` roadmap |
| the mask | `cross_entropy(..., ignore_index=-1)` | `tinyllm/model.py`; `tests/test_model.py::test_masked_labels_ignore_index` |
| the init point | `--init-from`, `init_from_checkpoint()` | `tinyllm/train.py` |
| corpus licence | CDLA-Sharing-1.0 (attribution) | `README.md` licence line; chapter 12 |
| run status | not run here — Phase 2 is "out of scope for v0.1" | `README.md`; `PLAN.md` §6 |
