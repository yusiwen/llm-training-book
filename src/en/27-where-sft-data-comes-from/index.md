<!--
status: draft
kind: measured
evidence: reports/2026-12-24-sft-bins.md; experiments/E7_sft_contract.py; configs/sft-checklist.yaml; data/manifest.json (sft block); scripts/build_sft_data.py
-->

# 27 · Where SFT data comes from

## The question

Supervised fine-tuning is pretraining on a different window (chapters 5 and 28). So where do the
windows come from — and what makes a source of instruction-response pairs usable?

TinyLLM's Phase 2 data is built now. `scripts/build_sft_data.py` renders the corpus into
templated pairs, records them in the manifest and leaves the reserved rows as the evaluation set;
the fine-tunes that read those pairs are chapters 29 and 38. What this chapter does is make the
design decisions visible — where the pairs come from, how they are filtered, what the licence
allows — and report what the built data actually is.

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
corpus-derived pairs (CDLA-Sharing-1.0), whose held-out set comes from the
{{num:splits.reserved.stories}} reserved rows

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

*Derived from your own corpus.* TinyLLM's Phase 2 does what its roadmap promised: "SFT on C-11M
using template instruction pairs derived from the corpus; the `runs/archive/c11m-v0.1.pt`
checkpoint is the intended starting point." The source of the pairs is the same TinyStories
corpus the base model read (chapter 12), transformed by the template of chapter 26 into questions
and answers. The builder is deterministic: the question is cut out of the story's first sentence
(a subject phrase when one is there, an opening-line quote otherwise) and picked from four fixed
forms with a per-row seed, so nobody writes the questions. The reserved rows 5,000–9,999,
{{num:splits.reserved.stories}} stories that pretraining was not allowed to see (chapter 13), are
kept for the *evaluation* of that fine-tune — never as training pairs. They become the held-out
file: {{num:sft.data.heldout_pairs}} pairs ({{num:sft.data.heldout_scored}} scored tokens, with
{{num:sft.data.heldout_dropped}} of the {{num:splits.reserved.stories}} rows dropped because the
pair does not fit the 512-token window). This is the cheapest option in bytes and the one with the
closest link to the book's own evidence; it is also the one with the narrowest range: a story
tells you what the model can imitate, not that it can answer questions whose answers are nowhere
in the corpus (chapter 25's knowledge point).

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
built TinyLLM pairs apply the length and duplicate rules literally: a response needs at least 64
tokens, the whole turn at most 512, the story is deduplicated by its sha256, and training rows
start at 20,000 so they cannot overlap the reserved block. The first build took 20,000 pairs
({{num:sft.data.scored20k}} scored tokens) from 60,000 candidate rows; the larger variant takes
{{num:sft.data.pairs100k}} pairs ({{num:sft.data.scored100k}} scored tokens) from 320,000
candidates, and carves {{num:sft.data.dev_pairs}} of them into a dev file for tuning. The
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

The build is one script and one block of manifest. `scripts/build_sft_data.py build` writes the
jsonl files and appends the `sft` block to `data/manifest.json` (schema 1; the block sits next to
`row_splits`, whose reserved range `[5000, 10000)` and skipped count
{{num:splits.reserved.stories}} chapter 13 already described). The block records template v
{{num:sft.template.version}} and its sha256, the builder sha256, and for each pair file its
sha256, its volume in pairs and scored tokens, and its source row range. `--check` re-hashes every
file and re-reads every row number, so a jsonl edited after the fact turns the check red. Its
vocabulary is the one template of chapter 26: `tinyllm/sft.py`'s `turn_ids` splits a rendered turn
after the `Assistant:` role pieces, and `make_example` turns the pair into a 512-slot
`(x, labels)` with the prompt masked — the arithmetic is fixed by `tests/test_sft_data.py` and
`tests/test_sft_mask.py`. `tinyllm/model.py`'s `cross_entropy` takes `ignore_index=-1`, the mask
the formula needs; `tinyllm/sft.py` passes it to `--init-from`, which loads
`runs/archive/c11m-v0.1.pt` weights with a fresh optimizer and checks the tokenizer sha before
step 0 (chapter 14's identity rule doing its job).

What the built data does **not** contain is worth saying too: every pair is one turn and one
story; there are no LIMA-style curated tasks, no multi-turn dialogues and no refusal pairs,
because the corpus contains none of those. A pair carries a question derived from its story's
first sentence, so part of the answer is already hinted in the prompt — which is fine for learning
format and is why the held-out loss of chapter 29 lands where it does, but it is not a test of
open-ended question answering.

A real SFT row (three fields) and a real preference row (seven fields) are printed in Appendix I,
§3 and §5.

## The lab

Check the built data off the repository itself — no training, no network:

```
python3 -c "import json; d=json.load(open('data/manifest.json'))['sft']; print(d['train']['pairs'], d['train']['scored_tokens'], d['heldout']['pairs'])"
python3 scripts/build_sft_data.py check
```

The first line prints {{num:sft.data.pairs20k}}, {{num:sft.data.scored20k}},
{{num:sft.data.heldout_pairs}} for the first build; the second re-hashes every file and prints
`sft manifest OK`. Read `scripts/build_sft_data.py`'s filter rules (minimum response length,
512-token window, sha256 de-duplication, row range) and the mask test in
`tests/test_sft_data.py`. The exercise is to decide, on paper: which of the three sources in
Figure 27-1 would you use for TinyLLM's Phase 2, and what would you check before the first step?
A defensible answer names the template (chapter 26, version {{num:sft.template.version}}), the
pair source (training-area stories, row 20,000 and up — not the reserved rows, which are the
evaluation set), the mask (`labels = -1` on the prompt), the init checkpoint (`--init-from
runs/archive/c11m-v0.1.pt`) and the licence of the corpus the pairs were derived from, plus the
contamination check.

A little arithmetic to make the choice concrete. {{num:lit.lima.examples}} pairs of about two
hundred response tokens each is two hundred thousand scored tokens — at this book's batch of 64
by 512, roughly six optimizer steps per epoch (chapter 9's tokens-per-step). The same budget over
{{num:lit.smoltalk.rows}} pairs is a corpus of hundreds of millions of scored tokens. The built
set sits in between: {{num:sft.data.pairs20k}} pairs at {{num:sft.data.scored20k}} scored tokens
is a little over eighty optimizer steps per epoch ({{num:sft.data.scored20k}} divided by 32,768);
the {{num:sft.data.pairs100k}} variant is {{num:sft.data.scored100k}} scored tokens, five times
larger. The {{num:splits.reserved.stories}} reserved rows are not in that sum: they are the
evaluation set (chapter 13 fixed that).

## Common misreadings

**Misreading 1 — "more SFT data is always better".** The two poles in this figure are both
defensible: {{num:lit.lima.examples}} curated pairs unlocked instruction following in LIMA, and
{{num:lit.smoltalk.rows}} synthetic rows are what a sub-1B model's SFT recipe actually used. What
is wrong is treating the size as the only axis. The measured ladder shows its limits: five times
the pairs ({{num:sft.data.pairs20k}} → {{num:sft.data.pairs100k}}) moved the held-out pair loss
from {{num:sft.r0.heldout}} to {{num:sft.d1.heldout}}, and doubling the epochs on the same pairs
made the dev loss worse (chapter 29). And a hundred thousand templated stories teach the story
format and little else (the "derived" source is restricted exactly this way), while a thousand
hand-picked pairs teach the format and the style but cover few tasks.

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
3. Which function in `tinyllm/sft.py` builds a pair's labels, and which test pins prompt masking?
4. Write the two sums of the formula and say what each one tells you about a schedule.
5. A colleague proposes LIMA's {{num:lit.lima.examples}} pairs as the Phase 2 dataset for this
   corpus. Which evaluation (chapter 31) would tell you whether it worked, and what would you hold
   out?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| LIMA: curated examples | {{num:lit.lima.examples}} | Zhou et al. 2023, arXiv:{{num:lit.lima.arxiv}} |
| smol-smoltalk: rows (train + test) | {{num:lit.smoltalk.rows}} (train {{num:lit.smoltalk.train}}) | HuggingFaceTB/smol-smoltalk dataset card, apache-2.0, arXiv:{{num:lit.smoltalk.arxiv}} |
| TinyLLM reserved rows for Phase 2 | {{num:splits.reserved.stories}} | `data/manifest.json` `row_splits.reserved`; `reports/2026-03-21-splits.md` |
| Phase 2 build | SFT on C-11M, template v{{num:sft.template.version}} pairs from the corpus, `--init-from` | `scripts/build_sft_data.py`; `configs/sft-c11m.yaml`; `README.md` Phase 2 section |
| pair files: train 20k / 100k, dev, held-out | {{num:sft.data.pairs20k}} / {{num:sft.data.pairs100k}}; {{num:sft.data.dev_pairs}}; {{num:sft.data.heldout_pairs}} | `experiments/E7_sft_contract.py`; `data/manifest.json` `sft` block |
| scored tokens: 20k / 100k builds; held-out | {{num:sft.data.scored20k}} / {{num:sft.data.scored100k}}; {{num:sft.data.heldout_scored}} | same |
| reserved rows dropped for the window | {{num:sft.data.heldout_dropped}} (from {{num:splits.reserved.stories}} to {{num:sft.data.heldout_pairs}}) | same |
| the mask | `turn_ids`, `make_example`; `cross_entropy(..., ignore_index=-1)` | `tinyllm/sft.py`; `tinyllm/model.py`; `tests/test_sft_mask.py` |
| the init point | `--init-from`, `init_from_checkpoint(..., expected_tokenizer_sha256=...)` | `tinyllm/train.py`; `tinyllm/sft.py` |
| corpus licence | CDLA-Sharing-1.0 (attribution) | `README.md` licence line; chapter 12 |
| run status | built (v0.2.0); SFT runs and results in chapters 29 and 38 | `reports/2026-12-23-sft-c11m.md`; `reports/2026-12-24-sft-d26m-2b-100k.md` |
