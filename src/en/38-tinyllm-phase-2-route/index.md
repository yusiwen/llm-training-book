<!--
status: draft
kind: route
evidence: 2026-12-16 TinyLLM PLAN v1.10 §6
-->

# 38 · TinyLLM Phase 2: the route

## The question

What would Phase 2 of TinyLLM have to add — starting from the finished C-11M checkpoint, on the
corner of the corpus that pretraining was never allowed to read — before a supervised fine-tune in
this repository could be called a measurement?

This is the last chapter of the book and the first that can wear the badge `kind: route`.
**Nothing in it has been run.** TinyLLM stops at its v0.1 release; in the repository's own README
post-training is "future work, out of scope for v0.1", and the contract that fixes what comes next
is one paragraph in `~/git/TinyLLM-plan/PLAN.md` §6 — the Phase 1 → Phase 2 contract, v1.10,
2026-12-16. So this chapter is a route, not a result. It names the three files the contract adds,
the data source, the mask and the lines a report would have to print. It is on the ledger in
Appendix G under the slug `tinyllm-phase-2-route`, which is the string test gate rule G4 runs on a
route chapter; the number test, that no marker in it resolves to a report or an experiment record,
is satisfied here by keeping the prose free of measurements: the only numerals below are small
integers like a row range, a count of positions or a chapter number. The literature behind the
shape of a fine-tune is cited by author and year — Ouyang et al. (2022) for the SFT → reward model
→ PPO pipeline, Zhou et al. (2023) for fine-tuning on a small curated set — and no number is
attributed to either.

## Intuition first

Picture the handover between two shifts in a workshop. The day shift has finished its machine,
tested it and written its report. What it leaves for the night shift is not more product but a
sheet: where the finished machine stands, which box of stock was never opened and is not to be
opened tonight either, a jig already bolted to the bench so that nobody has to build one, and a
short list of exactly the tools that must exist before any material can be cut. The sheet is a
promise about what the workshop can support, not a claim about what the night shift will produce.
If a tool on the list is still missing tomorrow, the sheet is not a lie; the work simply has not
happened.

Figure 38-1 is that sheet drawn as a route: five waypoints down one line, each one a thing the
contract has already made possible, and a stamp beside them that says NOT RUN. The first waypoint
is the C-11M checkpoint, which `train.py` can load with `--init-from` as weights only. The second
is the reserved rows — the block of the test split, rows 5,000–9,999, that no Phase 1 script,
report or tokenizer sample is allowed to touch; the contract keeps it for Phase 2's evaluation.
The third is the templated instruction pair: the story text that `data/processed/` already holds
per line, rendered through the chat template of chapter 26. The fourth is the fine-tune itself
with the labels mask of chapter 28 on the prompt. The fifth is evaluation: the story ruler of
chapter 6 re-measured, then the checklist of chapter 31 on prompts the run never trained on.

<figure>
{{#include ../../../figures/38-1-tinyllm-phase-2-route.en.svg}}
</figure>

Figure 38-1 · Phase 2: the route — the C-11M checkpoint, the reserved rows 5,000–9,999, templated
instruction pairs, SFT with the labels mask and evaluation; a NOT RUN stamp sits beside the list
of the three files the contract adds; **schematic — not measured**

Four expectations belong with those waypoints, and all four are about reading the log correctly
rather than about writing code. First, the SFT loss will fall very low, and that is the design:
a few hundred or a few thousand pairs seen for a handful of epochs is a small dataset, and the
network has the capacity to fit it (chapter 11's overfitting, now on purpose). Second, the loss
is not comparable with the pretraining loss — the mask changes the denominator, and the formula
section works that through. Third, something will be forgotten: re-measuring the pretraining
validation loss after the fine-tune is expected to show a small rise, which is why the contract
keeps a val split and why chapter 29 asks for that number in the report. Fourth, what SFT buys is
format, not knowledge: the model learns when to stop, how to lay out an answer and which style
belongs to a reply rather than a story; it does not learn a fact that was not in its pairs. All
four are predictions from the literature and from the arithmetic of chapters 4 and 28 — none of
them is a TinyLLM result.

## The formula

One line, and the switch is a mask. This is chapter 28's objective written for the pairs Phase 2
would build:

$$ L_{\text{SFT}}(\theta) = -\frac{1}{N}\sum_{i=1}^{N}\frac{1}{|T_i|} \sum_{t \in T_i} \log \pi_\theta\big(y_{i,t} \mid x_i, y_{i,<t}\big) $$

Read every symbol. $\theta$ is the weights being trained; $N$ is the number of pairs; $x_i$ is a
prompt and $y_i$ its target answer; $y_{i,t}$ is the answer's token at position $t$;
$\pi_\theta(y_{i,t} \mid x_i, y_{i,<t})$ is the probability the model gives that token after the
prompt and the earlier answer tokens; $T_i$ is the set of positions the loss is allowed to count.
For pretraining, $T_i$ is every position. For SFT it is the response positions only: the labels
array has $-1$ where the prompt sits, and the loss ignores any position whose label is $-1$. The
network, the cross-entropy and the optimiser do not change. What changes is which positions enter
the average, and the average's denominator.

That denominator is the whole of the comparability problem, so work it on a pair. Take a pair
twelve tokens long: five tokens of prompt, seven of answer. The labels array then has twelve
entries, five of them $-1$; the denominator $|T_i|$ is seven, not twelve. Two things happen at
once and they pull in opposite directions. The five prompt losses leave the sum; and the count
of positions in the denominator drops by five. With the same seven response losses, if the prompt
positions had contributed nothing at all, the reported loss would be exactly twelve-sevenths of a
twelve-position mean; the smaller the prompt's share of the loss, the closer the reported number
sits to that factor. Nothing about the model changed to move the number: only the set $T_i$ did.
That is why an SFT loss can be compared with another SFT loss on the same mask, and never with
the pretraining loss of chapter 6 — the same caution chapter 29 puts first in its list of lines a
report has to print. The toy in chapter 28 shows the same effect on a single sentence; the
arithmetic above is its general form.

Two details of the mismatch are worth naming before they surprise a reader. The last prompt
position's *target* is the first response token, so a pair of twelve tokens has eleven scored
positions rather than twelve unless the first label is masked too — a detail the builder must fix
once and state in the mask line of the report. And a perplexity computed from a masked loss is a
perplexity per answer token, not per token of the text; the moment the two are printed side by
side, the units differ.

## Where to look in TinyLLM

Start with what the contract says is missing. Three paths are named in PLAN §6 and three paths do
not exist:

| Path | What the contract says it must hold | In the checkout today |
|---|---|---|
| `tinyllm/sft.py` | the trainer with the mask, the loop and the report header | absent |
| `scripts/build_sft_data.py` | the pair builder: story text + template → prompt, response, mask | absent |
| `configs/sft-c11m.yaml` | the fine-tune's own config, a new file, not an edit | absent |

Everything they need from Phase 1 exists. `tinyllm/model.py` already carries the masked loss as a
named function; its signature is the contract's item 4:

```python
def cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -1
) -> torch.Tensor:
    """Mean cross-entropy in fp32 over positions where labels != ignore_index."""
```

`tinyllm/train.py` holds the other half: `init_from_checkpoint`, at line 123, is the function the
flag `--init-from` (line 310) calls. Its docstring is "Weights-only initialisation for a new
training run (fresh optimizer, step 0)", it refuses a checkpoint whose architecture or tokenizer
sha256 does not match, and the run prints `INIT_FROM <path> step=0 (weights only)`. Read that
against the contract's "purely additive": the C-11M weights come back, the optimizer state does not,
and the new config file has its own learning rate and epoch count. `tinyllm/evaluate.py` accepts
`--split` with the two choices `val` and `test` and nothing else — no checklist mode, no reserved
split — so the fifth waypoint needs either a new flag or a separate evaluator.

`data/manifest.json` is where the data half of the contract can be read. It has `"schema": 1`,
`row_splits` with `test` at rows 0–4,999 and `reserved` at 5,000–9,999, and
`reserved_rows_skipped` equal to 5,000: the count of rows Phase 1 deliberately never materialised.
Its `tokenizers.tok2048` block records `byte_fallback` true with 256 byte pieces, which is why
instruction text with capitals and punctuation can be encoded at all — without that, the template's
own words would become unknown tokens (chapter 2). What the manifest does not have is an `sft`
block; the contract says Phase 2 appends one, naming the pair file and its hash. `data/processed/`
holds `val.jsonl` and `test.jsonl` — one story per line, the text a template needs. The archive
checkpoint `runs/archive/c11m-v0.1.pt` sits beside its `.sha256` file in the local checkout; it is
untracked, and it is the intended starting point. The README roadmap says so in one line, and then
says post-training is out of scope for v0.1.

## The lab

Four read-only checks in the TinyLLM checkout and one line of arithmetic. None of them trains
anything and none of them reads the reserved rows. The first asks for the three files:

```bash
for f in tinyllm/sft.py scripts/build_sft_data.py configs/sft-c11m.yaml; do test -e "$f" && echo "present $f" || echo "absent $f"; done
```

It prints three absent lines:

```text
absent tinyllm/sft.py
absent scripts/build_sft_data.py
absent configs/sft-c11m.yaml
```

The second reads the manifest — schema, whether an `sft` block exists yet, the two row ranges and
the skipped count:

```bash
python3 -c "import json; m=json.load(open('data/manifest.json')); r=m['row_splits']; print(m['schema'], 'sft' in m, r['test'], r['reserved'], m['reserved_rows_skipped'])"
```

```text
1 False [0, 5000] [5000, 10000] 5000
```

The third looks for the hook the fine-tune will use, and the fourth counts the per-story lines the
template will read:

```bash
grep -n "init-from\|def init_from_checkpoint" tinyllm/train.py
python3 -c "for f in ('data/processed/val.jsonl','data/processed/test.jsonl'): print(f, sum(1 for _ in open(f)))"
```

```text
123:def init_from_checkpoint(
310:        "--init-from", default=None, help="initialise weights from a checkpoint (step 0)"
data/processed/val.jsonl 10000
data/processed/test.jsonl 5000
```

The fifth is the mask arithmetic of the formula section on a twelve-token pair, with no model:

```bash
python3 -c "labels=[-1]*5+[0]*7; print(len(labels), sum(1 for x in labels if x!=-1))"
```

```text
12 7
```

Twelve labels, seven counted. The exercise is to write the header of the report that would make
this chapter measured: the config hash, the manifest sha256, the tokenizer sha256, the checkpoint
sha256, the split it was scored on, and the mask. Then the four lines chapter 29 asks for — SFT
loss on pairs, SFT loss on held-out instructions, pretraining validation loss before and after,
and the mask behind each — plus the number on the reserved rows and the checklist score of
chapter 31. Name one thing the plan's contract does not fix, and be honest about it: it sets no
threshold for the SFT run. The only floor in v1.10 is the pretraining bpb floor for the smallest
config, and it says nothing about a fine-tune; proposing one here would be inventing an acceptance
test, so this chapter does not. The same goes for wall-clock: the contract fixes provenance and
asks for a thermal log on any run longer than thirty minutes, and it gives no duration for the
SFT run — the plan's own words are that Phase 2 is "a later separate phase", with "its own commits
dated after 2026-12-05" and a bump to v0.2.0. What can be said about cost is what the plan does
say: three files, tests and reports, and zero edits to Phase 1 code.

## Three common misreadings

**Misreading 1 — "a route chapter is a chapter that was skipped."** It is the opposite: a route
chapter is the one whose claim is stated precisely enough to be checked by a command. It names the
artifact that is missing, the path where it must appear, and the lines a future report must print.
Appendix G keeps that list, and G4 enforces the two halves of the badge mechanically. A chapter
that merely had nothing to say could not pass either half.

**Misreading 2 — "Phase 2 is a second pretraining run, and the reserved rows are free training
data."** It is a fine-tune from a finished checkpoint: weights loaded, optimizer fresh, a new
config file, and no edit to any Phase 1 module. The reserved block is the opposite of training
data — it is the evaluation set the whole design has been protecting since the splits of
chapter 13, and the one-shot test of rows 0–4,999 has already been spent. Pairs are templated from
story text that already exists per line; if a pair were derived from rows 5,000–9,999, the ruler
for the next stage would be gone before the stage began. The contract says "untouched" for a
reason.

**Misreading 3 — "when the run lands, its loss will drop below the pretraining loss, so it
worked."** A masked mean with a smaller denominator is not on the same scale, and a fine-tune over
a few thousand pairs will drive its own loss very low by fitting the pairs — the overfit chapter 11
taught us to avoid is the goal here. What answers "did it work" is three other numbers: the loss
on instructions the run did not train on, the pretraining validation loss re-measured after the
fine-tune (the price of learning the format), and a checklist score on the reserved rows. Format
is what SFT can buy; knowledge it can only copy from its pairs; and a fluent wrong answer is
learned as faithfully as a right one.

### Self-check

1. Name the three files the contract adds, and the two Phase 1 mechanisms the fine-tune relies on.
   Which of the two does the contract describe as "weights only, fresh optimizer"?
2. A pair has twelve tokens: five prompt, seven answer. How many labels are $-1$, what is the
   denominator, and by what factor at most does the masked mean exceed an all-position mean over
   the same positions?
3. Which rows are reserved, what are they reserved for, and what would go wrong if pairs were
   built from them?
4. What are the four expectations a Phase 2 report has to meet — overfit, comparability,
   forgetting, format versus knowledge — and which one is a prediction that the report's fourth
   line measures?
5. Why can this chapter carry `kind: route` while chapters 27–37 carry `kind: demo`, and what
   would have to exist in TinyLLM before it could carry `kind: measured`?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| the three files Phase 2 adds | `tinyllm/sft.py`, `scripts/build_sft_data.py`, `configs/sft-c11m.yaml` — all absent | `tinyllm/`, `scripts/`, `configs/`; `TinyLLM-plan` PLAN §6 |
| start checkpoint | `runs/archive/c11m-v0.1.pt` + `.sha256`, untracked, kept for Phase 2 | `TinyLLM-plan` PLAN §6 item 3; `reports/2026-11-07-test-once.md` |
| reserved rows | 5,000–9,999 of the test split, untouched by Phase 1, kept for Phase 2 evaluation | `data/manifest.json` (`row_splits.reserved`, `reserved_rows_skipped`); PLAN §6 item 2 |
| tokenizer | `tok2048`, byte fallback, so template text encodes without unknown tokens | `data/manifest.json`; PLAN §6 item 1 |
| masked loss | `cross_entropy(logits, labels, ignore_index=-1)`; `--init-from` loads weights only | `tinyllm/model.py`; `tinyllm/train.py`; PLAN §6 items 3–4 |
| per-story text for pairs | `data/processed/val.jsonl`, `data/processed/test.jsonl`, one story per line | PLAN §6 item 5 |
| manifest | schema 1, no `sft` block yet | `data/manifest.json`; PLAN §6 item 6 |
| run cost | the plan gives no duration; Phase 2 is "a later separate phase", commits after 2026-12-05, v0.2.0 | `TinyLLM-plan` PLAN §1, §6; `README.md` roadmap |
| literature | Ouyang et al. (2022); Zhou et al. (2023) | cited in the text; no numbers quoted from them |