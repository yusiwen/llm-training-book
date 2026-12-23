<!--
status: draft
kind: demo
evidence: 2026-11-07 one-shot test report
-->

# 13 · Splits and the one-shot test

## The question

If a held-out set is what proves the model learned to predict, what stops the held-out set from
quietly becoming just another thing the model was tuned on?

## Intuition first

Think of the exam you are not allowed to see until the course is over. You practise on the
exercises you have (chapter 11's training split), you check yourself against a practice paper
you can look at as often as you like (the validation split), and one sealed paper is opened at
the end, once, and decides the grade (the test split). That order is the whole idea. Peek at the
sealed paper during term, revise in its direction, and it stops being an exam: it becomes a very
expensive practice paper, and the grade stops measuring what the course taught.

TinyLLM's second corpus, karpathy's gpt4-clean stories, is split by **row index**, and the ranges
were frozen on 2026-03-21 before any model saw the data. Figure 13-1 draws the map. The file has
{{num:splits.total.rows}} rows, and the four ranges tile it without a gap or an overlap:

| split | rows | stories |
|---|---|---|
| test | {{num:splits.row.origin}}–{{num:splits.test.end}} | {{num:splits.test.stories}} |
| reserved | {{num:splits.reserved.start}}–{{num:splits.reserved.end}} | {{num:splits.reserved.stories}} |
| val | {{num:splits.val.start}}–{{num:splits.val.end}} | {{num:splits.val.stories}} |
| train | {{num:splits.train.start}}–{{num:splits.train.end}} | {{num:splits.train.stories}} |

Figure 13-1 shows the same four blocks as one bar, then enlarges the head of the file.

<figure>
{{#include ../../../figures/13-1-row-map.en.svg}}
</figure>

Figure 13-1 · the row map — the {{num:splits.total.rows}} gpt4-clean rows split into test,
reserved, val and train, with the first {{num:splits.head.rows}} rows enlarged

The bar makes one fact hard to miss: the whole evaluation apparatus — test, reserved and
validation together — sits in the first {{num:splits.head.rows}} rows of the file, about
{{num:splits.head.share}}% of it. The other {{num:splits.train.share}}% is train
({{num:splits.train.stories}} stories, {{num:splits.train.bytes}} bytes). Two splits in that head
are rulers. The **validation set** is the working ruler: {{num:splits.val.stories}} stories,
{{num:splits.val.bytes}} bytes, read after every checkpoint, every setting, every sweep, and used
to decide which run wins. That is allowed — it is what a validation set is for — but each read
spends it a little, because a decision shaped by its number makes that number a slightly
optimistic description of the model (chapter 11's overfitting pressure). The **test set** is the
one ruler that is never used to decide anything: {{num:splits.test.stories}} stories,
{{num:splits.test.bytes}} bytes, scored once in the report of 2026-11-07.

There is a fourth block in the table, and it is unusual enough to say plainly. Rows 5,000–9,999
are **reserved**: counted, skipped, and never written to a Phase 1 processed file.
`scripts/prep_corpus.py` reads the parquet in order and, at those rows, increments a counter and
continues, with the comment `# Phase 2 reserve: never materialised in Phase 1`. Phase 2's SFT
evaluation gets its own untouched stories because Phase 1 spent none of them. The report puts it
as one sentence: rows 5,000–9,999 "remain reserved and were never read by any Phase 1 script."
Phase 2 has since read them, through a separate script (`scripts/build_sft_data.py`) and never
into a training file: the {{num:splits.reserved.stories}} rows become {{num:sft.data.heldout_pairs}}
held-out pairs ({{num:sft.data.heldout_dropped}} dropped for the 512-token window; chapter 27).

The second figure is the rule as a timeline. Training reads train rows freely; every selection
decision reads val; the test block is opened exactly once, on 2026-11-07, and its number was
recorded for both models in the same report. Figure 13-2 also shows what that one opening said:
val bpb and test bpb for each model, and the gap between them.

<figure>
{{#include ../../../figures/13-2-touched-once.en.svg}}
</figure>

Figure 13-2 · touched once — train rows are read throughout, val decides, and the test block is
opened once; beneath it the val-to-test bpb pair for A-260K and C-11M

What does a one-shot test report look like? The report of 2026-11-07 opens with the protocol
in bold: frozen before training, scored once here for both models, never used for tuning or
model selection, selection used val rows 10,000–19,999. It then prints one row per model. A-260K
scores test loss {{num:test.a260k.loss}} nats per token, perplexity {{num:test.a260k.ppl}} and
**test bpb {{num:test.a260k.bpb}}** on {{num:test.a260k.scored_targets}} scored targets in
{{num:test.a260k.windows}} windows. C-11M scores test loss {{num:test.c11m.loss}}, perplexity
{{num:test.c11m.ppl}} and **test bpb {{num:test.c11m.bpb}}** on {{num:test.c11m.scored_targets}}
scored targets in {{num:test.c11m.windows}} windows. Both ran on the same GPU on the same day:
fp32 evaluation of the bf16-trained weights, with each model's own tokenizer — `tok512` for
A-260K, `tok2048` for C-11M — which is why the token counts differ
({{num:splits.test.tokens}} vs {{num:test.c11m.tokens}}) while the byte count
({{num:splits.test.bytes}}) is the same for both. Bits per byte is the number that survives that
difference; raw token loss does not (chapter 6).

Now the gap. A-260K's validation bpb was {{num:era_b.a260k_clean.val_bpb}}; on test it is
{{num:test.a260k.bpb}}, a difference of {{num:test.a260k.bpb_delta}} bpb. C-11M's validation bpb
was {{num:era_b.c11m.val_bpb}}; on test it is {{num:test.c11m.bpb}}, a difference of
{{num:test.c11m.bpb_delta}} bpb. Both gaps are small and positive: the test stories were a
little harder for the selected models than the validation stories were. That is the shape you
want. A large positive gap would mean the validation score was an optimist — selection had
fitted val's particular noise. A negative gap is possible too, and is not a win; with only
{{num:splits.test.stories}} test stories it can simply be sampling luck. The size of these two
gaps is the scale against which any later "the model changed" story has to be read.

And the headline: C-11M's test bpb {{num:test.c11m.bpb}} is below the {{num:era_a.gate.bpb_target}}
gate, as its validation number predicted; A-260K's {{num:test.a260k.bpb}} is above it by design,
because the small baseline was never expected to clear a gate set for the 11M model. The release
gate report records the row as a single line: "one-shot test protocol — PASS — rows 0–4,999
scored once for A-260K and C-11M; rows 5,000–9,999 untouched."

Why not simply use the validation set for the headline and skip test? Because the validation set
is not a neutral observer — it took part in every choice the model is. You chose the learning
rate, the number of steps, the dropout, which checkpoint to keep, by looking at val. Even with
the best intentions, the reported val number of the chosen checkpoint is the winner of many
comparisons. Test is the one number that no choice was allowed to see. That is also why test is
smaller than val: it only has to be read once, and {{num:splits.test.stories}} stories are enough
to pin a bpb to a few thousandths (the two deltas here are of that order); val has to be large
enough to rank runs without too much noise.

Contamination is the other half of the discipline, and it is not the same thing as overusing the
test set. A test set can be read once and still be spoiled, if its text also appears in training.
The Era A corpus taught that lesson concretely: `docs/data-notes.md` records that
{{num:notes.leak.dropped}} validation stories occurred verbatim in the training file, and the
prep step dropped them from the train side. The Era B split is cleaner by construction — ranges
of row indices, no shuffling — and `tests/test_dataset.py` enforces it: the four ranges are
asserted in the manifest, the reserved count is asserted as
{{num:splits.reserved.stories}}, and the test checks that the sets of val and test story texts
are disjoint. Row-index splitting prevents a story from landing in two blocks; it does not
prevent a near-duplicate from appearing in two places, which is why a probe of the kind chapter
24 describes is still worth running on a new corpus. Sanity checks and a one-shot rule do
different jobs: one guards the data, the other guards the decision process.

## The formula

The quantity the report computes is the validation-to-test gap in bits per byte:

$$ \Delta\_{\text{val} \to \text{test}} = \mathrm{bpb}\_{\text{test}} - \mathrm{bpb}\_{\text{val}} $$

with $\mathrm{bpb}$ the bits-per-byte figure of chapter 6 — the mean loss in nats per token
divided by $\ln 2$, multiplied by that split's tokens per byte. A positive $\Delta$ means the
test split cost more bits per byte than validation; a negative one means it cost fewer. Both
models use their own tokenizer, but bpb puts both on the same per-byte scale, so the two gaps are
comparable.

Work both numbers: for A-260K, {{num:test.a260k.bpb}} − {{num:era_b.a260k_clean.val_bpb}} =
{{num:test.a260k.bpb_delta}}; for C-11M, {{num:test.c11m.bpb}} − {{num:era_b.c11m.val_bpb}} =
{{num:test.c11m.bpb_delta}}. That is the whole arithmetic of the one-shot report: two
subtractions. The protocol around them is longer than the formula, which is the point — the
difficulty of a test set is procedural, not mathematical. If you prefer to see the split as a
sum, the four range sizes satisfy 5,000 + 5,000 + 10,000 + 2,712,634 = 2,732,634, the total row
count of the parquet.

## Where to look in TinyLLM

The split is four constants in `scripts/prep_corpus.py`, and the code that enforces them is one
loop:

```python
TEST_ROWS = (0, 5_000)
RESERVED_ROWS = (5_000, 10_000)
VAL_ROWS = (10_000, 20_000)
TRAIN_START = 20_000
...
elif RESERVED_ROWS[0] <= i < RESERVED_ROWS[1]:
    skipped_reserved += 1
    continue  # Phase 2 reserve: never materialised in Phase 1
```

The loop walks the parquet in row order and routes each row to its text file; the reserved rows
are counted and dropped, which is why the manifest later records `reserved_rows_skipped` equal to
{{num:splits.reserved.stories}}. `data/manifest.json` is the machine-readable record of that
choice: its `row_splits` block is `test [0, 5000]`, `reserved [5000, 10000]`, `val [10000, 20000]`
and `train [20000, 2732634]`, with counts and sha256 for each written file.

The evaluator is `tinyllm/evaluate.py`. Its command-line flag `--split` takes only two values,
`val` and `test`; there is no `reserved` option and no `reserved.bin` file to pass. The report's
two commands therefore name the split explicitly:

```bash
python -m tinyllm.evaluate --config configs/a260k.yaml --ckpt runs/2026-04-18-a260k-gpt4clean/ckpt.pt --split test --data-dir data --device cuda:0
python -m tinyllm.evaluate --config configs/c11m.yaml --ckpt runs/archive/c11m-v0.1.pt --split test --data-dir data --device cuda:0
```

Those are GPU evaluation commands from 2026-11-07 (NVIDIA GB10, fp32 weights loaded from the bf16
checkpoints), quoted for the record; the chapter does not re-run them. `add_bpb()` turns the mean
token loss into bpb using the token and byte counts that `split_meta_from_manifest()` reads from
`data/manifest.json`, so the byte denominator is the test split's own {{num:splits.test.bytes}}
bytes. The split tests live in `tests/test_dataset.py`: `test_manifest_schema_and_split_rules`
asserts the four ranges and the skipped count, and `test_test_and_val_stories_are_disjoint`
asserts that the val and test text sets share no story.

## The lab

Read the ranges from the manifest with the standard library, then recompute the two gaps from
the report's printed bpbs. Both run on CPU:

```bash
python3 -c "import json; d=json.load(open('data/manifest.json')); s=d['row_splits']; print('test', s['test'], 'reserved', s['reserved'], 'val', s['val'], 'train', s['train']); print('skipped', d['reserved_rows_skipped'])"
python3 -c "print(round(0.815216-0.808979,6), round(0.440552-0.436430,6))"
```

The output is:

```
test [0, 5000] reserved [5000, 10000] val [10000, 20000] train [20000, 2732634]
skipped 5000
0.006237 0.004122
```

The first two lines are the split rule as data: four half-open ranges, and
{{num:splits.reserved.stories}} reserved rows counted and skipped. The third line is the two
deltas, matching {{num:test.a260k.bpb_delta}} and {{num:test.c11m.bpb_delta}} in the report. If
you change one input — recompute with the unrounded numbers in
`reports/2026-11-07-test-once.md` — you get the same digits to the sixth decimal place, which is
the precision the report prints.

Then read the report's own summary line:

```bash
grep -n "Val-to-test deltas are small" reports/2026-11-07-test-once.md
```

It says the deltas are small and positive, so val was not pathologically overfit, and that
C-11M's test bpb {{num:test.c11m.bpb}} is the v0.1 headline and clears the
{{num:era_a.gate.bpb_target}} gate. The gate report (`reports/gate-v0.1.md`) records the same
event as a checklist item and archives the checkpoint
`runs/archive/c11m-v0.1.pt` ({{num:era_b.c11m.ckpt_mb}} MB). Nothing in either file is a number
produced for this chapter; the chapter only reads the two dated reports and checks their
arithmetic on the manifest.

One check worth doing by hand before trusting a split table: the four story counts must add to
the total. {{num:splits.test.stories}} test stories, {{num:splits.reserved.stories}} reserved
rows, {{num:splits.val.stories}} validation stories and {{num:splits.train.stories}} training
stories sum to {{num:splits.total.rows}} — the row count on the manifest's top line. If a future
edit to the pipeline breaks a range, this addition is the first thing that stops balancing, and
`tests/test_dataset.py` is the thing that would have failed first.

## Common misreadings

**Misreading 1 — "test is just the second validation set; score on it every epoch."** If you
evaluate on test after every epoch and keep the checkpoint with the best test bpb, test has
become a validation set. Its number is then the maximum of many noisy readings and is
optimistically biased, and there is no untouched set left to check the optimism. Val exists so
that this expensive search can happen somewhere; the one-shot rule exists so that one number
stays out of the search. The val-to-test deltas here — {{num:test.a260k.bpb_delta}} and
{{num:test.c11m.bpb_delta}} — are small because val was not overused in that way.

**Misreading 2 — "a small val-to-test gap means the data is clean."** The gap only measures
whether selection on val carried over to test. It says nothing about whether a test story also
sits in train. Era A is the proof: its validation coverage looked normal while
{{num:notes.leak.dropped}} validation stories appeared verbatim in the training file, until the
prep step dropped them. Era B's disjointness test and row-index ranges guard the split; a
model-level probe (chapter 24) guards against memorisation that survives even a clean split.
Contamination is a property of the data; the one-shot rule is a property of the decision process.
You need both.

**Misreading 3 — "rows 5,000–9,999 are spare test stories; use them if test runs short."** They
are not spare test data: they are the untouched reserve for a future phase's evaluation. They
were counted and skipped in `prep_corpus.py`, have no processed file, and are the one block of
the corpus that Phase 2 can use as an unbiased exam for models fine-tuned on Phase 1 data. Using
them now would convert them into training or selection data and cost the next phase its only
clean ruler. The manifest records them as
{{num:splits.reserved.stories}} skipped rows for exactly that reason.

### Self-check

1. Add the four range sizes: {{num:splits.test.stories}} + {{num:splits.reserved.stories}} +
   {{num:splits.val.stories}} + {{num:splits.train.stories}}. Does it equal
   {{num:splits.total.rows}}? Why is the last train row numbered
   {{num:splits.train.end}} rather than {{num:splits.total.rows}}?
2. Recompute A-260K's gap from {{num:era_b.a260k_clean.val_bpb}} and
   {{num:test.a260k.bpb}}. Is it {{num:test.a260k.bpb_delta}}?
3. Why can the two models' test losses ({{num:test.a260k.loss}} and {{num:test.c11m.loss}})
   not be compared directly, while their test bpbs ({{num:test.a260k.bpb}} and
   {{num:test.c11m.bpb}}) can?
4. A colleague evaluates on test after every epoch and reports the best test bpb. What is wrong
   with the number, and which split should they have used for that search?
5. Rows 5,000–9,999 were never materialised by Phase 1. Which script reads them now, why is it
   not `scripts/prep_corpus.py`, and which phase would lose its ruler if it wrote them into train?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| total rows; four ranges | {{num:splits.total.rows}}; {{num:splits.row.origin}}–{{num:splits.test.end}} / {{num:splits.reserved.start}}–{{num:splits.reserved.end}} / {{num:splits.val.start}}–{{num:splits.val.end}} / {{num:splits.train.start}}–{{num:splits.train.end}} | `reports/2026-03-21-splits.md`; `data/manifest.json` |
| split stories: test / reserved / val / train | {{num:splits.test.stories}} / {{num:splits.reserved.stories}} / {{num:splits.val.stories}} / {{num:splits.train.stories}} | `reports/2026-03-21-splits.md` |
| test / val bytes | {{num:splits.test.bytes}} / {{num:splits.val.bytes}} | `reports/2026-03-21-splits.md` |
| test tokens: tok512 / tok2048 | {{num:splits.test.tokens}} / {{num:test.c11m.tokens}} | `reports/2026-03-21-splits.md`; `reports/2026-11-07-test-once.md` |
| A-260K test loss, ppl, bpb | {{num:test.a260k.loss}} / {{num:test.a260k.ppl}} / {{num:test.a260k.bpb}} | `reports/2026-11-07-test-once.md` |
| C-11M test loss, ppl, bpb | {{num:test.c11m.loss}} / {{num:test.c11m.ppl}} / {{num:test.c11m.bpb}} | same report |
| test scored targets / windows: A-260K / C-11M | {{num:test.a260k.scored_targets}} / {{num:test.a260k.windows}} and {{num:test.c11m.scored_targets}} / {{num:test.c11m.windows}} | same report |
| val bpb: A-260K / C-11M | {{num:era_b.a260k_clean.val_bpb}} / {{num:era_b.c11m.val_bpb}} | `reports/2026-04-18-a260k-gpt4clean.md`; `reports/2026-04-25-c11m.md` |
| val-to-test bpb delta: A-260K / C-11M | {{num:test.a260k.bpb_delta}} / {{num:test.c11m.bpb_delta}} | `reports/2026-11-07-test-once.md` |
| gate target | {{num:era_a.gate.bpb_target}} bpb | `reports/2025-11-08-a260k-gb10.md`; `reports/gate-v0.1.md` |
| Era A leaked validation stories dropped | {{num:notes.leak.dropped}} | `docs/data-notes.md` |
| one-shot rule and reserved rows | `TEST_ROWS`, `RESERVED_ROWS`, `VAL_ROWS`, `TRAIN_START`; `--split` choices `val`/`test` | `scripts/prep_corpus.py`; `tinyllm/evaluate.py` |
| Phase 2 held-out pairs from the reserved rows | {{num:sft.data.heldout_pairs}} pairs ({{num:sft.data.heldout_scored}} scored tokens; {{num:sft.data.heldout_dropped}} rows dropped) | `experiments/E7_sft_contract.py`; `data/manifest.json` `sft.heldout` |
