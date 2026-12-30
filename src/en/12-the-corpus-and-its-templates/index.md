<!--
status: draft
kind: demo
evidence: reports/2026-03-21-splits.md; docs/data-notes.md; data/manifest.json; tests/test_dataset.py
-->

# 12 · The corpus and its templates

## The question

A model is a bet about its data. What is inside TinyLLM's corpus — and why does a corpus of templated
children's stories let a model with {{num:a260k.params.total}} parameters say anything at all?

## Intuition first

On 2026-03-14 the project switched corpora, from `roneneldan/TinyStories` (Era A) to
`karpathy/tinystories-gpt4-clean` (Era B): a 673 MB parquet file, {{num:splits.total.rows}} rows, with
the splits defined **by row index** rather than by a shuffled file. The README says it in one line —
rows 0 to 4,999 are test, 5,000 to 9,999 are reserved for Phase 2, 10,000 to 19,999 are validation,
and 20,000 onward are train — and adds that the older era's reports stay on their own validation set
and are not comparable byte-for-byte. The 2026-03-21 report fixes the numbers:

| split | rows | stories | bytes | tok512 tokens | tokens/byte |
|---|---|---|---|---|---|
| test | 0–4,999 | {{num:splits.test.stories}} | {{num:splits.test.bytes}} | {{num:splits.test.tokens}} | {{num:splits.test.tpb}} |
| reserved | 5,000–9,999 | {{num:splits.reserved.stories}} | not written by Phase 1; Phase 2 held-out pairs | — | — |
| val | 10,000–19,999 | {{num:splits.val.stories}} | {{num:splits.val.bytes}} | {{num:splits.val.tokens}} | {{num:splits.val.tpb}} |
| train | 20,000–2,732,633 | {{num:splits.train.stories}} | {{num:splits.train.bytes}} | {{num:splits.train.tokens}} | {{num:splits.train.tpb}} |

Three things are worth reading out of that table. First, the row splits add up: {{num:splits.test.stories}}
plus {{num:splits.reserved.stories}} plus {{num:splits.val.stories}} plus {{num:splits.train.stories}} is
the {{num:splits.total.rows}} total rows, and the "reserved" block is *counted and skipped* by Phase 1
— it exists so that a later phase can have a split nobody has touched (chapter 13). Phase 2 later
read it for the first time, into the held-out pair file only: {{num:sft.data.heldout_pairs}} pairs from
the {{num:splits.reserved.stories}} rows ({{num:sft.data.heldout_dropped}} rows do not fit the
512-token window and are dropped; chapter 27). Second, the sizes are stated in
stories, bytes and tokens at once, because the same split plays two roles: a **training** reservoir
(the 2.7 million train stories) and a **ruler** (the {{num:splits.val.stories}} validation stories —
{{num:splits.val.bytes}} bytes — that every bpb in era B is divided by). Third, the three `tokens/byte`
values sit within a hair of one another ({{num:splits.train.tpb}}, {{num:splits.val.tpb}},
{{num:splits.test.tpb}}): the splits are three independent draws from the same text distribution, so
the ruler measures the same kind of text the model trains on, and a bpb gap between splits is a gap
about the model, not about "val being easier".

The report also prints the sentence that makes the test split worth anything: **split sizes are frozen
before training, so no model selection can touch test before the one-shot v0.1 evaluation**. A test
set is only a test if nobody has looked at it yet.

Why split by row index rather than by shuffling a file into 90/10 pieces? Because row indices are
stable: the same range names the same stories on every checkout, in every report, on every machine,
without depending on a shuffle seed or a file order. It also makes a fourth range possible at all — a
block nobody may touch until a later phase — and it makes the validation set cheap to describe: "rows
10,000–19,999" is a complete specification. The price is that the corpus author's ordering has to be
trusted to be arbitrary; the tokens/byte figures above are the check that it is, because three
adjacent blocks sampled from a skewed ordering would not land within a thousandth of each other.

Now open one story, because that is where the chapter's second half lives. Figure 12-1 writes a typical
TinyStories story as what it mostly is — a template with blanks.

<figure>
{{#include ../../../figures/12-1-the-template-is-the-teacher.en.svg}}
</figure>

Figure 12-1 · A TinyStories story as a template: five skeleton lines, a small pool of names and openings, and stock resolutions — a shape a 260K model can fit

A story from this corpus reads something like: "Once upon a time, there was a little girl named Lily.
She loved to play with her toys and eat yummy food. One day, Lily found a big, red apple in her yard.
She was so happy and wanted to eat it right away. Lily's mom saw her with the apple and said, 'Lily,
you can have the apple if you share with your brother, Tom.' Lily thought about it and decided to
share the apple with Tom." Notice how much of it is furniture: the opening formula, the name, the
"One day" turn, the quoted speech with an attribution, the resolution sentence with its moral. Fill
the blanks with another name and another object and you have another story — which is exactly what the
model will learn to do.

Look at what a fixed skeleton does for a small model. There are only so many ways the corpus opens
("Once upon a time, there was a little girl named …"), only a handful of names (Lily, Tim, Sue, Tom,
Mia), one shape for the event line ("One day, …"), one shape for the dialogue, and a resolution built
from two slots and a moral. A model with {{num:a260k.params.total}} parameters cannot learn English;
it *can* learn this. The template is the teacher: the corpus reduces "language" to a small set of
recurring patterns plus a slot-filling task, and that is why even a 260K-parameter model produces
grammatical sentences — it has learned the shapes, not the language.

The same regularity that lets the model speak is what makes it a memoriser, and the project has
measured that since era A. `docs/data-notes.md` records the 2024-06-08 memorisation probe: every one
of {{num:notes.probe.samples}} greedy samples reproduced runs of {{num:notes.probe.min_run}} to
{{num:notes.probe.max_run}} tokens from the training set — the longest run
{{num:notes.probe.max_run}} tokens — and the runs are usually the opening line, the part with the
fewest choices. So a good validation score on this corpus is *partly* a memory of stock phrasing; the
notes say so in the quality caveats, and chapter 24 picks the question up properly (the 2026-06-13
probe re-measures it). At this point in the book the honest statement is: the template is both the
reason a tiny model can speak and the reason its evaluation needs a memorisation probe beside it.

Two facts about the corpus's history belong in the same breath. The Era A corpus, `roneneldan/TinyStories`
(GPT-3.5 era), came with a real defect that the prep script found: {{num:notes.leak.dropped}} stories
of its validation file occur **verbatim** in its training file — around thirty percent of the
{{num:notes.val.stories}} validation stories. The fix was to drop those $6,601$ stories from *train*
(not from val), and `tests/test_dataset.py` fails if the drop is removed. Era A's train therefore has
{{num:notes.train.stories}} stories (2,112,888 after the drop), and era A's validation ruler
({{num:era_a.val.tokens}} tokens) is a different size and a different text from era B's. That is why
the standard of chapter 10's `std` row insists every report names its manifest: the two eras' bpb
numbers are not on the same ruler, and the GPT-4-cleaned corpus is different data, not a relabelling.

## The formula

The split arithmetic is one subtraction. With $N_{total}$ rows and a 20,000-row head assigned to test,
reserved and validation,

$$ N_{train} = N_{total} - 20{,}000 = {{num:splits.total.rows}} - 20{,}000 = {{num:splits.train.stories}} $$

and the check that the four ranges tile the file without overlap is what the manifest test asserts.
The density arithmetic is a division — {{num:splits.val.tokens}} tokens over {{num:splits.val.bytes}}
bytes is {{num:splits.val.tpb}} tokens per byte — and it connects directly to the metric of chapter 6:

$$ \text{bpb} = \frac{\text{loss}}{\ln 2} \cdot \frac{T}{B} \approx {{num:conv.era_b.bpb_per_nat}} \cdot \text{val loss} $$

on era B's validation split. One nat of loss is about half a bit per byte here; memorising that
factor means the two metrics can be read off each other, and a change of $\frac{T}{B}$ — a new
tokenizer, a new corpus — changes the conversion, which is why bpb is only comparable across corpora
when the byte source is the same.

## Where to look in TinyLLM

`data/manifest.json` is the machine-readable form of the table above, schema 1. Its `row_splits` block
gives the four half-open ranges as pairs, and a companion field records the skip:

```json
"row_splits": {"test": [0, 5000], "reserved": [5000, 10000], "val": [10000, 20000], "train": [20000, 2732634]},
"reserved_rows_skipped": 5000
```

`tests/test_dataset.py` turns those fields into assertions: the test range is `[0, 5000]`, the
reserved range is `[5000, 10000]`, the val range is `[10000, 20000]`, train starts at 20000, the
skipped count is {{num:splits.reserved.stories}}, and the processed row counts of test and val match
the split sizes while train is `total_rows - 20000`. The same file checks that the dataset name is
`karpathy/tinystories-gpt4-clean` and that the manifest carries a 64-character sha256 and a
revision — a manifest without provenance fails the test just as a bad range does.

Phase 2 appends one more top-level block to the same schema-1 manifest: `sft`. It records the
template version ({{num:sft.template.version}}) and its sha256, the builder's sha256, and the
hashes, sizes and row ranges of the pair files — the first build of {{num:sft.data.pairs20k}} pairs
(`sft_train.jsonl`, {{num:sft.data.scored20k}} scored tokens), the `variants["100k"]` build of
{{num:sft.data.pairs100k}} pairs ({{num:sft.data.scored100k}} scored tokens), {{num:sft.data.dev_pairs}}
dev pairs carved from the training rows, and the {{num:sft.data.heldout_pairs}} held-out pairs
({{num:sft.data.heldout_scored}} scored tokens) drawn from the reserved rows. `tests/test_sft_data.py`
asserts those hashes and the row ranges, the way `tests/test_dataset.py` asserts the split rules.

The manifest's `tokenizers` block is where the tokens/byte numbers come from: for each tokenizer
(`tok512` here) it records the vocabulary size, whether byte fallback is on, the special pieces, and
per-split token counts and ratios, plus a 1,000-story check with its `<unk>` count and roundtrip
result. A reader comparing two eras should compare the manifest's dataset revision and tokenizer
fields first and the numbers second: the 2026-03-21 report's tokens/byte values are computed on the
gpt4-clean streams, and the tokenizer retrained on this corpus lands in a later row (2026-04-01) —
so cross-era ratios here are a text difference, not yet a tokenizer difference.

`docs/data-notes.md` is the file to read for the *lessons* written down beside the numbers: the raw
train/valid overlap in era A (with the drop recorded as `split_leakage.train_stories_dropped` in
`prep_stats.json`), the template repetition and the memorisation caveat, the tok512 tokenizer's
coverage limits (509 BPE pieces, no byte fallback: arbitrary Unicode needs `<unk>`, so it is not a
general-purpose tokenizer), and the licence (the corpus is CDLA-Sharing-1.0, the code MIT).

One real row of this corpus — the `text` field of `val.jsonl`, verbatim — is printed in
Appendix I, §1.

## The lab

From the TinyLLM checkout, read the manifest's split arithmetic in one line:

```
python -c "import json; m=json.load(open('data/manifest.json')); print(m['total_rows'], m['row_splits'], m['reserved_rows_skipped'])"
```

It prints `2732634` followed by the four ranges and `5000` — the same numbers as the table, and the
same check the test makes. Subtract 20000 from the first number and you have the train count
{{num:splits.train.stories}}; add the four range lengths and you have it back. Then run
`python -m pytest -q tests/test_dataset.py` (the split tests skip themselves if the manifest has not
been built on your checkout) and read the assertions in the file's first test against this table. If
you have a checkout with the raw parquet, the two counts to spot-check by hand are the reserved skip
(`reserved_rows_skipped` should equal 5000) and the train total (rows minus 20000): both are asserted,
so a manifest that disagrees with the table cannot pass the suite. Both checks take a second to
run; do them before trusting any number in this chapter.

## Common misreadings

**Misreading 1 — "more corpus is always better".** The template is the teacher: a 260K model's
capacity limits how many distinct patterns it can absorb, and millions more stories drawn from the
same handful of skeletons add little to what it can learn while adding a lot to what it can memorise.
The corpus question for a tiny model is "how many shapes", not only "how many bytes".

**Misreading 2 — "a published val split is disjoint from its train split".** Era A's own files
contained {{num:notes.leak.dropped}} validation stories verbatim in train — dataset noise, not a bug
in the pipeline — and the project only found it because a prep step counts overlaps and a test fails
if the drop goes away. Any corpus, however respected, needs that check run on it.

**Misreading 3 — "tokens/byte is a tokenizer score to maximise".** The ratio depends on the tokenizer
*and* on the text: era A's validation split sat at {{num:era_a.tok512.tokens_per_byte}} tokens/byte,
era B's at {{num:splits.val.tpb}}. That is not a tokenizer getting better or worse; it is two corpora
and two stream sets. Since bpb divides the ratio out (chapter 6), the ratio's proper use is as a
conversion factor for reading loss and bpb off each other — not as a leaderboard.

### Self-check

1. From the manifest, write the four ranges and show that they tile {{num:splits.total.rows}} rows
   with no gap and no overlap.
2. Why was the era A leakage fixed by dropping stories from *train* rather than from val?
3. A model reports val loss of 1.7 nats on era B's validation split. What bpb does that predict, and
   which constant did you multiply by?
4. Figure 12-1 says the opening line is where memorised runs appear. Why would the opening line be the
   easiest thing to memorise?
5. A colleague compares an era A bpb of {{num:era_a.a260k.val_bpb.a2000}} with an era B number as "the same model on a harder
   corpus". What is wrong with the comparison?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| total rows, train stories | {{num:splits.total.rows}} / {{num:splits.train.stories}} | `reports/2026-03-21-splits.md` |
| test / reserved / val stories | {{num:splits.test.stories}} / {{num:splits.reserved.stories}} / {{num:splits.val.stories}} | `reports/2026-03-21-splits.md` |
| bytes: test / val / train | {{num:splits.test.bytes}} / {{num:splits.val.bytes}} / {{num:splits.train.bytes}} | the same report |
| tok512 tokens: test / val / train | {{num:splits.test.tokens}} / {{num:splits.val.tokens}} / {{num:splits.train.tokens}} | the same report |
| tokens/byte: test / val / train | {{num:splits.test.tpb}} / {{num:splits.val.tpb}} / {{num:splits.train.tpb}} | the same report |
| era A leakage drop; era A val stories; era A train stories | {{num:notes.leak.dropped}} / {{num:notes.val.stories}} / {{num:notes.train.stories}} | `docs/data-notes.md` |
| memorisation probe: samples and run lengths | {{num:notes.probe.samples}} samples, {{num:notes.probe.min_run}}–{{num:notes.probe.max_run}} tokens | `docs/data-notes.md` |
| era A validation ruler | {{num:era_a.val.tokens}} tokens, {{num:era_a.tok512.tokens_per_byte}} tokens/byte | `docs/data-notes.md` |
| manifest fields and tests | `row_splits`, `reserved_rows_skipped`, `test_manifest_schema_and_split_rules` | `data/manifest.json`; `tests/test_dataset.py` |
| Phase 2 pair files (train 20k / 100k pairs; dev / held-out pairs) | {{num:sft.data.pairs20k}} / {{num:sft.data.pairs100k}}; {{num:sft.data.dev_pairs}} / {{num:sft.data.heldout_pairs}} | `experiments/E7_sft_contract.py`; `data/manifest.json` `sft` block |
| Phase 2 scored tokens (20k / 100k builds; held-out) | {{num:sft.data.scored20k}} / {{num:sft.data.scored100k}}; {{num:sft.data.heldout_scored}} | same |
| reserved rows dropped for the 512-token window | {{num:sft.data.heldout_dropped}} | same |
| parquet size | 673 MB | `reports/2026-03-21-splits.md` |
