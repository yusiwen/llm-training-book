<!--
status: draft
kind: demo
evidence: data/manifest.json; reports/2026-03-21-splits.md; LICENSE; LICENSE-BOOK.md
-->

# Appendix F · Data and licence

## The question

What data does the model in this book actually read, who owns each part of it, and which rows are
kept back so that no measurement can touch them?

This appendix is the inventory behind every other page. It names the corpus file and its
fingerprint, the two tokenizer files and their fingerprints, the manifest that ties them together,
the four row ranges that tile the file, and the three licences that apply to what is in the
repository and what is only read beside it. It adds no new measurement and runs no training; the
values are the ones already cited in chapters 12, 13 and 27, and every command in the lab is
read-only.

## Intuition first

Picture a reading room with one large borrowed book of children's stories on the shelf. The book
has {{num:splits.total.rows}} numbered stories in a single volume. You did not write it and you
do not own it: its cover carries the lender's label, and copying from it has terms attached.
Beside the shelf is a card catalogue. Each card names a copy you made — the raw volume, the three
text files, the two tokenizers, the tokenized streams — and prints a fingerprint, so a second
librarian can re-weigh the copy before anyone uses it. At the back of the shelf sit two sealed
objects: a box of {{num:splits.reserved.stories}} stories marked "reserved" and a sealed exam
booklet of {{num:splits.test.stories}} stories. The box is never opened in this course. The
booklet is opened once, at the end, and the grade comes from that one reading.

Finally, three labels hang on the room itself, because the rights are not one thing. The prose of
this book is under one licence; the code, scripts and experiments are under another; the stories
on the shelf stay under the lender's own licence, untouched by either. The reading room analogy is
about keeping ownership separate from access: the catalogue tells you the copies are the same
bytes, the labels tell you what you may do with them, and the sealed objects tell you which
reading is allowed to inform a decision.

The corpus is `karpathy/tinystories-gpt4-clean`, a parquet file of GPT-4-cleaned TinyStories. In
the TinyLLM checkout it lives at `data/raw/tinystories_gpt4_clean.parquet`: {{num:data.corpus.bytes}}
bytes, sha256 `8bacd849…548b`, revision `0397e271…`. The source repository's licence line is
"Dataset: TinyStories family, CDLA-Sharing-1.0 (attribution required)". That licence is not the
book's, and it does not become the book's by being quoted in a chapter. Chapter 12 describes what
the stories look like; chapter 13 describes why the ranges are frozen; chapter 27 describes which
other SFT sources were considered and what each one allows.

The corpus has a history worth keeping in the inventory. Before 2026-03-14 the project used
`roneneldan/TinyStories` (Era A); the switch to `karpathy/tinystories-gpt4-clean` (Era B) is
recorded in the corpus report and in TinyLLM's `README.md`. The two eras are different data, not
two spellings of one dataset: Era A reports stay on their own validation set and are not
comparable with Era B numbers without saying which corpus each one read. The manifest is what
keeps that straight — it names the dataset and its revision at the top, so a report that cites
the manifest says exactly which file its numbers came from.

The tokenizers are part of the inventory too. Two files sit beside the manifest:
`data/tok512.model` and `data/tok2048.model`, each with its own hash and its own vocabulary
budget. The story is not "one tokenizer for the project"; it is two tokenizers, two tokenized
copies of the same three splits, and therefore two token counts for the same bytes. That is why
bits per byte, not raw token loss, is the number compared across models (chapter 6).

## The formula

The split is a partition of the row indices into four half-open intervals with no gap and no
overlap:

$$
[0, N) = T \sqcup R \sqcup V \sqcup U, \qquad
T=[0,5000),\quad R=[5000,10000),\quad V=[10000,20000),\quad U=[20000,N)
$$

with $N$ the total number of rows, {{num:splits.total.rows}}. Work the arithmetic:
$T$ has {{num:splits.test.stories}} rows, $R$ has {{num:splits.reserved.stories}}, $V$ has
{{num:splits.val.stories}}, and $U$ has {{num:splits.train.stories}}. Adding them,
5,000 + 5,000 + 10,000 + 2,712,634 = 2,732,634, so the four blocks tile the file exactly.

| split | rows | stories | bytes | who may read it |
|---|---|---|---|---|
| test | {{num:splits.row.origin}}–{{num:splits.test.end}} | {{num:splits.test.stories}} | {{num:splits.test.bytes}} | opened once, on 2026-11-07 |
| reserved | {{num:splits.reserved.start}}–{{num:splits.reserved.end}} | {{num:splits.reserved.stories}} | — | nobody in Phase 1; never materialised |
| val | {{num:splits.val.start}}–{{num:splits.val.end}} | {{num:splits.val.stories}} | {{num:splits.val.bytes}} | read after every checkpoint |
| train | {{num:splits.train.start}}–{{num:splits.train.end}} | {{num:splits.train.stories}} | {{num:splits.train.bytes}} | training reads it freely |

The byte counts in the last column are text bytes, not the parquet container's size. The tok512
token counts are {{num:splits.train.tokens}} for train, {{num:splits.val.tokens}} for val and
{{num:splits.test.tokens}} for test, with tokens per byte {{num:splits.train.tpb}},
{{num:splits.val.tpb}} and {{num:splits.test.tpb}} respectively. The manifest records the same
ranges as lists of two integers and records `reserved_rows_skipped` = {{num:splits.reserved.stories}}.

"Reserved" is a data decision with a name. Rows 5,000–9,999 are counted in the parquet, skipped,
and never written to a processed file; `scripts/prep_corpus.py` increments a counter at those
rows and continues, with the comment `# Phase 2 reserve: never materialised in Phase 1`. They are
not training rows, not validation rows and not test rows. They are held for Phase 2, where the
plan is to build template instruction pairs from the corpus and evaluate the fine-tune on
reserved stories (chapter 27). The one-shot rule is separate and sits on the test block: its
rows are fixed before training, scored once for both models in the report of 2026-11-07, and
never used for tuning or model selection; selection reads val. Peeking at test during training
would turn it into a second validation set (chapter 13).

## Where to look in TinyLLM

The paths below are the whole data contract in one list. The manifest is the machine-readable
form; the report is the human-readable one; the licence files settle permissions.

| Path | What it pins |
|---|---|
| `data/raw/tinystories_gpt4_clean.parquet` | the corpus file: {{num:data.corpus.bytes}} bytes, sha256 `8bacd849…548b`, repository `karpathy/tinystories-gpt4-clean`, revision `0397e271…` |
| `data/manifest.json` | schema 1: dataset revision and hash, `total_rows`, `row_splits`, `reserved_rows_skipped`, processed text and JSONL hashes, tokenizer hashes, tokenized stream hashes, and `scripts_sha256` for four build scripts |
| `scripts/prep_corpus.py` | the four split constants (`TEST_ROWS`, `RESERVED_ROWS`, `VAL_ROWS`, `TRAIN_START`) and the skip branch for the reserved rows |
| `tinyllm/data.py` | `verify_manifest(path)`: re-hashes every file the manifest names and fails on a missing file or a mismatch |
| `tests/test_dataset.py` | asserts the four ranges, the reserved count and that val and test story texts are disjoint; skips when the manifest has not been built |
| `data/tok512.model` | tokenizer file, sha256 `bfb02e0d…da5e`, vocabulary {{num:tokenizer.tok512.vocab}}, no byte fallback |
| `data/tok2048.model` | tokenizer file, sha256 `4ad6d9b8…9c7c`, vocabulary {{num:tokenizer.tok2048.vocab}}, {{num:era_b.tok2048.byte_pieces}} byte pieces with byte fallback |
| `README.md` (TinyLLM) | the licence line: "MIT — see `LICENSE`. Dataset: TinyStories family, CDLA-Sharing-1.0 (attribution required)." |

Two tokenizer files are pinned for the two vocabulary budgets: `tok512.model` is 512 pieces with
no byte fallback, and `tok2048.model` is 2048 pieces including 256 byte pieces so arbitrary text
can round-trip. The manifest hashes both model files, and for each tokenizer it also hashes the
three tokenized streams (`train.bin`, `val.bin`, `test.bin`) and their offset arrays. That is why
a tokenizer change or a reprocessed stream cannot hide: the hash in the manifest no longer
matches, and `verify_manifest` reports it. Its `scripts_sha256` block goes one step further and
pins four build files — `scripts/prep_corpus.py`, `scripts/make_tokenizer.py`, `tinyllm/data.py`
and `tinyllm/tokenizer.py` — so a change to the code that produced the data invalidates the same
manifest. The manifest cannot hash itself, so its own digest is recorded in the reports that cite
it (chapter 15); a reader who wants the full chain reads report → manifest hash → manifest →
artifact hash.

Each tokenizer block also carries the checks that were run when it was built: a sample path, a
thousand validation stories and a thousand test stories with zero unknown ids and a successful
round-trip, and token-per-byte figures for those samples. Those checks answer a different
question from the hashes. The hash says the file is the same file; the checks say the tokenizer
behaves the way the report claims on real stories. A manifest with hashes and no checks would
prove identity of a broken vocabulary; a manifest with checks and no hashes would describe a file
that may have changed since the checks ran.

The processed split files are pinned the same way: for train, val and test the manifest records
the story count, the byte count, the sha256 of the text file, and for val and test the sha256 of
a matching JSONL copy. The report of 2026-03-21 and the manifest agree on all three row counts
and byte counts, and `tests/test_dataset.py` asserts the ranges and the disjointness of val and
test story texts from the same file — which teaches the third form of protection. A manifest
proves that the files match the record; a unit test proves that the record obeys the splitting
rule; a licence file states who owns the underlying stories. None of the three replaces another.

The licences are split three ways in this repository, and the fourth item is the sibling
checkout. The book's prose is CC BY-NC-SA 4.0, stated in `LICENSE-BOOK.md`. The book's code,
scripts and experiments are Apache-2.0, stated in `LICENSE`. TinyLLM's own code is MIT, stated in
its `LICENSE`, and its dataset stays CDLA-Sharing-1.0 with attribution required, stated in its
`README.md`. Nothing from TinyLLM is vendored into this repository: it is read as a sibling
checkout, so its MIT licence is untouched and no file from it carries Apache-2.0 by accident.
The dataset likewise is not redistributed here; only its name, revision, size and hashes are
cited.

The same licence question appears in chapter 27's survey of SFT sources. LIMA (Zhou et al. 2023)
used {{num:lit.lima.examples}} human-curated examples. HuggingFaceTB/smol-smoltalk has
{{num:lit.smoltalk.rows}} rows in total, {{num:lit.smoltalk.train}} of them in the train split,
and is released as apache-2.0. TinyLLM's reserved rows are {{num:splits.reserved.stories}}
stories under CDLA-Sharing-1.0, held for Phase 2 and not used in any Phase 1 run. Those are three
different permission stories — curated, synthetic, derived from the same corpus — and the sizes
do not make them interchangeable.

## The lab

Run both commands from the TinyLLM checkout. The first re-hashes every artifact the manifest
names; the second prints the four row boundaries and the reserved counter in one line. Neither
writes anything or touches a model.

```bash
python3 -m tinyllm.data check
```

Its output on the checkout:

```text
manifest OK: 22 files verified, schema 1
```

The count is the number of files `verify_manifest` checks — raw parquet, processed files,
tokenizer files, tokenized streams with offsets, and build scripts — recorded as
{{num:gate.clean_clone.manifest_files}} in the gate report of 2026-10-17. If the raw parquet is
absent, the check reports a missing file rather than passing silently; in a clean clone the
data-artifact test skips until the manifest is materialised (chapter 15).

```bash
python3 -c "import json; m=json.load(open('data/manifest.json')); s=m['row_splits']; print(s['test'][0], s['reserved'][0], s['val'][0], s['train'][0], m['total_rows'], m['reserved_rows_skipped'])"
```

Its output:

```text
0 5000 10000 20000 2732634 5000
```

Read the six numbers against the table: test starts at 0, reserved at 5000, val at 10000, train
at 20000, total {{num:splits.total.rows}}, and skipped {{num:splits.reserved.stories}}. The
manifest writes integers without thousands separators, which is why this line shows `2732634`
where the table prints the comma-grouped value. Running the same two commands in a
clone with the manifest present gives the same two lines; the hashes are what turn the manifest
from a note into a check.

## Three common misreadings

**"The book's licence covers everything the book talks about."** No. There are separate labels:
the book's prose is CC BY-NC-SA 4.0 in `LICENSE-BOOK.md`, the book's code, scripts and
experiments are Apache-2.0 in `LICENSE`, TinyLLM is MIT in its own checkout, and the corpus is
CDLA-Sharing-1.0 with attribution required in the source repository's `README.md`. Nothing from
TinyLLM is vendored here, so those licences do not merge. A diagram of the corpus is this book's
prose; the corpus text underneath the diagram is not.

**"Reserved rows are a validation set by another name."** Reserved rows are skipped and never
materialised: they have no processed file, no token count in the manifest, and no model has read
them. Validation rows 10,000–19,999 are the working ruler, read after every checkpoint. Test rows
0–4,999 are the one-shot ruler, opened once in the report of 2026-11-07. Three names, three jobs:
one block is held for Phase 2, one decides between runs, one is read a single time.

**"If the hash matches, the data is ours to use."** A hash proves identity, not permission. The
manifest re-hashes {{num:gate.clean_clone.manifest_files}} files and `verify_manifest` can confirm
that the parquet, the tokenizers and the streams are byte-identical to what was measured. It says
nothing about licences. The CDLA-Sharing-1.0 line lives in the source repository's `README.md`
and carries an attribution requirement; the book's prose licence and the dataset's licence are
different obligations, and `python3 -m tinyllm.data check` checks only the first claim.

### Self-check

1. Name the four row ranges and say which one is never materialised in Phase 1.
2. Why is the test block read once while the validation block is read after every checkpoint?
3. Which licence covers (a) the book's prose, (b) the book's scripts, (c) the TinyLLM checkout,
   and (d) the TinyStories-gpt4-clean dataset?
4. What does `verify_manifest` check, and what does it not check?
5. A colleague copies the corpus into another repository and says "the manifest hash matches, so
   it is fine." Which obligation have they skipped, and where is it stated?

## Evidence used in this appendix

| Quantity | Value | Source |
|---|---|---|
| corpus file bytes | {{num:data.corpus.bytes}} | `data/manifest.json` |
| total corpus rows | {{num:splits.total.rows}} | `reports/2026-03-21-splits.md`; `data/manifest.json` |
| test / reserved / val / train stories | {{num:splits.test.stories}} / {{num:splits.reserved.stories}} / {{num:splits.val.stories}} / {{num:splits.train.stories}} | `reports/2026-03-21-splits.md` |
| train / val / test bytes | {{num:splits.train.bytes}} / {{num:splits.val.bytes}} / {{num:splits.test.bytes}} | `reports/2026-03-21-splits.md` |
| tok512 / tok2048 vocabulary | {{num:tokenizer.tok512.vocab}} / {{num:tokenizer.tok2048.vocab}} | `docs/tokenizer.md`; `data/manifest.json` |
| manifest files re-hashed | {{num:gate.clean_clone.manifest_files}} | `reports/2026-10-17-gate.md` |
| LIMA examples | {{num:lit.lima.examples}} | Zhou et al. 2023; chapter 27 |
| smol-smoltalk rows / train rows | {{num:lit.smoltalk.rows}} / {{num:lit.smoltalk.train}} | HuggingFaceTB/smol-smoltalk dataset card; chapter 27 |
