<!--
status: draft
kind: demo
evidence: tinyllm/data.py; data/manifest.json; tests/test_dataset_shapes.py
-->

# 14 · From .txt to .bin

## The question

The training loop of chapter 9 wants, at every step, a batch of exactly `block_size` token ids and a
matching labels tensor. Where do those ids come from — and what lies between a text file and that
batch?

## Intuition first

Figure 14-1 is the whole chapter as a pipeline: five stages from the raw text to a batch.

<figure>
{{#include ../../../figures/14-1-txt-bin-window.en.svg}}
</figure>

Figure 14-1 · The data pipeline in five stages: text, token ids with story boundaries, a uint16 stream with offsets and hashes, document-aware window sampling, and a labelled batch

**Stage one is the text itself.** Chapter 12's splits are three slices of the corpus; the validation
slice, for instance, is `val.txt` with {{num:splits.val.stories}} stories and {{num:splits.val.bytes}}
bytes, its sha256 recorded in the manifest. Everything downstream has to be reproducible from this
file and nothing else.

**Stage two turns each story into ids.** `encode_story` wraps a story in explicit `BOS` and `EOS`
tokens and encodes the rest with the BPE tokenizer — story boundaries are *in* the stream, not an
external table. The ids are stored as **uint16**: every id in a 512-piece vocabulary (or a 2048-piece
one) fits in sixteen bits, and two bytes per token is what makes a 776-million-token training stream
fit comfortably on disk.

**Stage three is the storage format that makes the rest cheap:** one flat `.bin` file of uint16 ids
per split, plus one `int64` array of offsets per story. Token $i$ of story $j$ lives at index
`offsets[j] : offsets[j+1]` of the stream. Chapter 13 has the manifest conventions; what matters here
is the weight: the train stream is {{num:splits.train.tokens}} tokens, which is
{{num:bin.train.bytes}} bytes on disk, and the val stream is {{num:splits.val.tokens}} tokens —
{{num:bin.val.bytes}} bytes. The offsets add {{num:off.train.bytes}} bytes for train (one more offset
than stories, since both ends of every range are recorded) and {{num:off.val.bytes}} for val. Both
files carry their own sha256 in the manifest, and `verify_manifest` re-hashes every one of them.

To see the format without any large file, take the toy split from the tests: three documents
`[1, 2, 3]`, `[4, 5]`, `[6]`. The stream is six ids and the offsets array is `[0, 3, 5, 6]` — four
numbers for three stories, because story $j$ is the half-open range from offset $j$ to offset $j+1$.
Reading story one is `tokens[0:3]`, story two `tokens[3:5]`, story three `tokens[5:6]`; a single
integer array describes every story boundary with no delimiters in the stream. The tests build their
fixtures exactly this way, which is why the format's spec is executable.

**Stage four is where batches come from.** `DocumentSampler` reads the stream with a memory map and
builds batches **document by document**: at each epoch it shuffles the document order with
`seed = base_seed + epoch`, draws `batch_size` documents, and takes a window of `block_size` tokens
from each — a random contiguous crop when the story is longer than the window, the whole story
tail-padded when it is shorter. No window ever straddles two stories, and no story is ever split
across two rows.

**Stage five is the batch itself.** `x` is a `batch_size` by `block_size` array of ids; `labels` is
the same array with every padding position masked to −1, so the loss of chapter 4 never sees a padded
slot. Chapter 2's `PAD_TOKEN_ID` is 0 — the id the tokenizer's own `pad_id` does not use — and the
mask is what makes the choice harmless to the loss. (With the causal mask of chapter 16, tail padding
is never attended by the real positions before it, so the input side is safe too; the label mask is
the part that matters for the loss.)

Why write the stream as a memory-mapped blob at all, instead of reading text and tokenizing every
step? Two reasons a training loop cares about. A memory map lets the sampler touch only the tokens it
draws: the operating system pages in what is read, so a {{num:bin.train.bytes}}-byte stream costs
nothing until a window needs those pages. And a frozen on-disk stream with offsets is a stable
contract: the validation split can be re-read a hundred times with exactly the same ids, and a report
can cite the file's hash rather than "the code at the time".

The document-aware sampler is a choice, and the alternative is worth naming: a flat stream sampler
would concatenate every story into one long sequence and cut it every `block_size` tokens, which is
simpler and wastes no padding — but it mixes stories inside a window, stitches the end of one tale to
the start of the next, and makes the BOS/EOS boundaries just another pair of ids. For a corpus of
short stories, sampling per document keeps each window one story (with its own BOS and EOS), and the
price is the tail padding that the label mask has to hide. Both are defensible; the book states the
choice because the shape of a training batch is part of what a model learns.

Validation batches are cut by the same sampler with the fixed seed, so the ruler does not move
between evaluations; chapter 15 has the metrics side of that, and chapter 0's baseline reports the
size of the resulting window set in era A. What is worth noticing here is the coupling: changing
`block_size` or the padding rule changes the batch shape, and any change to the batch shape changes
what the validation number means — which is why the protocol lives in `standards/metrics.md` rather
than in a sentence of a report.

One convention deserves spelling out because it is the most misread line in data code: `labels` has
the same shape and the same values as `x` at real positions (the HuggingFace convention), and the
"predict the next token" shift happens inside the model — `Llama.forward` computes
`cross_entropy(logits[:, :-1], labels[:, 1:])`, pairing position $t$'s logits with position $t+1$'s
label. A batch's labels are therefore just its own ids; the shift is the model's business, and the
test's `labels == x` assertion is the convention, not a bug.

## The formula

Four lines of arithmetic cover the format. A split's length is one less than its offsets array:

$$ |\text{split}| = |\text{offsets}| - 1 $$

story $j$'s tokens are `tokens[offsets[j] : offsets[j+1]]`, and the two sizes on disk are

$$ \text{bin bytes} = T \times 2, \qquad \text{offsets bytes} = (\text{stories} + 1) \times 8 $$

With $T = {{num:splits.train.tokens}}$ that is {{num:bin.train.bytes}} and {{num:off.train.bytes}} for
train, and {{num:bin.val.bytes}} / {{num:off.val.bytes}} for validation. The last arithmetic is the
one the training loop's bookkeeping depends on:

$$ \text{tokens per step} = \text{batch} \times \text{block} = 128 \times 512 = {{num:dev.tokens_per_iter}} $$

the number every report prints as `tokens/iter`, and the one that turns a step budget into the
6,553,600,000 tokens of chapter 21's three runs. One more division is worth having to hand: an epoch
over the training split is not a fixed number of steps — the sampler draws documents without
replacement within an epoch, so the train split's {{num:splits.train.stories}} documents at batch 128
give {{num:sampler.steps_per_epoch}} full steps, leaving 58 documents that start the next shuffle.
Epochs are therefore bookkeeping over a permutation, not a fixed count baked into the schedule;
chapter 10's `lr_at` counts steps, not epochs.

## Where to look in TinyLLM

`tinyllm/data.py` holds all of it in a few small pieces. The padding id is a module constant with a
comment explaining itself:

```python
PAD_TOKEN_ID = 0  # see tinyllm/tokenizer.py: pad_id is -1 in sentencepiece; input pad uses 0
```

`TokenizedSplit` is the file format in three lines — a memmap of the stream, the offsets array, and
the story accessor:

```python
self.tokens = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
self.offsets = np.load(self.offsets_path)
...
start, end = int(self.offsets[index]), int(self.offsets[index + 1])
return np.asarray(self.tokens[start:end])
```

and its docstring names the design in one sentence: "Deterministic document-aware window sampler".
`DocumentSampler.next_batch` is where the two padding decisions live:

```python
x = np.full((self.batch_size, self.block_size), self.pad_id, dtype=np.int64)
labels = np.full((self.batch_size, self.block_size), -1, dtype=np.int64)
for row, di in enumerate(docs):
    doc = self.split.document(int(di))
    n = len(doc)
    if n > self.block_size:
        start = int(self._rng.integers(0, n - self.block_size + 1))
        chunk = doc[start : start + self.block_size]
    else:
        x[row, :n] = doc
        labels[row, :n] = doc
```

Read the two branches: a long story yields a random crop (the start drawn from the seeded generator,
so the same seed reproduces the same windows), a short story is written at the head of the row and
the tail keeps the pad fill in `x` and −1 in `labels`.

The file's first function, `read_parquet_text`, is the entry point above the `.bin`: it yields story
texts from the parquet in batches of 65,536 rows without materialising the whole file — the reader
the `prep_corpus.py` script of chapter 13 uses to write the text files that get tokenised. Building
the `.bin` files is a one-off, checked step: the script hashes what it writes into the manifest, and
`verify_manifest` re-checks those hashes before a run, so a stale or half-written stream cannot be
mistaken for a good one.

`verify_manifest` walks every entry the manifest can point at: the dataset file if one is named, the
`processed` text files, each tokenizer model, and for each tokenizer and split both the `.bin` and the
offsets file — plus the `scripts_sha256` map, so the recipe that produced the files is checked
alongside the files. It returns the count it checked and fails with one line per bad file, which
makes it usable as a pre-flight gate (chapter 15 is where it becomes one).

`tests/test_dataset_shapes.py` is the specification of that behaviour, built on a four-document toy
split with block size six. It asserts that a batch is `(4, 6)` in both arrays, that every valid
position has `labels == x`, that the padding sits at the tail with `PAD_TOKEN_ID` and `-1`, that the
tokens of each row come from exactly one of the four documents, and that re-running with the same
seed reproduces the batch while the next epoch's seed changes the order. The round-trip test beside
it writes three documents to a `.bin` and checks that `document(i)` returns each one unchanged.

The first sixteen ids of the validation stream, their pieces and the offset array are printed in
Appendix I, §2.

## The lab

From the TinyLLM checkout, verify the artifacts against the manifest — this re-hashes every file the
manifest names and prints one line:

```
python -m tinyllm.data check data/manifest.json
```

The success line first names the number of files checked and the schema (the manifest's `schema` field is
1 for the era B layout); a mismatch prints `FAIL <path>: sha mismatch …` for the offending file. On a
checkout without the generated data files the command reports them missing — which is the honest
answer for a fresh clone: the text and the recipe are in the repository, the bytes are built from them by the prep script. The unit tests
that do not need the data files run regardless:

```
python -m pytest -q tests/test_dataset_shapes.py
```

With no path argument the check defaults to `data/manifest.json`, so the short form works on any
checkout.

## Common misreadings

**Misreading 1 — "padding id 0 means position 0 is a real token".** The pad id is a fill value for
positions past the end of a short story; those positions are masked out of the labels, so they
contribute nothing to the loss, and under the causal mask they sit after every real position and are
never attended to. A reader checking a batch should look at the labels' −1 mask, not at the id's
numeric value.

**Misreading 2 — "windows are random crops of the token stream".** They are crops of *documents*:
the sampler draws stories, then crops within a story, so a window never contains the end of one story
and the beginning of the next. That is what makes the BOS/EOS boundary tokens meaningful and what
chapter 24's memorisation probe can rely on when it looks for verbatim runs.

**Misreading 3 — "uint16 is just a small-type optimisation".** It looks like a micro-optimisation and
is really an invariant: the stream's dtype must cover the tokenizer's largest id. The choice is tied to the vocabulary:
the tokenizer's id space must stay below $2^{16}$, and the manifest's checks include an assertion
that every id in every stream is below the vocabulary size. A tokenizer with a larger vocabulary
would need a wider stream — a change that touches the file format, the memmap dtype and every hash in
the manifest, which is why the format is written down rather than left to a dtype argument in
someone's script.

### Self-check

1. From the manifest's numbers, compute the size of the val `.bin` file and its offsets file.
2. What do the two branches of `next_batch` do differently for a story longer than `block_size`, and
   for one shorter?
3. Why is the pad id safe for the attention computation even though it is a valid id in the
   vocabulary?
4. `verify_manifest` prints its count on success. Which entries does it hash, according to the code?
5. A story is 600 tokens long and `block_size` is 512. How many windows does the sampler make from it
   in one epoch, and what happens to the remaining tokens?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| stories and bytes of val | {{num:splits.val.stories}} / {{num:splits.val.bytes}} | `reports/2026-03-21-splits.md` |
| tok512 tokens: train / val / test | {{num:splits.train.tokens}} / {{num:splits.val.tokens}} / {{num:splits.test.tokens}} | the same report |
| `.bin` bytes: train / val / test | {{num:bin.train.bytes}} / {{num:bin.val.bytes}} / {{num:bin.test.bytes}} | this chapter's hand count (tokens x 2) |
| offsets bytes: train / val / test | {{num:off.train.bytes}} / {{num:off.val.bytes}} / {{num:off.test.bytes}} | this chapter's hand count ((stories + 1) x 8) |
| tokens per step | {{num:dev.tokens_per_iter}} | chapter 21's reports (batch x block) |
| code and formats | `PAD_TOKEN_ID`, `TokenizedSplit`, `DocumentSampler`, `verify_manifest` | `tinyllm/data.py` |
| shape tests | `test_split_roundtrip`, `test_sampler_shapes_and_padding`, `test_sampler_deterministic_and_epoch_seed` | `tests/test_dataset_shapes.py` |
| manifest schema | `schema: 1` | `data/manifest.json` |
