<!--
status: draft
kind: measured
evidence: docs/tokenizer.md; docs/data-migration.md; facts/experiments/02-1-tokenize.md
-->

# 2 · Text becomes numbers

## The question

A model eats numbers. How does a sentence become those numbers?

## Intuition first

A language model never sees letters. Between the text and the model sits a tokenizer, and it decides
what the numbers are. Not a character table and not a word list: a vocabulary of *pieces*, trained
before the model is trained, where a piece may be a whole word, half a word, a space marker, a
punctuation mark, or a single raw byte.

Here is one sentence cut three ways (Figure 2-1). It is forty-eight characters long. The
512-piece vocabulary cuts it into {{num:fig_02_1.tok512.pieces}} pieces; the 2048-piece vocabulary
cuts the same characters into {{num:fig_02_1.tok2048.pieces}}. Same sentence, two cuts, two
different rows of integers. Look where they disagree: *shiny* is one piece in the larger vocabulary
(`▁shiny`) and three in the smaller (`▁sh`, `in`, `y`); *under* is one piece (`▁under`) against two
(`▁u`, `nder`). Both cuts are correct English; they are simply two different number sequences of
different length.

<figure>
{{#include ../../../figures/02-1-one-sentence-three-cuts.en.svg}}
</figure>

Figure 2-1 · One sentence cut three ways, and the ratio that survives the cut

The cut matters because the model's entire output is a table with one column per token of its
vocabulary. Change the tokenizer and every id in the table changes with it: id 13 means one thing in
the 512-piece vocabulary and something else in the 2048-piece one, and neither id is the id it was in
yesterday's retrain. The ids are arbitrary labels; only the text they decode to is stable. A model
and its tokenizer are therefore a pair, saved together and quoted together — every report in this
project prints the tokenizer's hash beside the checkpoint's for exactly this reason.

The `▁` you see is not a letter. It is how the tokenizer writes "a space comes before this piece":
a word-initial space is glued to the following piece instead of being a token of its own. That is
why `▁Lily` is one token and not two, and why a token boundary is not a word boundary — `in` inside
*shiny* is a piece with no space at all.

Where do the pieces come from? The tokenizer is trained separately, on text, before any model
exists. It starts from small units and repeatedly merges the most frequent adjacent pair, until the
vocabulary reaches the size you asked for; that is byte-pair encoding, BPE. The base alphabet is not
a fixed ASCII table: it is built from the characters the training sample contains, and when byte
fallback is on the trainer adds 256 single-byte pieces to the vocabulary. Those byte pieces are what
let the larger tokenizer spell out any input byte by byte, including letters it never saw; the
512-slot vocabulary buys none of them. Merging is a frequency argument: a pair that occurs often enough buys its own
slot, and the slot count is a budget. Two details of the trainer are pinned on purpose in
`Tokenizer.train`: normalisation is set to `identity` and whitespace stripping is off, so that the
bytes a piece covers are the bytes the corpus actually contains and a round-trip stays exact.

In this project the trainer runs on a deterministic 200 MiB sample of the training stories (a fixed
seed picks the stories, so two runs give the same vocabulary), and the two tokenizers the book uses
spend their slots differently. `tok512` fills its 512 slots with reserved ids and learned pieces, leaving nothing
for raw bytes; `tok2048` keeps {{num:era_b.tok2048.byte_pieces}} byte pieces among its slots and
spends the rest on {{num:era_b.tok2048.merges}} merges. The reserved ids are fixed across both:
0 means "unknown", 1 marks the beginning of a sequence, 2 marks its end.

That difference has a visible consequence. Encode the string `café naïve`, which contains two
letters the training text never showed: the 512-piece tokenizer answers with
{{num:fig_02_1.tok512.unk_cafe}} unknown tokens, the 2048-piece one with
{{num:fig_02_1.tok2048.unk_cafe}}, because it can fall back to byte pieces (`<0xC3>`, `<0xA9>`) and
reconstruct the character exactly. The property has a name, byte fallback, and it is why the
fine-tuning chapters later use the 2048-piece tokenizer: instruction text contains anything at all.

The round-trip test is the same idea from the other side. After training, `make_tokenizer.py` encodes
a thousand stories, decodes them again, and records three facts in `data/<name>.checks.json`: how
many unknown ids appeared, whether decode(encode(text)) equals text, and the tokens-per-byte ratio of
that sample. The project treats "unknown count is zero and round-trip is exact" as a property to be
measured, not assumed — a tokenizer that quietly drops a character would corrupt every number
downstream.

Vocabulary files are artefacts, not settings. The two tokenizers live in `data/tok512.model` and
`data/tok2048.model`, committed to the repository, and `data/manifest.json` records each file's hash
beside the tokens-per-byte ratio it produced for every split. That is what makes a ratio like
{{num:splits.val.tpb}} reproducible: the number belongs to one file with one hash, not
to a setting called "512". Retrain on a different sample and every ratio in this chapter moves; the
manifest's hash makes that visible at once, which is the point of recording it.

Finally, the number that matters for the rest of the book. On the same validation split — the same
{{num:splits.val.bytes}} bytes — the 512-piece tokenizer produces {{num:splits.val.tokens}}
tokens and the 2048-piece tokenizer {{num:cmp.c11m.tokens}}. Per byte, that is
{{num:splits.val.tpb}} and {{num:era_b.c11m.tokens_per_byte}}: with the larger
vocabulary, a piece covers more text, so the same story becomes a shorter row of numbers.

One piece of history explains a caveat that would otherwise confuse a reader of the reports. The
project trained on two datasets: TinyStories for the first two years, then a GPT-cleaned subset from
2026-03-14 on. When the corpus changed, both tokenizers were retrained and kept their old names.
`tok512` in an era-A report and `tok512` in an era-B report are therefore two different mappings
from text to numbers. Numbers of tokens are not comparable across that line; bytes are, which is why
every comparison in this book is per byte (chapter 6).

What the ratio means in practice: divide the validation bytes by the token count and one token of the
512-piece tokenizer covers about {{num:splits.val.bytes}}/{{num:splits.val.tokens}} bytes —
roughly three — while one token of the 2048-piece tokenizer covers about 3.7. A 512-token context
window therefore holds roughly 1,400 of those bytes in the first case and 1,900 in the second
(chapter 14). The window is counted in tokens, so the tokenizer decides how much text fits in it.

## The formula

One ratio is enough to describe a tokenizer: how many tokens a fixed amount of text costs.

$$ r = \frac{N_{\mathrm{tokens}}}{N_{\mathrm{bytes}}}, \qquad \text{bytes per token} = \frac{1}{r} $$

For the sentence of Figure 2-1, $r$ is $16/48$ for the 512-piece tokenizer and $13/48$ for the
2048-piece one — roughly a third of a token per byte against a little over a quarter. On the whole
validation split the two ratios are the {{num:splits.val.tpb}} and
{{num:era_b.c11m.tokens_per_byte}} measured above, so one token of the larger vocabulary carries
about one third more text. The model then reads the row; each of its decisions is a length-$V$ table
where $V$ is the vocabulary size (chapter 1). Shorter rows mean fewer decisions to make for the same
text, and a bigger table at each decision.

A ratio is not a quality score on its own. Make every piece as long as a whole story and $r$ falls
to nearly zero — one token per document — and the model would have nothing left to predict inside a
story: every prefix would end in the same "some document follows" decision. Make the pieces single
bytes and $r$ rises toward one, and the model spends its capacity predicting spelling. A vocabulary
size is a bet placed somewhere in between, and the fact that the two tokenizers of this book were
picked at 512 and 2048 is a consequence of the model sizes, not a claim that 2048 is right in
general.

## Where to look in TinyLLM

In `tinyllm/tokenizer.py`, `Tokenizer` wraps a sentencepiece model: `encode` and `decode` convert
between text and ids, `id_to_piece` shows the piece behind an id, `byte_pieces` counts the `<0x..>`
entries, and `encode_story` adds the begin and end ids around a story so that document boundaries
survive in the stream. `Tokenizer.train` is the ten-line call that trains one:

```python
spm.SentencePieceTrainer.train(
    input=str(input_path),
    model_prefix=str(out_prefix),
    vocab_size=vocab_size,
    model_type="bpe",
    unk_id=UNK_ID,
    bos_id=BOS_ID,
    eos_id=EOS_ID,
    pad_id=-1,
    byte_fallback=byte_fallback,
    character_coverage=character_coverage,
)
```

In `scripts/make_tokenizer.py`, the `--byte-fallback` flag passes `byte_fallback=True` through, the
sampler picks the 200 MiB training sample with a fixed seed, and after training the script writes
`data/<name>.checks.json` with what it measured on a thousand stories: unknown count, whether decode
reproduces the input byte for byte, and the tokens-per-byte ratio. The script also refuses to finish
if the trained vocabulary is not the size that was asked for, so a "vocabulary of 2048" in a report
is checked, not promised.

One more thing to look at while you are in that file: the stories are stored with an explicit begin
and end id, so the training stream knows where one document ends and the next begins. Later, when the
data pipeline cuts this stream into fixed windows, those boundary ids are what keeps a window from
deriving its loss from two unrelated stories spliced together (chapters 13 and 14).

## The lab

From the TinyLLM checkout, two one-liners and the sentence of Figure 2-1:

```
python -c "from tinyllm.tokenizer import Tokenizer; t=Tokenizer.load('data/tok512.model'); ids=t.encode('Lily found a shiny red robot under the big tree.'); print(len(ids), [t.id_to_piece(i) for i in ids])"
```

prints

```
16 ['▁Lily', '▁found', '▁a', '▁sh', 'in', 'y', '▁red', '▁ro', 'b', 'ot', '▁u', 'nder', '▁the', '▁big', '▁tree', '.']
```

and the same command with `tok2048` prints

```
13 ['▁Lily', '▁found', '▁a', '▁shiny', '▁red', '▁ro', 'b', 'ot', '▁under', '▁the', '▁big', '▁tree', '.']
```

To see byte fallback, encode a string with letters outside the training text in both tokenizers and
count the unknown id 0: the 512-piece tokenizer returns {{num:fig_02_1.tok512.unk_cafe}} for
`café naïve`, the 2048-piece one {{num:fig_02_1.tok2048.unk_cafe}}. The training command itself is
`python scripts/make_tokenizer.py --name tok2048 --vocab-size 2048 --byte-fallback`; it takes the
200 MiB sample, trains, and writes the model and its checks file. Open that checks file when you run
the lab: it lists the unknown count, the round-trip result and the tokens-per-byte ratio of a
thousand validation stories, so the ratio is something you read out of a measurement rather than
something you take on faith. The numbers above are recorded in `facts/experiments/02-1-tokenize.md`.

## Three common misreadings

**Misreading 1 — "a token is a word".** A token can be a word, a piece of a word, a letter, a
punctuation mark, a space marker, or one byte. `shiny` in the smaller vocabulary is three tokens;
`the` is one. So "a thousand tokens" is not "a thousand words", and any budget stated in tokens has
to be converted through the tokenizer's ratio, not guessed. The same mistake in the other direction
shows up in cost estimates: a 2048-piece vocabulary does not make the model "know more words", it
makes the same text arrive as fewer, larger pieces.

**Misreading 2 — "bigger vocabulary is always better".** A bigger vocabulary shrinks the row of
numbers ({{num:era_b.c11m.tokens_per_byte}} against {{num:splits.val.tpb}} tokens
per byte, so shorter rows) but costs two things: the table at every position grows with $V$, and
rarer tokens are seen fewer times during training. At the small end of the sizes in this book, the
vocabulary cannot even afford the 256 byte pieces; the 512-piece tokenizer is the parity tokenizer
for the 260K model, while the 2048-piece one is the one with room for byte fallback.

**Misreading 3 — "unseen characters break the model".** Only if the tokenizer has no way to
represent them. Without byte pieces an unknown letter becomes the unknown id (the
{{num:fig_02_1.tok512.unk_cafe}} in the example above), which carries no information; with byte
pieces the letter becomes two or three byte tokens and survives round-trip. That is a property of
the tokenizer, not of the model's size — a tiny model with byte fallback handles `café` exactly, and
a large model without it does not.

### Self-check

1. Why do the same 48 characters become {{num:fig_02_1.tok512.pieces}} tokens under one tokenizer
   and {{num:fig_02_1.tok2048.pieces}} under the other?
2. What does the `▁` at the start of `▁Lily` mean, and why is a token boundary not a word boundary?
3. Why can a 512-slot tokenizer not afford byte fallback, and what happens to `café` when it cannot?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| sentence, 48 characters | {{num:fig_02_1.chars}} | `facts/experiments/02-1-tokenize.md` |
| pieces: tok512 / tok2048 | {{num:fig_02_1.tok512.pieces}} / {{num:fig_02_1.tok2048.pieces}} | `facts/experiments/02-1-tokenize.md` |
| unknown ids on `café naïve` | {{num:fig_02_1.tok512.unk_cafe}} / {{num:fig_02_1.tok2048.unk_cafe}} | `facts/experiments/02-1-tokenize.md` |
| tokens per byte on the validation split | {{num:splits.val.tpb}} / {{num:era_b.c11m.tokens_per_byte}} | `docs/data-migration.md` |
| validation bytes, tokens | {{num:splits.val.bytes}} B; {{num:splits.val.tokens}} / {{num:cmp.c11m.tokens}} tok | `docs/data-migration.md` |
| tok512 vocabulary | {{num:tokenizer.tok512.vocab}} | `docs/tokenizer.md` |
| tok2048 byte pieces, merges | {{num:era_b.tok2048.byte_pieces}} / {{num:era_b.tok2048.merges}} | `docs/data-migration.md` |
