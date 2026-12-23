<!--
status: draft
kind: measured
evidence: reports/2026-06-13-probe.md; reports/2024-06-08-samples.md; tinyllm/sample.py
-->

# 24 · Memorization or generalization

## The question

The model writes clean little stories and its validation loss is low. Did it learn to write
them — or did it learn *them*?

## Intuition first

There is a way to ask that with arithmetic instead of adjectives: generate, then look for the
longest run of tokens in the generated text that appears *verbatim* in the training stream. That
is the memorization probe, and Figure 24-1 shows its answer for both models of the book. Each dot
is one of six greedy 128-token samples; the dashed line is the match threshold (8 tokens); the
vertical tick is the probe's mean.

<figure>
{{#include ../../../figures/24-1-memorisation-measured.en.svg}}
</figure>

Figure 24-1 · memorisation, measured: the longest verbatim match against the training stream for
the six samples of each probe, with the 8-token threshold and each probe's mean

For C-11M, every one of the six samples matched ({{num:probe.c11m.matched}} of
{{num:probe.c11m.samples}}), the longest run was {{num:probe.c11m.max}} tokens and the mean
{{num:probe.c11m.mean}} — over a fifth of the {{num:probe.c11m.max_new}}-token sample
({{num:probe.c11m.match_share}}%). For the Era A A-260K the same probe on 2024's tokenizer found
the same {{num:probe.a260k.matched}}-of-{{num:probe.a260k.samples}}, a longest of
{{num:probe.a260k.max}} and a mean of {{num:probe.a260k.mean}} tokens
({{num:probe.a260k.match_share}}%). Run the arithmetic on the per-sample lists and you get the
means back exactly — that is the exercise in the lab. The runs are not random: they sit on the
story openings, the "Once upon a time, there was a little girl named …" templates of chapter 12.

Read one of C-11M's samples and you can see the shape of it. Prompted with `Once upon a time`,
the greedy continuation runs "Once upon a time, there was a little girl named Lily. She loved to
play with her toys and eat yummy food. One day, Lily found a big, red apple in her yard." Each of
those sentences is the most plausible continuation in a corpus where a million stories begin with
a girl named Lily and something found in a yard; a 28-token run of them in the exact word order
of one training story is a run of the corpus's own most frequent sentences, not a lookup — but it
is also not free invention. The Era A samples do the same thing on their own prompts: "One day, a
little girl named Lily went to the park with her mom", "There was a small cat named Mittens" —
the names and the sentence frames are the same because the corpus's templates are the same.

Why does a low validation loss not settle the question? Because the validation split is drawn
from the same template distribution: a model that has learned to say `named Lily` after
`a little girl` gets a low loss on validation stories too, without having written anything new.
The probe asks a different thing of the same model — not "how surprised were you by held-out
text", but "can we find your output inside the text you read" — and that is why a chapter needs
both numbers: loss (chapter 6) for prediction, the probe for provenance.

You might expect memorisation to show up as whole stories recited, and the numbers are smaller
than that — and the size of the model tells you why before any experiment does. A-260K has
260,032 parameters; at two bytes each (bf16) that is {{num:probe.a260k.weight_mb}} MB of weights.
Its training corpus, the Era A train split, is 698,220,094 tokens which at the frozen
{{num:era_a.tok512.tokens_per_byte}} tokens per byte is {{num:probe.a260k.corpus_gb}} GB of text.
The text is {{num:probe.a260k.corpus_ratio}} times the size of the model. Even if training stored
nothing but the corpus, it could not: there is no room. What a model that size can do is compress
— count the frequencies of the templates, the names, the connects ("One day,", "she said"), and
reproduce the *most likely continuation* of a template, which in a templated corpus happens to be
a training sentence.

The other number that matters is how many times the model saw that corpus. The baseline trained
on {{num:era_a.a260k.train_tokens}} tokens against 698,220,094 in the split: about
{{num:probe.a260k.epochs}} epochs. C-11M trained on 999,424,000 tokens against 592,119,157: about
{{num:probe.c11m.epochs}} epochs. So the probe's answer is a property of the pair (model, data):
a templated corpus seen nine times teaches a small model to recite its openings; a bigger model
on one point seven epochs still recites them, a little more fluently.

And one might ask whether a 32-token match could just be luck. It cannot: an 8-token n-gram is a
8-tuple over a vocabulary of 512 for Era A, so there are 512^8 = 4.72 × 10²¹ possible n-grams
against 6.98 × 10⁸ positions in the training stream; an accidental match is a
{{num:probe.chance8}} chance per position. A match of 20 tokens is not luck; it is a sentence the
model has produced before — and the longer the run, the more certain, because for each extra
token the chance of a random match shrinks by another factor of the vocabulary.

One design point about the probe is worth stating before the formula, because it explains the
`8,000,000` in the code. The training stream is an array of 592 million 16-bit ids — 1.18 GB,
larger than many machines' spare RAM — so the search walks it in 8-million-token windows: hash
the window's n-grams, intersect with the sample's hashes, verify the hits, move on. The probe
runs on a host CPU and takes minutes (Era A's took five minutes forty seconds on an i7), which is
the right order of magnitude: a memorization probe is a diagnostic you run after a generation, not
a per-step training metric.

## The formula

The probe is one inequality and one search. For a sample $s$ of $m$ tokens and the training
stream $T$ of $N$ tokens, the longest verbatim match at threshold $n$ is

$$ \ell(s) = \max \\{ k \ge n : \exists j,\ s_{i \ldots i+k-1} = T_{j \ldots j+k-1} \\} $$

and the report aggregates it over the planned sample count $b$: the count of samples with
$\ell(s) \ge n$, the maximum, and the mean over matched samples. Two protocol decisions are part
of the formula because they change $\ell$: special ids are stripped from the sample first (BOS and
EOS would match anywhere a boundary falls and turn a 9-token match into an 11-token one), and $n$
is fixed at {{num:probe.c11m.n}} tokens — the smallest run that is not a common phrase.

A note on what $T$ is: the stream the probe searches is the *training* split, not the whole
corpus. For C-11M it is the `tok2048` train stream, 592,119,157 tokens; for Era A it was the
`tok512` stream, 698,220,094 tokens. Comparing the two probes is therefore comparing two
tokenizers' idea of "verbatim": a `tok2048` match of 28 tokens is a longer stretch of English
than a `tok512` match of the same token count, because each token carries more bytes. The probe
is honest within a tokenizer; across tokenizers it is a direction, not a distance.

The last line of the chapter's arithmetic is the one that matters for reading papers: the share
of a sample that is copied. Here the sample is {{num:probe.c11m.max_new}} tokens and C-11M's mean
match is {{num:probe.c11m.mean}}, so {{num:probe.c11m.match_share}}% of the output is
training text — about a fifth. The rest is generated, which is why the stories do not collapse
into each other: the model recites the opening and then continues from the distribution it
learned.

## Where to look in TinyLLM

The probe is `tinyllm/sample.py`, and it is written to be run on a stream bigger than RAM: an
n-gram fingerprint scan rather than a suffix array. The fingerprint is a rolling polynomial hash
of every $n$-gram of the sample:

```python
def _ngram_hashes(tokens: np.ndarray, n: int) -> np.ndarray:
    """Rolling polynomial hash (uint64 wrapping) of every n-gram: shape [len(tokens)-n+1]."""
```

`longest_train_match` hashes the sample's 8-grams, then walks the training stream in chunks of
8,000,000 tokens, looking for those hashes; on a hit it verifies the tokens exactly (a hash is
not proof) and extends the match left and right to find the full length. Its docstring states the
one protocol rule that the chapter quoted: "Special ids (<= EOS, i.e. BOS/EOS) are dropped from
the sample first so document-boundary tokens cannot create trivial matches." `memorization_probe`
returns the dictionary the report prints — `n`, `samples`, `matches_ge_n`, `max_match`,
`mean_match_ge_n`, `per_sample` — and the CLI only turns it on when `--probe-train-bin` is given,
with `--probe-n` defaulting to 8 and `--probe-samples` to 6. The probe is a memo of the sampling
command: `--max-new-tokens 128 --probe-train-bin data/tokenized/tok2048/train.bin`, and the run
writes `out.json` beside `samples.md`.

`docs/data-notes.md` records what the probe then caught at the *data* level: 6,601 stories in
the raw validation file occur verbatim in the raw training file, and the migration dropped them
from the train side (chapter 12's story). That is the same probe turned around — instead of
asking whether the model recites training text, it asks whether the two split files share
stories; the answer was yes for 0.2% of the validation split, which is a contamination bug and
not a linguistic property.

## The lab

Recompute the two means from the six per-sample numbers the reports print, and the share of a
128-token sample that is verbatim:

```
python3 -c "c=[32,33,25,23,22,34]; a=[35,22,22,15,16,12]; print(round(sum(c)/6,2), round(sum(a)/6,2)); print(round(sum(c)/6/128*100,1))"
```

It prints `28.17 20.33` and `22.0` — C-11M's mean, Era A's mean
({{num:probe.a260k.mean_recomputed}}) and the fifth of the output that comes straight from the
training corpus. Then read the probe's own verdict line in the report:

```
grep -n "samples with match\|max match\|mean match" reports/2026-06-13-probe.md
```

It carries the same numbers, plus the per-sample list ({{num:probe.c11m.p1}}, {{num:probe.c11m.p2}},
{{num:probe.c11m.p3}}, {{num:probe.c11m.p4}}, {{num:probe.c11m.p5}}, {{num:probe.c11m.p6}}) that
your recomputation just used. If you want to see a match with your own eyes, open
`runs/2026-06-13-probe/samples.md` and compare sample 1's opening with the training file.

## Three common misreadings

**Misreading 1 — "the probe matched 28 tokens, so the model has memorised the story".** The
match is the *longest* run, 22% of a 128-token sample; the remaining 100 tokens are generated,
and the matched run sits on the template the corpus repeats millions of times. Memorisation here
is of the corpus's phrase patterns — which is what a 260K model can afford (its weights are
{{num:probe.a260k.weight_mb}} MB against {{num:probe.a260k.corpus_gb}} GB of text) and what the
low validation loss rewards. The right reading of the number is "the most likely continuation of
this opening is a training sentence", not "this story was stored".

**Misreading 2 — "memorisation and generalisation are two boxes, a model is in one".** It is a
spectrum measured at a threshold: change $n$ and the count changes; change the prompt (from a
template opening to a random word) and the match collapses. The probe reports a distribution
(per-sample lengths, a max, a mean over matched samples) precisely because a single
memorised/not verdict would hide the thing that matters — how much, and where.

**Misreading 3 — "a good bpb on held-out data means the model did not memorise".** The two can
both be true: a model can generalise the template statistics and recite the openings, and a
held-out split only tells you it did not recite *that* split's stories (which is why chapter 12
had to drop the 6,601 leaked stories before the split could mean anything). Memorisation is a
question about the training corpus and the model together; bpb is a question about predictions on
a byte set. The probe of this chapter is the one that answers the first question.

### Self-check

1. C-11M's six matches are {{num:probe.c11m.p1}}, {{num:probe.c11m.p2}}, {{num:probe.c11m.p3}},
   {{num:probe.c11m.p4}}, {{num:probe.c11m.p5}}, {{num:probe.c11m.p6}}: compute the mean and check
   it against {{num:probe.c11m.mean}}.
2. Why does the probe strip BOS/EOS from the sample before matching? What would change if it did
   not?
3. A model has 260,032 parameters at bf16. Work out how many MB of weights that is and compare it
   with the {{num:probe.a260k.corpus_gb}} GB of Era A training text.
4. A-260K trained {{num:probe.a260k.epochs}} epochs on the split and C-11M trained
   {{num:probe.c11m.epochs}}. Could the difference in match length ({{num:probe.gain_tokens}}
   tokens, a factor of {{num:probe.ratio}}) be explained by epochs alone? What else differs?
5. The probe's chance of an accidental 8-token match on Era A is {{num:probe.chance8}}. Write
   the same ratio for `tok2048` and say whether it makes the C-11M evidence stronger or weaker.

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| C-11M probe: samples, matched, max, mean | {{num:probe.c11m.samples}} / {{num:probe.c11m.matched}} / {{num:probe.c11m.max}} / {{num:probe.c11m.mean}} | `reports/2026-06-13-probe.md` |
| C-11M per-sample matches | {{num:probe.c11m.p1}}, {{num:probe.c11m.p2}}, {{num:probe.c11m.p3}}, {{num:probe.c11m.p4}}, {{num:probe.c11m.p5}}, {{num:probe.c11m.p6}} | same report |
| Era A probe: samples, matched, max, min, mean | {{num:probe.a260k.samples}} / {{num:probe.a260k.matched}} / {{num:probe.a260k.max}} / {{num:probe.a260k.min}} / {{num:probe.a260k.mean}} | `reports/2024-06-08-samples.md` |
| training streams: tok2048 / tok512 | {{num:probe.c11m.train_tokens}} / {{num:probe.a260k.train_tokens}} tokens | the two reports |
| epochs over the split | {{num:probe.a260k.epochs}} / {{num:probe.c11m.epochs}} | hand calculation |
| weights vs text | {{num:probe.a260k.weight_mb}} MB / {{num:probe.a260k.corpus_gb}} GB ({{num:probe.a260k.corpus_ratio}}×) | hand calculation |
| threshold, n | {{num:probe.c11m.n}} tokens | reports; `tinyllm/sample.py` |
| leaked validation stories dropped | {{num:notes.leak.dropped}} | `docs/data-notes.md` |
| the probe's code | `longest_train_match`, `memorization_probe` | `tinyllm/sample.py` |
