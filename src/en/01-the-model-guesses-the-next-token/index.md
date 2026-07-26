<!--
status: draft
kind: measured
evidence: reports/2026-07-25-samples.md; facts/experiments/01-1-next-token.md
-->

# 1 · The model guesses the next token

## The question

You hand a language model some text. Where does the next word come from?

## Intuition first

A trained language model does not write sentences. It answers one question, and it answers it as a
table: given the tokens so far, how likely is each token in its vocabulary to be the next one?
Everything else in this book — the loss, the optimiser, the data, and the post-training stages —
works on that table.

The table is not a metaphor. Here is one, read off the largest model this book's example project
trained: C-11M, an eleven-million-parameter model built from scratch on short stories. The prompt is
the first of the six prompts the project's sample report uses, four ordinary words long. After one
read, the model gives the comma a probability of {{num:fig_01_1.step1.top1_p}} and the word " there"
{{num:fig_01_1.step1.top2_p}}, and nearly nothing to the rest of its two-thousand-entry vocabulary.
The comma is appended, and the model reads the longer prefix again: now the table is flatter —
" there" {{num:fig_01_1.step2.top1_p}}, " in" {{num:fig_01_1.step2.top2_p}}, " a"
{{num:fig_01_1.step2.top3_p}} (Figure 1-1).

<figure>
{{#include ../../../figures/01-1-next-token-loop.en.svg}}
</figure>

Figure 1-1 · Two reads of the same table: nearly certain, then a real choice

Repeat that loop, always taking the most probable token, and the model emits the sentence that
opens a real report from this project: `Once upon a time, there was a little girl named Lily.`
Nobody told it to tell a story. It was shown a prefix, and it did what it was trained to do, one
table at a time. One hundred and twenty-eight tokens later the greedy text has reached a small
conflict and a mother's rule about sharing an apple; the sampled text for the same prompt has
wandered to a girl called Mia who has a map on her wall. Both are grammatically clean; neither was
scripted; the difference lives in the decoder, not in the weights.

The picking is not part of the model. In the same report the project runs a second decoder on the
very same table, one that draws tokens at random in proportion to their probabilities instead of
always taking the top one; the text it produces differs from the greedy text and is still fluent
short-story English. One table, two decoders, two texts. Keeping the model and the decoder apart is
the first habit this book asks of you, because "the model said so" and "our decoder picked so" are
different claims, and later chapters will need the difference.

A word about the entries themselves. Inside the model the last position yields one raw score per
vocabulary entry — the logits — and a softmax turns those scores into the numbers of Figure 1-1:
non-negative, summing to one. Nothing is special about the token that wins; the most probable token
can still be wrong for the story, and in Figure 1-1 the top entry is punctuation, not a word. The
vocabulary here has two thousand and forty-eight entries (chapter 2 shows where the entries come
from), so "the table" means a row of two thousand and forty-eight numbers, produced for every
position of the prefix and used at the last one.

Reading the table costs work proportional to the length of the prefix: every position of the input
passes through the whole stack, and only the last position's row is used. In this book's loop at
generation time the prefix is re-read with the cache on, one new token at a time; at training time
it is read once for every position at once, because training wants a row for all positions (chapter
9). The same model, the same table, two different reads — and the numbers in this book's reports say
which one was measured.

Eleven million parameters is small. That is the point: small enough that every number in this book
is a real logged run on hardware you can rent for an hour, small enough that a reader can recompute
the loss in chapter 4 with a calculator. The project's reports record a config hash, a checkpoint
hash and a tokenizer hash in their headers, so the table in Figure 1-1 can be traced backwards to
exactly which weights and which tokenizer produced it.

Notice too what the model never sees: it has no memory of earlier calls, no notes, no outline of the
story. At every step its entire input is the tokens of the prefix — the prompt tokens the project
prepends, then whatever has been appended since. A symptom follows immediately: if the prefix ends
in the middle of a sentence, the most likely continuation is a continuation of a sentence, not an
answer to a question. Chapter 25 makes that symptom the centre of its argument.

## The formula

Write the table as a conditional probability. For the token at position $t$,

$$ p\left(x_t \mid x_{<t}\right) $$

is one entry of the table the model produced after reading the prefix $x_{<t}$. A whole string is
worth the product of its entries, because each token is scored given everything before it:

$$ p\left(x_1, x_2, \dots, x_T\right) = \prod_{t=1}^{T} p\left(x_t \mid x_{<t}\right) $$

Take a vocabulary of four words, a prefix, and a table that gives the next token
{{num:toy4.p_upon}} and the one after it {{num:toy4.p_true}}. Then the two-token string
`upon a` is worth {{num:toy4.chain.upon_a}}: multiply the two entries, $0.50 \times 0.30$, and you
have the probability of that string under the model. Chapter 4 turns this product into the number
training actually minimises; chapter 3 computes a four-word table by hand.

The decoder is the rule that turns the table into a token. Take the single largest entry and you are
reading greedily; divide the entries by a temperature, keep the smallest set whose probabilities
reach a threshold, then draw — that is the sampled decoder the report runs beside it. Both are a few
lines of arithmetic outside the model (chapter 23 takes them apart).

One small detail of the formula matters later. The first token of every sequence in this project is a
special begin-of-sequence id, prepended by the tokenizer wrapper; the prompt is then scored as the
tokens after it. That is why the prompt ids of Figure 1-1 are five numbers long for four words: one
special token, then the ids of the four words. Chapter 2 is about those ids; here it is enough to
know the model sees tokens, not letters.

## Where to look in TinyLLM

In `tinyllm/sample.py`, `SAMPLE_PROMPTS` lists the six prompts (the first one is the prompt of
Figure 1-1) and `SAMPLE_DECODERS` lists the two decoders: greedy with temperature 0, and sampled
with temperature {{num:c11m.samples.temperature}} and top_p {{num:c11m.samples.top_p}}.
`generate_samples` turns each prompt into `[BOS_ID, *tokenizer.encode(prompt)]` and calls
`model.generate` once per decoder:

```python
prompt_ids = [BOS_ID, *tokenizer.encode(prompt)]
x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
row = {"prompt": prompt, "outputs": {}}
for j, (name, temp, top_p) in enumerate(SAMPLE_DECODERS):
    ids = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=temp,
        top_p=top_p,
        seed=seed + 10 * i + j,
        use_cache=True,
        eos_id=EOS_ID,
    )
```

In `tinyllm/model.py`, `Llama.generate` is the loop that produced Figure 1-1: append a token, feed
the whole sequence back, read the last row of logits, call `sample_token`, append again — up to
`max_new_tokens` times. With `use_cache=True` it feeds only the newest token and reuses what it
already computed; that cache is the difference between training and inference (chapter 18). The
`sample_token` helper is where temperature 0 turns into the pick-the-largest rule and a positive
temperature turns into a draw, so a reader who wants to see both decoders in one function reads nine
lines there.

Two counting notes, so the report is readable when you open it. The six prompts are a fixed pack,
chosen once and reused: a fixed prompt pack makes two checkpoints comparable, because the same text
is scored under both. And the seed given to the sampled decoder is not one number for the whole
report: it is derived per prompt and per decoder from a base seed, which is what makes each of the
twelve sampled outputs reproducible on its own.

## The lab

From the TinyLLM checkout, generate the sample report yourself:

```
python -m tinyllm.sample --config configs/c11m.yaml --ckpt runs/archive/c11m-v0.1.pt \
  --tokenizer data/tok2048.model --out tmp/samples.md --device cuda:0 --max-new-tokens 128
```

It writes a markdown file with a header (checkpoint, tokenizer, device, decoders, seed) and then,
for each of the six prompts, the greedy text and the sampled text. The greedy text for the first
prompt begins exactly as quoted above, and because greedy decoding is deterministic it is the same
line on every run — that is the report this chapter cites, and
`facts/experiments/01-1-next-token.md` records the two-step table of Figure 1-1 with the command that
produced it. The sample decoder uses `max_new_tokens` = {{num:c11m.samples.max_new_tokens}} and a seed
drawn from a base of {{num:c11m.samples.seed_base}}, so its text is reproducible too, just not
identical to the greedy text.

Read the output as a sceptic. If the greedy line changes between two runs of the same command, the
environment is not what the header says — a different checkpoint, a different tokenizer, a different
decoder default — because there is no randomness in greedy decoding to blame. If the sampled line
changes while the greedy line does not, the only suspect is the seed. And if the greedy line is
fluent while the sampled line is not, the model is fine and the temperature is simply too high for
this checkpoint; that is information about the decoder, and it is cheap to obtain: one command, one
file, twelve blocks of text, all from the same table.

## Three common misreadings

**Misreading 1 — "the model understands the sentence".** Nothing inside the forward pass stores a
meaning, a summary, or a plan: it returns logits, one row per position, and only the last row is
used to pick the next token. What the model has learned is which continuations are common after
which prefixes. That is why the same table can produce a fluent story and nonsense: fluency is a
property of the learned distribution, not of a comprehension the model holds. A test that only
checks "does the paragraph read well" therefore cannot tell a model that learned the structure of
the stories from one that memorised examples — chapter 24 measures which of the two happened here.

**Misreading 2 — "greedy is the model's answer, sampling is noise".** The table is the model; the
decoder is a rule applied on top of it. Greedy decoding can get stuck in a loop of repeated phrases,
and sampling can wander off a story that greedy would finish; neither is more "the model". If a
claim depends on decoding, state the decoder beside it — chapter 23 shows how much can change.
"Temperature 0" is often described as removing randomness, which is true but misleading: it replaces
drawing with an argmax, a different rule, and the text it produces is a different sample from the
same distribution.

**Misreading 3 — "the model writes one word at a time because it plans one word at a time".** It
would make no difference to the arithmetic whether it planned; the loop simply reads the prefix,
scores every token, appends one, and reads again. Coherence over a paragraph is a property of the
prefix-conditioned distribution over many steps, and a long enough story can drift because nothing
in the loop remembers what the beginning promised. When a later chapter says a fine-tuned model
"obeys", the claim is always about what the distribution puts on which tokens after which prefix,
not about an intention held somewhere inside the model.

### Self-check

1. After the prompt `Once upon a time` the top entry of the table is the comma with probability
   {{num:fig_01_1.step1.top1_p}}. What does greedy decoding append, and what does the table look like
   after the comma has been appended?
2. A four-word table gives one token {{num:toy4.p_upon}} and the next {{num:toy4.p_true}}. What
   is the probability of the two-token string under the chain rule?
3. Two decoders read the same table and emit different texts. Which of the two is "the model's
   answer"?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| greedy output of the first prompt | `Once upon a time, there was a little girl named Lily. …` | `reports/2026-07-25-samples.md` |
| comma probability after the prompt | {{num:fig_01_1.step1.top1_p}} | `facts/experiments/01-1-next-token.md` |
| " there" probability after the comma | {{num:fig_01_1.step2.top1_p}} | `facts/experiments/01-1-next-token.md` |
| sampled-decoder settings | T = {{num:c11m.samples.temperature}}, top_p = {{num:c11m.samples.top_p}}, max_new_tokens = {{num:c11m.samples.max_new_tokens}} | `reports/2026-07-25-samples.md` |
