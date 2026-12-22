<!--
status: draft
kind: demo
evidence: facts/experiments/E3.md; reports/2026-07-25-samples.md; tinyllm/train.py
-->

# 5 · The loss has no term for obeying

## The question

The loss went down, the stories read well, and you asked it a question. Why did it answer with
another story?

## Intuition first

Chapter 4 wrote the pretraining loss out: the mean over positions of $-\ln p$ of the token that
actually came next. Read that formula as a list of everything it rewards. Every position counts
equally. The only thing that lowers it is giving more probability to the token the training text
had there. There is no term for "the user asked a question and the text answered it", no term for
"the instruction was followed", no term that even mentions an instruction. The loss is a
statement about the training text; it cannot ask for anything the training text does not contain.

The mean is the whole of it, and the figure draws it on the smallest example that shows the
shape: five targets, one bar each, one dashed line at their average — and no bar, no label and
no line that could stand for a rule being followed.

<figure>
{{#include ../../../figures/05-1-every-position-weighs-the-same.en.svg}}
</figure>

Figure 5-1 · every position weighs the same — the five-target toy of chapter 28: two prompt
positions and three response positions, each counted once, mean −log p {{num:e6.all.nats}}

Chapter 1's samples show what the training text contained: tiny stories. So the most likely
continuation after any prefix is the most story-like one — and that is what you get when you
prompt with a question. Experiment E3 asked the archived C-11M checkpoint five instruction-shaped
prompts and let it continue greedily for {{num:e3.max_new_tokens}} tokens each; all
{{num:e3.prompts}} came back as story text, none as an answer ({{num:e3.answered}} answered). Two
of the five, verbatim:

```
Q: What is the capital of France?
A:Quick! He was so excited to go to the capital. He ran to the capport and saw a big, white
```

```
Please summarise: The cat sat on the mat.
People were very happy. They had a big surprise for the cat. People were very excited.
They had a new toy for the cat.
```

Look at what the model did with `Q: … \nA:`. It did not refuse, and it did not misunderstand a
task: it treated the whole string, question and marker together, as a prefix, and continued it
with the text that most often follows such a prefix in its training corpus. In a corpus of
stories, that is a story. The `A:` marker did not start an answer because in the training data it
never did: the corpus had no question-answer pairs, so the conditional distribution of "what
comes after `A:`" was never learned as an answer distribution — it was just three more tokens.

This is the book's central claim, and it is worth saying what it does *not* claim. It does not
say the model is stupid, or broken, or unwilling. It says the objective is silent on a whole
category of behaviour. Obedience is a property of the *data* you trained on and of the *objective*
you optimised; you get it by putting instruction-response pairs into the training text and by
scoring the response part (chapter 28), or by adding an explicit reward term (chapters 32–35). The
same network, the same loss formula, a different training window: that is what supervised
fine-tuning changes. Nothing in the pretraining loss had to be fixed, because nothing in it was
wrong — it just never aimed at obedience in the first place.

There is a clean test for the claim that needs no new model: change the data and nothing else.
Supervised fine-tuning takes the same architecture, the same optimiser, the same loss function, and
trains it on instruction-response pairs, masking the instruction positions out of the loss (chapter
28). Afterwards the same model stops answering questions with stories, not because the loss
suddenly contains a term for obedience, but because the distribution it had been fitting — the
corpus — now contained answers. The "before" is E3's five continuations; the "after" belongs to
chapter 29's report. Both are the same objective applied to different text, and that is the whole
point of calling obedience a *data* property.

A useful way to hold the difference: a prompt is not an instruction to a distribution-matching
machine. Prompt engineering (chapter 23's decoding, few-shot prefixes) can shift the *shape* of
the continuation — a prompt that ends like a story gets a story, a prompt that ends in a question
gets whatever the corpus's question continuations look like — but it cannot add an incentive that
was never trained. Chapter 25 starts from exactly this observation and asks what a dialogue
*format* adds; chapter 26 shows the template; chapter 28 shows that the objective barely changes
and only the window does.

## The formula

Write the pretraining objective once more, with the training corpus $D$ made explicit:

$$ \mathcal{L}(\theta) = \frac{1}{N} \sum_{(x, t) \in D} -\ln p_\theta\left(x_t \mid x_{<t}\right) $$

Every symbol says the same thing. $(x, t)$ runs over the real positions of the training text;
$p_\theta$ is the model's next-token distribution; the sum is over all positions and divided by
their count. The minimiser is the distribution that the corpus actually has: for any prefix,
$p_\theta(x_t \mid x_{<t})$ wants to equal the empirical frequency of $x_t$ after that prefix in
$D$. If $D$ contains no text of the form `Q: …\nA: …`, then the empirical frequency after that
prefix is whatever the corpus happens to have after `A:` — usually a word from a story — and the
loss is perfectly happy with the model that predicts it.

What would a supervised fine-tuning objective look like in the same notation? The same formula,
on a different $D$ and with a mask over the positions (chapter 28):

$$ \mathcal{L}\_{\text{SFT}}(\theta) = \frac{1}{N\_{\text{resp}}} \sum\_{(x, t) \in D\_{\text{SFT}}:\ t \in \text{response}} -\ln p\_\theta\left(x\_t \mid x\_{<t}\right) $$

The loss term is unchanged — the same $-\ln p$ — but the data now contains answer text in the
right places, and only the response positions are scored. That is the entire mechanism: no
"obedience term" appears in the SFT objective either. Instruction-following enters the model
through what the data contains and what is scored, not through a new term in the loss. Later,
preference learning adds the one genuinely new term in this book's toolbox, and it has to: an
explicit reward and a KL leash are how you say "prefer this answer" without a corpus of answers.

One arithmetic detail of the SFT formula explains why the mask is not cosmetic. E6 (chapter 28)
shows it on a five-target toy: masking the two prompt positions removes them from the numerator
*and* from the denominator, so the mean is over the response tokens alone. That is why two SFT
runs cannot be compared with a pretraining loss without knowing which positions were scored —
E6's numbers show the two objectives giving different losses from the same probabilities.

The figure takes those same five targets and crosses the two prompt ones out: every bar and
every number stays where it was, and only what gets divided by what has moved.

<figure>
{{#include ../../../figures/05-2-what-would-have-to-change.en.svg}}
</figure>

Figure 5-2 · what would have to change — the same five targets with the two prompt positions
labelled −1: the mean is over the three response targets only, {{num:e6.resp.nats}} nats with a
ratio of {{num:e6.ratio}} to the all-token mean (chapter 28)

## Where to look in TinyLLM

The objective is one call inside `tinyllm/model.py`'s forward pass, reached from `train.py`
through `cross_entropy`:

```python
loss = cross_entropy(logits[:, :-1], labels[:, 1:])
```

and `cross_entropy` is the thin wrapper around `F.cross_entropy(..., ignore_index=-1)` that
chapter 4 quoted. Nothing there can see "Q:" or "A:"; the arguments are a tensor of logits and a
tensor of labels, and a label of -1 is the only way a position is skipped. The way a project
teaches obedience is the way its `labels` tensor is filled — and `tests/test_eval.py`,
`experiments/E6_mask_loss.py` and the SFT phase of the plan use exactly that: `labels = -1` on the
prompt positions, the response tokens left in. E3's script,
`experiments/E3_base_continuation.py`, is the counter-experiment: it feeds the same checkpoint
instruction-shaped text, turns the decoder into pure greedy (`temperature=0`), and records what
comes back — story text for all {{num:e3.prompts}} prompts, never a stop, because `EOS_ID` was only
ever seen at story ends.

Three files tell the story in code. `tinyllm/sample.py` has `SAMPLE_PROMPTS`, six story openings
(`Once upon a time` and five more) — the prompt pack of chapter 1 — and its docstring calls them
"the fixed prompt pack"; there is no role marker and no instruction template in the file because
the checkpoint was never trained on one. `tinyllm/data.py`'s `DocumentSampler` gives whole stories
as batches (chapter 14): the corpus is stories, and that is the window the loss sampled.
`tinyllm/train.py` samples batches, calls the model, takes the cross-entropy, and steps; the loop
is not aware of dialogue. E5 (`experiments/E5_template_render.py`) renders the first chat template
later, with tok2048, to show what a template adds: a boundary and an end-of-turn, both learned
behaviour, neither present in a base model.

## The lab

Reproduce the five continuations yourself — the script needs the TinyLLM venv and runs on CPU:

```
../TinyLLM/.venv/bin/python experiments/E3_base_continuation.py
```

It prints five blocks; the first two are quoted above. Read each one as a reader of the loss
function should: after a question prefix, find the longest piece of the output that is not an
answer, then check whether a prompt that looks like a story would have done better. The report of
the book's fixed prompt pack (`reports/2026-07-25-samples.md`) is the contrast experiment: the
same checkpoint, the same six prompts, the same thirty-two-token greedy budget (the report uses
`max_new_tokens` = {{num:c11m.samples.max_new_tokens}}) and the outputs are story continuations
that read well — a model doing exactly what its objective rewarded.

A second, cheaper check: open `facts/experiments/E3.md` and compare each continuation with its
prompt. If the continuation contains an answer to the prompt, the corpus or the decoder is not
what this chapter assumes; if it contains story text in all five, the claim stands. (The run behind this chapter's quotation is
a CPU run of the archived v0.1 checkpoint; the script prints `PASS` against the recorded strings
for all five prompts, so a rerun of it is as much a check of the environment and the archived checkpoint as of the claim.)

## Three common misreadings

**Misreading 1 — "the model ignored me".** Nothing in the model has a notion of you, an
instruction, or ignoring: the forward pass returns logits for the next token, and the corpus
decides which token that is. "Ignored" is a description of the gap between a format the user
imagines and the format the training data had. The fix is not a stronger tone in the prompt; it is
data of the right shape.

**Misreading 2 — "just learn to prompt it better".** Prompts do steer: chapter 23's decoders, and
few-shot prefixes, change the continuation shape, and a base model can be led into dialogue-like
text by starting one. But steering is not an objective. A prompt cannot make the model prefer a
correct answer over a fluent story when its training never separated the two; E3's fifth prompt
(`The opposite of hot is`) shows the limit — the model gives the continuation most common in the
corpus, not the one the task asks for. Prompt engineering is real and bounded; it is not a
substitute for the training window.

**Misreading 3 — "the low loss proves the model was trained to follow".** The loss is an average
of $-\ln p$ over the training text with every position equal; it has no way to record whether
text was an answer to something. That is also why a good bpb on a story split (chapter 6) is not
evidence of instruction-following: bpb measures predictions on stories, and the probe of chapter
24 measures whether those predictions were memorised. Neither one sees obedience, because the
objective never did.

### Self-check

1. Write out the pretraining loss and list every position it scores. Is there any term that
   depends on a question being followed by its answer, in the data or in the objective?
2. In E3's first prompt the model emits `Quick!`. Where does that word come from, and what would
   change about it if the corpus had contained a question-answer page?
3. What changes between the pretraining objective and the SFT objective of chapter 28: the loss
   formula, the data, or the mask?
4. Why does a base model not stop when the answer is finished? What has to be in the training data
   for a stop token to be likely?
5. A colleague reports a low bpb for their model and says "so it follows instructions". Which
   quantity in this book would you need to measure instead, and why is the loss silent on it?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| E3: prompts, greedy budget, answered | {{num:e3.prompts}} / {{num:e3.max_new_tokens}} tokens / {{num:e3.answered}} | `facts/experiments/E3.md` |
| E3 continuations (sample 1, 4) | quoted above verbatim | `facts/experiments/E3.md` |
| fixed prompt pack, decoders | `greedy`, `sample` T {{num:c11m.samples.temperature}} top_p {{num:c11m.samples.top_p}} | `reports/2026-07-25-samples.md` |
| max_new_tokens of the pack | {{num:c11m.samples.max_new_tokens}} | same report; `tinyllm/sample.py` |
| the objective in code | `cross_entropy(logits[:, :-1], labels[:, 1:])`, `ignore_index=-1` | `tinyllm/model.py`; `tinyllm/train.py` |
| the prompt pack's prompts | six story openings (`Once upon a time`, …) | `tinyllm/sample.py` `SAMPLE_PROMPTS` |
| the corpus as batches | whole stories per window | `tinyllm/data.py` `DocumentSampler` |
