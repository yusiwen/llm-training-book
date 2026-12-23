<!--
status: draft
kind: demo
evidence: facts/experiments/E3.md; reports/2026-07-25-samples.md; experiments/E5_template_render.py
-->

# 25 · Why a base model cannot chat

## The question

It writes stories that read like stories. Why can it not hold a conversation — and what would it
take?

## Intuition first

Chapter 5 gave the one-line answer: the loss has no term for obeying. This chapter makes the
answer concrete by looking at what a chat needs that a fiction corpus never contains. There are
three separate things, and a base model has none of them.

<figure>
{{#include ../../../figures/25-1-a-base-model-has-nowhere-to-stop.en.svg}}
</figure>

Figure 25-1 · A base model has nowhere to stop: E3 prompt 1 continued greedily for
{{num:fig_25_1.tokens}} tokens — the bar at each step is the probability of the token the model
chose; it ranges from {{num:fig_25_1.p_min}} to {{num:fig_25_1.p_max}}, the first token of the
answer is only a {{num:fig_25_1.first_p}} favourite, and the model's probability for the
end-of-sequence token never exceeds {{num:fig_25_1.eos_p_max}}

*No role boundary.* The prompt and the continuation are one string. The model has no way to tell
"this is the user's sentence" from "this is mine": a role is a marker in the text, and the training
corpus had no such markers. The prompt pack of `sample.py` — `Once upon a time` and five other
story openings — is the natural input shape for this checkpoint, and the template of chapter 26
is the machine that adds the boundary.

*No stopping.* EOS exists in the tokenizer and was only ever seen at the end of a story. In this
prompt it is very improbable at every step (never above {{num:fig_25_1.eos_p_max}}), so the
decoder runs the whole {{num:fig_25_1.tokens}}-token budget and ends mid-sentence (`… a big,
white`). A chat turn ends because the fine-tuning data put an end-of-turn token after every
answer, which makes it probable there.

*No question→answer distribution.* The first token the model picked in Figure 25-1 is a space
({{num:fig_25_1.first_p}}), the second continues `Q` — `Quick!` — a new exclamation, the
statistically ordinary thing to follow a full stop. An answer would be a different distribution
over the same vocabulary: proper nouns, short declarative phrases. That distribution was never
in the training data, so it was never learned.

A conversation, as a data structure, is not a story. A story can contain dialogue — the corpus is
full of it — but the speakers are marked the way prose marks them (`Lily said`, `said the little
girl`), not with an alternating machine-readable field. A chat transcript is a sequence of
records: who speaks, where a turn begins, where it ends. The base model has seen the first thing
and never the second; when you hand it `Q: … \nA:` you are inventing a record format it was not
trained on, and the only thing it can do with invention is treat it as text.

That is also the honest limit of prompt engineering, and it is worth stating before the fix.
Few-shot prompts really do steer a base model: a handful of `Q: … A: …` examples can push the
continuation a long way toward answering, and this is the in-context learning that made large base
models useful before anyone fine-tuned them (Brown et al., 2020). But steering with examples is
fragile in a specific way: nothing in the weights knows the instruction is *binding*. The
probability mass after `A:` still comes from a prefix match against the corpus, so a prompt that
works for one question can wander for the next, and the model will happily continue a question it
should have answered. The distribution has no place where "obey" could be written; examples only
narrow which part of the text distribution you sample from. That is why the field's answer was
not better prompts but a training step: show the model thousands of `question → answer` pairs,
score only the answer, and the conditional distribution is reshaped where the data says so.

Now the honest part: a base model is not *incapable* of useful work — it is a spectrum, and
the word "chat" hides it. A base model can be steered by its prefix: give it a few worked
examples and it continues the pattern, which is the in-context learning GPT-3 documented (Brown
et al., 2020) and which an instruction-tuned model still relies on. What it cannot do is treat a
question as a request *by default*, because the loss never rewarded that. InstructGPT (Ouyang
et al., 2022) is the step that added it: fine-tune on human demonstrations first (chapter 29's
SFT), then on ranked comparisons with a reward model (chapter 32 onward). Both papers leave the
architecture alone; the change is data and objective. E3's five continuations are the "before"
of that story, and chapter 29's report is the "after".

A second consequence is about knowledge, not format. Even a perfectly formatted question can only
be answered if the answer is somewhere in the model's conditional distributions, and this
corpus — TinyStories, children's stories (chapter 12) — has almost no encyclopedic text. A
question about a capital city is out of distribution twice over: the format is not there and the
fact is not there. That is not a flaw of TinyLLM; it is what "small model on small data" means
(chapter 20). It is also why the "before/after" comparison for chat has to be fair: SFT teaches
the format on data the base model can already read; it does not add facts the corpus never had.

## The formula

The pretraining objective averages over the positions of the text; written as a conditional
distribution it says exactly one thing:

$$ p_\theta(x_t \mid x_{<t}) \quad\text{estimated on}\quad (x, t) \sim D_{\text{pretrain}} $$

Every token is a prediction given the tokens before it. A conversation would need a *second*
conditioning variable — who is speaking and whether the speaker is the assistant — and the
pretraining data never carried it in a form the model could use. What the template supplies is
that variable, as text (chapter 26): special tokens, an end-of-turn token, and a system block. A
chat model's probability is still $p_\theta(x_t \mid x_{<t})$, but the prefix now contains
`<|user|>` or its equivalent, and the fine-tuning data makes the distribution after that prefix
the assistant's turn:

$$ \mathcal{L}\_{\text{SFT}}(\theta) = \frac{1}{N\_{\text{resp}}} \sum\_{(x,t) \in D\_{\text{SFT}}:\ t \in \text{response}} -\ln p\_\theta(x\_t \mid x\_{<t}) $$

Same $-\ln p$, different window (chapter 28 measures the difference on a toy). The end-of-turn
is not a new mechanism either: it is a token whose probability is trained up on the position that
ends an answer — the same EOS id, now in a place where the data puts it at the end of every turn.
E3's measurements are the control: before SFT, the highest `p(EOS)` over 32 steps was
{{num:fig_25_1.eos_p_max}}.

One detail of the template worth knowing before chapter 26: a template is a string *made of
tokens*, so the separator tokens have to exist in the vocabulary. If the vocabulary has no
`<|user|>`-like piece, fine-tuning cannot introduce one — it can add it to the tokenizer, but then
the embedding for that piece starts untrained. That is why phase-2 data and tokenizer decisions
(what gets a reserved special token, whether a `byte_fallback` is on) are part of the chat story,
and why E5 renders the template with the final tok2048 rather than imagining it: the render makes
visible which ids the separators actually have, and whether they were in pretraining at all.

## Where to look in TinyLLM

`tinyllm/sample.py` is the base model's interface: `SAMPLE_PROMPTS` is six story openings, and
`generate()` takes `eos_id` so a continuation may stop if the model ever decides. It does not:
E3's run shows the model using the full budget. `tinyllm/data.py` prepares whole stories
(`DocumentSampler`, chapter 14) and nothing else — no template, no role field.
`experiments/E5_template_render.py` renders the first chat template with tok2048 (see chapter 26
for what a template is made of); it is a rendering exercise, not a trained model, and its value is
to show exactly which tokens would be added. `tinyllm/evaluate.py` scores stories (chapter 6's
`add_bpb`) — the honest evaluation for a base model, and not an instruction-following metric.
The three pieces a chat needs are therefore visible in code as absent: no role in `data.py`, no
learned end-of-turn in `sample.py`, no Q→A in the corpus.

## The lab

Look at the per-token probabilities behind Figure 25-1. The script needs the TinyLLM venv and runs
on CPU:

```
../TinyLLM/.venv/bin/python experiments/E3_base_continuation.py --probs
```

It prints the 32 chosen-token probabilities of prompt 1 and the maximum `p(EOS)`; all five
numbers of the figure ({{num:fig_25_1.tokens}} steps, first p {{num:fig_25_1.first_p}}, min
{{num:fig_25_1.p_min}}, max {{num:fig_25_1.p_max}}, `p(EOS)` max {{num:fig_25_1.eos_p_max}})
are in `facts/numbers.toml`. Check two things: the chosen token is never near probability 1 —
the base model is not "sure of the answer", it is picking the most ordinary continuation — and
`p(EOS)` is tiny at every step, so no turn end is being considered. Then run the fixed prompt
pack (`sample.py`, the 2026-07-25 report, `max_new_tokens` {{num:c11m.samples.max_new_tokens}})
and see the same model writing fluent story text for its intended prompts: the capability is real;
the format it was trained for is the story, not the dialogue.

Two numbers from the lab are worth writing down side by side. The model's best token is chosen
with probability between {{num:fig_25_1.p_min}} and {{num:fig_25_1.p_max}} — certainty is not the
problem, it never occurs — while the turn-end token stays at or under
{{num:fig_25_1.eos_p_max}}. In a chat model those two numbers reverse roles at the end of a
turn: `p(EOS)` climbs toward the top of the distribution at the last token, which is exactly what
"the answer is finished" means in this vocabulary. A model that "cannot chat" is not one with a
broken probability table; it is one whose table has no column for the role and no row for the
turn.

## Common misreadings

**Misreading 1 — "it knows the answer and will not tell me".** It does not have "the answer" as a
unit of knowledge; it has a distribution over next tokens given a prefix. The first tokens after
`Q: …\nA:` are the top of that distribution, and they spell `Quick!` in the run above — a
sentence, not a proper noun. Knowledge in a language model is a property of these conditional
distributions, not a store of answers hidden behind a refusal. E3 spells this out: greedy runs the full {{num:fig_25_1.tokens}} tokens with `p(EOS)` never above
{{num:fig_25_1.eos_p_max}}; it does not stop because stopping is nearly absent from the corpus at
that point, not because it is being stubborn.

**Misreading 2 — "so you have to retrain it from scratch to chat".** No: the base model is the
starting point. Supervised fine-tuning starts from this checkpoint and changes the data and the
window (chapters 28–30); preference learning adds a reward term after that. That an 11M model with
{{num:era_b.c11m.val_bpb}} validation bpb cannot chat is not a defect in the pretraining — it is the pretraining
working as specified (chapter 5). Nor does the fix touch the vocabulary: `--init-from` loads the weights and starts a fresh optimizer
without editing one line of phase 1 (chapters 27 and 29); chapter 26's template and chapter 27's
pairs derived from the corpus are the first two pieces to add, and the training window is the third.

### Self-check

1. List the three things a chat needs that pretraining data does not supply, and name the chapter
   where each is acquired.
2. In Figure 25-1, why is the first chosen token's probability ({{num:fig_25_1.first_p}}) more
   informative than the max ({{num:fig_25_1.p_max}})?
3. What would the highest `p(EOS)` over the 32 steps look like for a fine-tuned chat model, and
   why ({{num:fig_25_1.eos_p_max}} is the base model's value)?
4. Is "a base model can be steered by a few examples" consistent with "it cannot chat"? Explain
   with the formula of this chapter.
5. Which evaluation would tell you that a chat model answers? Which one tells you the base model
   is a good language model?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| E3 prompt 1: greedy steps, chosen-token p range | {{num:fig_25_1.tokens}} / {{num:fig_25_1.p_min}} – {{num:fig_25_1.p_max}} | `facts/experiments/E3.md` |
| E3 prompt 1: first chosen token's p | {{num:fig_25_1.first_p}} | same page; Figure 25-1 |
| E3 prompt 1: highest `p(EOS)` in 32 steps | {{num:fig_25_1.eos_p_max}} | same page |
| E3: five prompts, answered | {{num:e3.prompts}} / {{num:e3.answered}} | same page |
| fixed prompt pack, budget | {{num:c11m.samples.max_new_tokens}} tokens | `reports/2026-07-25-samples.md` |
| the base interface | `SAMPLE_PROMPTS` (six story openings), `generate(..., eos_id=)` | `tinyllm/sample.py` |
| the template render | `experiments/E5_template_render.py` | chapter 26 |
