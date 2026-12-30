<!--
status: draft
kind: demo
evidence: facts/experiments/E5.md; data/tok2048.checks.json; experiments/E5_template_render.py
-->

# 26 · A dialogue is a format

## The question

A chat model reads a conversation. What does a conversation look like as text — and what does it
cost in tokens?

## Intuition first

Chapter 25 left three things missing: a role boundary, a turn end, and a question→answer
distribution. A chat template is the string format that supplies the first two and marks where the
third should be learned. The idea is almost embarrassingly plain: write the conversation as text
with markers for who is speaking, put a boundary before every turn, and let the model learn from
data that always has those markers in the same places.

What is *not* plain is that the markers are tokens, and the tokenizer decides what they cost.
TinyLLM's tok2048 has no reserved role tokens — its vocabulary was learned on stories, not on
dialogues. So a role word is spelled out like any other word and split into pieces. Figure 26-1
shows the render from experiment E5: the dialogue `<s> User: Hi! </s> <s> Assistant: Hello! </s>`
as {{num:chat.render.tokens}} token chips, with the id of each chip underneath.

<figure>
{{#include ../../../figures/26-1-a-dialogue-is-a-format.en.svg}}
</figure>

Figure 26-1 · A dialogue is a format: the E5 template rendered with tok2048 — two turns,
{{num:chat.render.tokens}} tokens in all, four of them the BOS/EOS boundaries (ids
{{num:chat.bos_id}} and {{num:chat.eos_id}}), and {{num:chat.role.pieces}} pieces for each role
word (`▁ U s er :`, `▁A ss ist ant :`), {{num:chat.role.share_pct}}% of the render spent on the two
role markers alone

Read the figure with two questions in mind. First, which chips carry the *fact* that this is a
dialogue? Not many: the two role words, {{num:chat.role.pieces}} pieces each, plus the four
boundary tokens. Everything else (`Hi!`, `Hello!`) is content the model could have seen in a story, and a `Hi!` in a story is not a greeting — it is the same three pieces.
Second, why are the boundaries there twice per turn? Because in this vocabulary the only
end-of-turn token is `</s>` — the EOS the tokenizer already had for story ends (id
{{num:chat.eos_id}}), and the BOS (id {{num:chat.bos_id}}) starts each speaker's turn. A dialogue
of two one-word turns is {{num:chat.render.tokens}} tokens, not six, and the format — the part that
carries the structure — is {{num:chat.role.share_pct}}% of it.

A minimal template has two roles and two boundaries; real chat templates have more slots — a system
message, sometimes a tools block, sometimes thinking markers — and each slot is a few more tokens
and one more thing that must appear identically in fine-tuning data and at inference. The
temptation is to treat the template as a prompt convention invented at inference time, the way
chapter 25's `Q: … \nA:` was. E3 showed what that buys on a base model: nothing, because the
model reads the convention as text. The template matters for the opposite reason: it is the part
of the input the fine-tune *also* saw, and its markers are where the roles become learnable. In
this book's minimal version the markers are `User:` and `Assistant:` with BOS/EOS boundaries; the
same argument scales to any template, and the question "which slots does it need" is really "which
distinctions does the fine-tuning data have to teach".

Here is the design trade the render exposes. A project can either spell roles out (`User:`,
`Assistant:`) or reserve special tokens (`<|user|>`, `<|assistant|>`). Spelled-out roles need no
tokenizer change: the pieces exist, their embeddings were trained on stories, and the cost is
paid in tokens — five pieces per role word here. Reserved tokens are one chip each and unambiguous
— the string `User:` can also occur inside a story, and then a model has to use context to tell a
role from prose — but their embeddings start untrained (they were never in pretraining), and they
have to be added *before* the tokenizer is trained (chapter 14's manifest hashes the tokenizer;
adding a token later means a new tokenizer file and a new vocabulary id). TinyLLM's Era B
tokenizer is already trained, so the render uses the spelled-out option. Saying "the model sees a
role marker" is therefore not one thing: it is either five ordinary pieces that mean role here
and word elsewhere, or one reserved piece whose meaning is learned from scratch during fine-tuning.

## The formula

The template is a string concatenation with placeholders. In the smallest form TinyLLM can render:

$$ \text{turn}_i = \langle \text{BOS} \rangle \\; \text{role}_i{=} \text{text} \\; \langle \text{EOS} \rangle, \qquad \text{dialogue} = \text{turn}_1 \cdots \text{turn}_k $$

The token count is the sum of the parts, and each part is a count the tokenizer decides:

$$ n_{\text{render}} = \sum_{i=1}^{k} \left(2 + |\text{role}_i| + |\text{text}_i|\right) $$

For E5's two turns: turn 1 has 2 boundaries + {{num:chat.role.pieces}} role pieces + 3 content
pieces = 8 non-boundary pieces and 10 tokens; turn 2 has 2 + {{num:chat.role.pieces}} + 4 = 9 and
11 tokens; {{num:chat.render.tokens}} tokens in all — which is the handcalc identity
`chat.render.tokens` and the sum of the two turn counts. The share spent on roles is the role
pieces over the total: `chat.role.share_pct` = {{num:chat.role.share_pct}}%.

Two consequences worth writing as formulas. First, the window: a {{num:chat.render.tokens}}-token
template in a 512-token window leaves a little over 490 tokens for content, and that is only for a
two-line hello — a template with a system block plus a real answer eats a visible fraction of the
window (chapter 25's budget note). The cost of roles scales with the number of turns, so a long
conversation spends a growing share on structure:

$$ \text{overhead share} = \frac{k \cdot (2 + |\text{role}|)}{n_{\text{render}}} $$

Second, the supervision: the template says where the assistant's turn is, and the SFT objective
(chapter 28's mask) does the rest — prompt positions get `labels = -1`, the response tokens keep
their labels and are scored. That is the whole mechanism by which a format becomes a behaviour: the
template tells the objective which tokens are "the reply". Without it, the mask has nothing to
select; with a broken template (a missing boundary, a role spelled differently than in the
fine-tuning data) the model is reading a format it never learned. Which is why the template has to
be *the same* in the data and at inference time — usually it is a single format string in a single
place, and that is the point of writing it down instead of retyping it.

Two more arithmetic notes keep the template honest. The boundary tokens are not free either: each
turn pays two (a BOS and an EOS), so the {{num:chat.render.tokens}}-token render contains four
boundaries and only {{num:chat.turn1.tokens}} + {{num:chat.turn2.tokens}} non-boundary pieces —
the boundaries alone are a fifth of the tokens in a two-word dialogue, and their share is
`4 / 21`. In a long answer the boundary share falls; in a chatty short-turn conversation it rises.
And the loss sees the template exactly once per position like everything else: the template does
not get a special loss, it gets a mask. Whether a position is prompt or reply is decided by the
`labels` tensor (chapter 28), not by the format string — the string only makes the distinction
*visible to the data*.

## Where to look in TinyLLM

`experiments/E5_template_render.py` is the whole thing in one file: it loads
`data/tok2048.model` with sentencepiece, encodes the two turns with the template string, and
prints ids, pieces and the arithmetic above; the sha256 of the tokenizer it used is recorded in
`data/tok2048.checks.json` and in `facts/experiments/E5.md` (the tokenizer is part of the model's
identity — chapter 14's manifest hashes it). The vocabulary metadata you see in the render —
`unk=0`, `bos=1`, `eos=2`, 2048 pieces — is in the sentencepiece model itself and in
`data/tok2048.vocab`. There is no template code in `tinyllm/` yet: the book's phase 2 (the
post-training chapters, 27 onward) is where the template becomes a function, the mask becomes a
tensor and the fine-tune reads `--init-from` (chapter 27's plan). Today the honest statement is
what E5 says: a render fixes the format and nothing more — the ids, the counts and the boundary
choice are all a render can tell you.

Two neighbouring files complete the picture. `tinyllm/data.py` tokenizes stories with the same
2048-piece tokenizer and never inserts role tokens (chapter 14) — that is why the role word
"User" is pieces, and why the pretraining window has no place a role could be. `tinyllm/sample.py`
(chapter 1, chapter 25) prompts the base model with six story openings, not with a template, for
the same reason: there is no template in its training distribution.

The same template on a real SFT pair, with every scored position marked, is Appendix I, §4.

## The lab

Run E5 and compare with the figure — the script needs sentencepiece and does not touch any weights.
It prints its own numbers next to the handcalc keys, so a drift in the tokenizer or a typo in the
template would show up as a mismatch immediately:

```
../TinyLLM/.venv/bin/python experiments/E5_template_render.py
```

Check the counts against the figure: {{num:chat.render.tokens}} tokens in all, {{num:chat.role.pieces}}
pieces per role marker, bos {{num:chat.bos_id}}, eos {{num:chat.eos_id}}, unk {{num:chat.unk_id}},
share {{num:chat.role.share_pct}}%. Then edit the template in the script: try `<|user|>` as a plain
string in place of `User:` and watch the tokenizer split it into its own pieces — that is the
moment you see why a reserved token has to be added at tokenizer training time, not at fine-tuning
time. A second exercise: write the same dialogue with a shorter role word (`U:`), count pieces,
and compute the overhead share — the format's price is a design variable, not a constant. A third:
add a third turn (two turns of the same size) and see the overhead share climb while the content
stays nearly fixed — the arithmetic of the formula above, by hand.

## Common misreadings

**Misreading 1 — "the template is cosmetic; the model reads the words".** There is no other
channel: the model receives token ids and their positions (chapter 17's RoPE has no "role"
dimension). If the template is not in the text, it is not in the model's input. And if it is in the
text, it is just tokens — which is why the same role word can be read as prose when it appears in a
story. A template is therefore best treated as a piece of the *data schema*: it belongs in one
constant, is covered by the data hash, and any change is a change of dataset, not of settings.

**Misreading 2 — "reserved special tokens are strictly better".** Reserved tokens buy a clean,
single-chip marker and no collision with story text; they cost an embedding trained from scratch
and a decision at tokenizer time. Spelled-out roles reuse embeddings the model already has and
keep the tokenizer frozen, at a few extra tokens per turn. E5 renders the spelled-out option
because tok2048 is already trained; that is a constraint of this project, not a universal best
practice.

**Misreading 3 — "the end-of-turn must be EOS".** In this project's render it is: EOS is the only
boundary in the vocabulary, so the template puts one at each turn's end. A project with a reserved
`<|end_of_turn|>` token would do differently, and the loss would learn whichever one the data puts
there. The mechanism is "a token whose probability is trained up at the end of an answer"
(chapter 25); which id plays that role is a format choice — and the only test is whether the fine-tuning data
uses it consistently.

### Self-check

1. Write the token count of an E5-style dialogue with three turns, using {{num:chat.role.pieces}}
   pieces per role word. What is the overhead share?
2. Look at Figure 26-1: which ids are boundaries, which are role pieces, and which are content?
3. Why can `User:` be ambiguous in a way that `<|user|>` is not — and what does that ambiguity cost?
4. In the SFT objective (chapter 28), where does the template enter: into the loss, into the data,
   or into the mask? Explain the three separately.
5. The tokenizer sha is in `data/tok2048.checks.json`. Why does the book hash the tokenizer instead
   of just saying "tok2048", and what would break if it changed?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| tokens in the E5 render | {{num:chat.render.tokens}} | `facts/handcalc.toml` `chat.render.tokens` |
| turn pieces (non-boundary) | {{num:chat.turn1.tokens}} / {{num:chat.turn2.tokens}} | `chat.turn1.tokens`, `chat.turn2.tokens` |
| pieces per role marker | {{num:chat.role.pieces}} | `chat.role.pieces` |
| share of the render on the two role markers | {{num:chat.role.share_pct}}% | `chat.role.share_pct` |
| boundary ids | bos {{num:chat.bos_id}}, eos {{num:chat.eos_id}}, unk {{num:chat.unk_id}} | `chat.bos_id`… |
| the ids under each chip | see Figure 26-1 | `facts/numbers.toml` `fig_26_1.id.*`; `facts/experiments/E5.md` |
| the render itself | `experiments/E5_template_render.py` | chapter 26's E5 page |
