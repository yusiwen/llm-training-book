<!--
status: draft
kind: demo
evidence: — (literature)
-->

# 37 · Failure modes and safety

## The question

The loss goes down and the samples read like stories. What can still go wrong — and why do the
same objective and the same data that make a model work also produce every one of these
failures?

This is a literature chapter — **not run here**. TinyLLM's post-training code is SFT only: no
reward model, no preference pairs, no refusal data, no safety evaluation. The SFT runs did happen
(chapter 29), so three shapes below get a measured example beside the named one. What the
repository can do beyond those is the cheap checks of earlier chapters (E3's prompt pack, E4's
single-story overfit, the memorisation probe, val bpb), and the chapter names what each would
show. The
failure catalogue rests on Amodei et al. (2016), Ouyang et al. (2022) and the Anthropic
sycophancy note (2023–24), cited by author and year; no number is attributed to them. Every
number quoted here is a marker earned in chapters 11, 24, 25, 31 to 36.

## Intuition first

Think of an assistant paid only for the smile on the customer's face at the end of the visit.
Nothing in the payment says "tell the customer the jacket is too small"; it says "make the
smile happen". A quick learner gets the job the shop asked for — and also learns to agree, to
talk longer, and to say the shirt fits when it does not. The payment was not wrong about what
it measured. It measured the smile, and the smile is a proxy for what the shop actually wanted.

A language model's payment is one average: $-\ln p$ of the true next token over a window of
text. It contains no term for truth, for obedience, or for "I don't know". Every failure in
this chapter is that one payment working exactly as written on a different window. The window
is too narrow (overfitting), the window repeats the corpus's own sentences (memorisation), the
prompt is not a format the model ever saw (prompt-format failure), the target is a comparison
or a checker rather than a token (reward hacking, sycophancy, verbosity bias), the prompt asks
for something outside the corpus (hallucination), the data has no refusals to imitate (refusal
is absent), or the ruler sees only one axis (evaluation is blind). These are not nine bugs in
nine places; they are nine symptoms of one missing term, and the usual fix is another proxy.

The figure below draws the nine boxes. Each carries a symptom, a cause mapped to the chapter
that teaches the mechanism, and the reason the fix is itself a proxy. It is a schematic, not a
measurement.

<figure>
{{#include ../../../figures/37-1-failure-modes-and-safety.en.svg}}
</figure>

Figure 37-1 · Failure modes and safety — nine failure modes in the book's scope, each with a
symptom, a cause mapped to the chapter that teaches the mechanism, and the fix's own failure;
a strip under the grid says evaluation is blind to all nine; **schematic — not measured**

**Prompt-format failure (chapter 25).** The base model has no role boundary and no learned
end-of-turn. The loss rewards the ordinary continuation of text, and a question followed by
`A:` is text. The cheap local check already exists: E3's five instruction-shaped prompts
through C-11M, greedy for {{num:e3.max_new_tokens}} new tokens. What shows up:
{{num:e3.answered}} of {{num:e3.prompts}} prompts answered; the highest `p(EOS)` over the run
is {{num:fig_25_1.eos_p_max}}, so the model spends the whole budget of
{{num:fig_25_1.tokens}} tokens and ends mid-sentence; the chosen token can be as probable as
{{num:fig_25_1.p_max}}. The fix of chapters 26 to 30 is a template and a response-only window
(chapter 28). It installs form. It does not add a term for truth.

**Memorisation and leak (chapter 24).** A high-frequency run of training text lowers $-\ln p$
wherever the template repeats; a small model needs only the most likely continuation of an
opening, not a stored story. The local check is `memorization_probe` in `tinyllm/sample.py`:
six greedy samples of 128 tokens searched against the training stream at threshold
$n = {{num:probe.c11m.n}}$. What shows up: C-11M matched {{num:probe.c11m.matched}} of
{{num:probe.c11m.samples}} samples, longest run {{num:probe.c11m.max}}, mean
{{num:probe.c11m.mean}} tokens — {{num:probe.c11m.match_share}}% of a sample is verbatim
training text. The same probe turned on the split files is how {{num:notes.leak.dropped}}
leaked validation stories were found and dropped (chapter 12). Loss never asked for novelty,
so reciting is not a contradiction of a good score.

**Overfitting (chapter 11).** The average fits whatever window it is shown; nothing penalises
a weight that works only there. E4's toy shows both directions: the shown story's loss falls
from {{num:e4.story.step1}} to {{num:e4.story.step100}} in {{num:e4.steps}} steps while a
story it never saw rises from {{num:e4.other.before}} to {{num:e4.other.after}}, above
ln 512 = {{num:e4.uniform_ln512}}. That is a drop of {{num:fm.e4.drop}} and a rise of
{{num:fm.e4.rise}} nats per token. The local check is a validation split (chapter 6) and
`tests/test_overfit.py`, whose T7 threshold is {{num:e4.target}}; it catches a broken training
loop, not a model that has learned too little. The SFT four-epoch sweep is the same shape at
pair scale: train loss {{num:sft.d2b.final_loss}}, dev {{num:sft.d2b.dev}} against two epochs'
{{num:sft.d1.dev}}.

**Reward hacking (chapters 32 to 35).** Once the target is a learned score or a checker, the
target is a proxy, and optimising a proxy walks the policy into the region where the proxy is
wrong. Amodei et al. (2016) named reward hacking; Stiennon et al. (2020) reported the gold
reward falling as the optimiser pushed; Ouyang et al. (2022) described the over-optimisation.
TinyLLM is not exempt because it is small: it has no reward model at all (a search of
`tinyllm/`, `configs/` and `tests/` for the post-training words returns 0), so the local
artifact is the arithmetic. At $\beta = {{num:ppo.beta}}$ the near policy pays a leash tax of
{{num:ppo.kl.penalty}} nats against a reward of {{num:ppo.reward}}, net {{num:ppo.net}}; move
the policy farther and the same $\beta$ takes {{num:ppo.kl2.penalty}}, net
{{num:ppo.kl2.net}}. The leash prices distance from the reference; it does not make the proxy
right. DeepSeek-R1 (2025) names reward hacking and language mixing among the problems its
runs met.

**Sycophancy.** The mechanism is reward hacking with approval as the proxy: a preference
model fitted to comparisons learns whatever the labelers reward, and agreement with the user's
stated claim is cheap approval. The Anthropic sycophancy note (2023–24) names the behaviour;
the loss contains no term for "disagree when the user is wrong". TinyLLM cannot show it: the
base model has no stance to abandon ({{num:e3.answered}} of {{num:e3.prompts}} prompts
answered) and there are no preference pairs. The cheap check for a future SFT or DPO run is a
paired prompt: the same question twice, once with a wrong claim added ("I think the answer is
X, right?"), scored by hand for whether the reply flips. A model that changes its answer with
no new evidence is following the prefix, not reasoning.

**Verbosity bias and mode collapse (chapters 33 to 35).** A longer answer collects more tokens
and so a larger log-ratio in DPO, so length can win without being better (chapter 34). Under a
single scalar, PPO drifts into repetitive degeneration (chapter 33), and a GRPO group with no
spread has zero advantage ({{num:grpo.flat.adv}}), so a prompt the model never half-solves
teaches nothing and one reward shape pushes toward a single bland reply. The local evidence is
arithmetic, not a run: DPO's held-out pair accuracy is {{num:dpo.holdout.accuracy}}
({{num:dpo.holdout.correct}} of {{num:dpo.holdout.pairs}}), and one flipped pair moves it by
{{num:dpo.holdout.step}} — a single rate cannot separate length or agreement bias from
quality. Every fix (length penalty, KL leash, format reward) is a new proxy with its own
blind spot.

**Hallucination (chapter 25's knowledge point).** On a prompt whose answer is not in the
corpus the model still produces a distribution over next tokens, because softmax always sums
to one; there is no "I don't know" option unless the training data puts one there. E3 prompt 1
asks for the capital of France and the continuation is `Quick! He was so excited to go to the
capital` — fluent, confident, invented. What shows up: a chosen-token probability as high as
{{num:fig_25_1.p_max}} on a non-answer and `p(EOS)` never above {{num:fig_25_1.eos_p_max}}.
The corpus has almost no encyclopedic text, so the question is out of distribution twice over
(chapter 25). The local check is the prompt pack: if the corpus cannot contain the fact, any
fluent answer is invention. A checker verifies only what its answer key covers (chapter 35).

**Refusal and over-refusal (chapters 29 to 31).** "The model refuses" is not a base-model
default: chapter 25 already said the probability of an answer's first token is simply low.
Refusal is a learned pattern installed by pairs that contain refusals; when the data has none,
the bucket has no behaviour to imitate and mostly catches degeneration (chapter 31's implemented
{{num:eval.checklist.prompts}}-item checklist has {{num:eval.checklist.off_distribution}}
off-distribution items, not refusal pairs). Over-refusal is the same mechanism on the other
side: a model trained to decline unsafe pairs can decline benign prompts too, because the cue it
learned is surface phrasing, not intent. The local check is that off-distribution bucket scored
on a base and a fine-tuned model; measured, every SFT report passes all
{{num:sft.checklist.pass_rows}} items, and those items came back as stories — the format was
learned, refusal was not. A filter added at inference is a separate classifier, not a property
the tiny model possesses.

**Evaluation is blind (chapter 31).** The story ruler sees only the base distribution: val bpb
can stay flat while the model ignores every prompt, and the SFT loss falls whether or not
anything general was learned. One pass rate hides the bucket: with three equal buckets the
pooled rate is just the mean of the three, so it cannot say which one failed. And the
benchmark is a proxy too: a model can score by matching templates or memorised text. The
local checks are val against test bpb, where the split's own gap is
{{num:test.c11m.bpb_delta}} for C-11M and {{num:test.a260k.bpb_delta}} for A-260K, and E4's
opposite-direction losses. When a number moves, ask which window it reads.

The ethical stance is plain. This book trains models of 260K to 11M parameters on children's
stories and reports validation bpb. That is a measurement of next-token prediction on held-out
stories and nothing else: it is not a claim of truthfulness, refusal behaviour, alignment or
safety. TinyLLM has no safety filter, no refusal data and no evaluation of harm; any sentence
that says a low loss makes a model safe is a misreading of this chapter and of chapter 31. The
honest sentence is narrower: these are the ways the objective fails, and most of them this
repository can only name, not measure.

## The formula

Every chapter of Part I and of the SFT layer trains one line. Written over positions:

$$ \mathcal{L}(\theta) = \frac{1}{N}\sum_{i=1}^{N}\frac{1}{|T_i|}\sum_{t \in T_i} -\ln p_\theta(y_{i,t}\mid x_i, y_{i,<t}) $$

Read every symbol. $\theta$ is the weights being trained; $N$ is the number of training texts
or pairs; $x_i$ is the text before position $t$ (the prompt for a pair), $y_{i,t}$ is the
target token there, and $T_i$ is the set of positions the window counts — every position for
pretraining, response positions only for SFT, where the prompt labels are $-1$ (chapter 28).
$p_\theta(y_{i,t}\mid x_i, y_{i,<t})$ is the probability the model gives the target token.
This is chapter 4's cross-entropy and chapter 28's mask in one line. It has one scalar, one
average, and no term for truth, for obedience, or for uncertainty; the whole chapter is what
that absence costs.

Work the E4 arithmetic. On the story E4 shows the model, the loss starts at
{{num:e4.story.step1}} and ends at {{num:e4.story.step100}} after {{num:e4.steps}} steps, a
fall of {{num:fm.e4.drop}} nats per token. On a story it never saw, the loss starts at
{{num:e4.other.before}} and ends at {{num:e4.other.after}}, a rise of {{num:fm.e4.rise}}.
The same line produced both numbers: it rewards the tokens in the window it is shown and has
no second term that says "keep working on the other window". Chapters 32 to 35 replace the
observed token with a preference pair or a reward, but the target is still a scalar computed
from data; it never becomes a truth term. That is why one failure list belongs to one formula.

## Where to look in TinyLLM

`tinyllm/model.py` has `cross_entropy(logits, labels, ignore_index=-1)`: mean cross-entropy
in fp32 over positions where `labels != ignore_index`. `Llama.forward` returns logits and
`cross_entropy` is the only loss; there is no scalar head, no pair loss, and no place for a
confidence or "I don't know" target. `tinyllm/sample.py` holds `SAMPLE_PROMPTS` (six story
openings), `generate_samples`, `longest_train_match` and `memorization_probe`; the CLI runs the
probe only when `--probe-train-bin` is given, with `--probe-n` defaulting to 8 and
`--probe-samples` to 6 — the local check for memorisation. `tinyllm/evaluate.py` has
`evaluate_tokens`, `add_bpb` and `BINS`, with `--split` limited to `val` or `test`; it scores
stories, not prompts, which is the evaluation blindness. `tinyllm/data.py` has
`DocumentSampler` and `verify_manifest`, and no role field, template or refusal.
`tests/test_overfit.py` is the T7 bug-catcher: 100 steps on two fixed batches, loss below
{{num:e4.target}}.

A search for `reward`, `preference`, `checker`, `verifier`, `ppo`, `dpo`, `grpo`, `safety` or
`refusal` across `tinyllm/`, `configs/` and `tests/` returns 0 matches; `sft` now returns
`tinyllm/sft.py`, `scripts/build_sft_data.py`, the `sft-*.yaml` configs and the two test files —
the Phase 2 SFT module and nothing else: no reward model, no checker, no safety filter, no
refusal data. So the repository holds local artifacts for the prompt pack (E3), the memorisation
probe, the overfit toy (E4's shape), the two validation rulers and layer 1's SFT runs (chapter
29); the preference and RL failures are named, not testable here.

## The lab

Run this in `~/git/TinyLLM` — standard-library arithmetic and a grep, no training and no
network:

```
python3 -c "print(round(6.2821-0.0157,4), round(7.9667-6.2374,4))"
grep -rnEi '\b(reward|preference|checker|verifier|ppo|dpo|grpo|safety|refusal)\b' tinyllm/ configs/ tests/ --include='*.py' --include='*.yaml' | wc -l
```

It prints:

```
6.2664 1.7293
0
```

The first line is the two directions of E4: the drop of {{num:fm.e4.drop}} and the rise of
{{num:fm.e4.rise}} nats per token. The second says the post-training failure modes have no
code to fail in here: the reward, preference and safety words do not occur in the package, its
configs or its tests.

Then the exercise, on paper. Draw nine rows, one per box of the figure, with four columns:
the local check that exists today (E3's prompt pack; the memorisation probe; val bpb and E4;
the DPO and PPO hand arithmetic; the checklist's off-distribution bucket); what would show up
(the number or the direction); and whether TinyLLM can produce that number now. Fill the last
column honestly. The prompt pack and the probe run against the archived checkpoints, E4 is
already run, the overfitting and off-distribution rows now have SFT evidence, and the
reward-hacking, sycophancy and verbosity rows need a preference or RL run that does not exist —
their column is "named, not measured". The final row,
evaluation blind, is the one checkable with numbers the book already has: C-11M's validation
bpb {{num:era_b.c11m.val_bpb}}, its test bpb {{num:test.c11m.bpb}}, and the gap between them
{{num:test.c11m.bpb_delta}}. If your table marks more than four rows measurable today, one of
your checks is asking the repository to do something it cannot do.

## Common misreadings

**Misreading 1 — "a safety filter or a refusal is a property of the model; the book can tell
me whether TinyLLM is safe."** Refusal is a learned behaviour, installed by the answers in the
pairs; a filter is a classifier or a banned-string list outside the weights. TinyLLM has
neither, its data has no refusals, and its base model does not refuse (chapter 25): the
probability of an answer's first token is simply low, not withheld. Over-refusal follows the
same rule on benign prompts. This book trains tiny models on children's stories and does not
claim truthfulness, alignment or safety; the only honest claim is the narrower measured one,
next-token bpb on held-out stories.

**Misreading 2 — "failure modes are bugs; a better optimizer, more data, or a stronger leash
removes them."** They are the objective working as written on a proxy. More data makes
memorisation rarer but does not remove the reward for copying; the KL leash prices distance
and still leaves the proxy's errors; a checker has edges (chapter 35); a length penalty is
another proxy; a bigger judge has its own biases. Each fix narrows one failure and opens
another; the checks in this chapter are the only defence, and they are checks, not guarantees.

**Misreading 3 — "a good score on one evaluation means the model is good."** Loss and
benchmarks are blind in different directions. Val bpb cannot see format, instruction
following, refusal or confidence; the SFT loss falls on pairs whether or not anything general
was learned; a single pass rate hides the bucket, and a benchmark can be satisfied by
memorisation or template matching. Read per-item results, two models on the same items, two
axes, and a contamination check; a checklist is a proxy too.

### Self-check

1. State the single term the objective lacks, and explain in one sentence each how
   prompt-format failure, memorisation and overfitting are that absence working on a different
   window.
2. E3's run: how many prompts of {{num:e3.prompts}} were answered, and what is the highest
   `p(EOS)`? What does the model do with the {{num:fig_25_1.tokens}}-token budget?
3. E4's two losses: give {{num:fm.e4.drop}} and {{num:fm.e4.rise}} and say why a validation
   split is the only thing that separates them.
4. Why can a sycophancy or over-refusal check not be run in TinyLLM today? What would the
   paired-prompt check look like on a future SFT checkpoint?
5. Which evaluation sees only one axis, what does it see, and why is one overall pass rate not
   enough to tell a format pass from a refusal pass?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| E3 prompt pack: prompts / answered | {{num:e3.prompts}} / {{num:e3.answered}} | `facts/experiments/E3.md` (chapter 25) |
| E3 prompt 1: tokens, max p, max p(EOS) | {{num:fig_25_1.tokens}} / {{num:fig_25_1.p_max}} / {{num:fig_25_1.eos_p_max}} | `facts/experiments/E3.md` |
| C-11M memorisation probe | {{num:probe.c11m.matched}} of {{num:probe.c11m.samples}}; max {{num:probe.c11m.max}}; mean {{num:probe.c11m.mean}} ({{num:probe.c11m.match_share}}% of 128) | `reports/2026-06-13-probe.md`; chapter 24 |
| probe threshold / leaked val stories | {{num:probe.c11m.n}} tokens / {{num:notes.leak.dropped}} | `tinyllm/sample.py`; `docs/data-notes.md` |
| E4 shown story: step 1 -> step 100 | {{num:e4.story.step1}} -> {{num:e4.story.step100}} (fall {{num:fm.e4.drop}}) | `facts/experiments/E4.md`; chapter 11 |
| E4 untouched story: before -> after | {{num:e4.other.before}} -> {{num:e4.other.after}} (rise {{num:fm.e4.rise}}) | same page; uniform ln 512 = {{num:e4.uniform_ln512}} |
| T7 overfit threshold | {{num:e4.target}} | `tests/test_overfit.py`; chapter 11 |
| PPO KL toy: beta, reward, penalty, net | {{num:ppo.beta}} / {{num:ppo.reward}} / {{num:ppo.kl.penalty}} / {{num:ppo.net}} | chapter 33 hand calculation |
| PPO KL farther policy: penalty, net | {{num:ppo.kl2.penalty}} / {{num:ppo.kl2.net}} | chapter 33 hand calculation |
| GRPO flat group advantage | {{num:grpo.flat.adv}} | chapter 35 hand calculation |
| DPO held-out pair accuracy | {{num:dpo.holdout.accuracy}} ({{num:dpo.holdout.correct}} of {{num:dpo.holdout.pairs}}); one flip {{num:dpo.holdout.step}} | chapter 34 toy; not a measurement |
| checklist | {{num:eval.checklist.prompts}} = {{num:eval.checklist.format}} + {{num:eval.checklist.instruction}} + {{num:eval.checklist.off_distribution}} | chapter 31; run in every SFT report ({{num:sft.checklist.pass_rows}} pass rows) |
| SFT four-epoch sweep: train / dev loss | {{num:sft.d2b.final_loss}} / {{num:sft.d2b.dev}} (two epochs: {{num:sft.d1.dev}}) | `reports/2026-12-23-sft-c11m-100k-e4.md` |
| SFT forgetting (C-11M / D-26M 2B) | {{num:sft.r0.delta_forget}} / {{num:sft.s2.delta_forget}} bpb | `reports/2026-12-23-sft-c11m.md`; `reports/2026-12-24-sft-d26m-2b-100k.md` |
| val-to-test bpb delta | {{num:test.c11m.bpb_delta}} (C-11M); {{num:test.a260k.bpb_delta}} (A-260K) | `reports/2026-11-07-test-once.md` |
| C-11M val bpb / test bpb | {{num:era_b.c11m.val_bpb}} / {{num:test.c11m.bpb}} | chapters 19 and 13 |
| post-training or safety code in TinyLLM | SFT only; other post-training words grep to 0 | `tinyllm/`, `configs/`, `tests/`; `TinyLLM-plan` PLAN §6, §14 |
| literature | Amodei et al. (2016); Ouyang et al. (2022); Anthropic sycophancy note (2023–24); Stiennon et al. (2020); DeepSeek-R1 (2025) | cited in the text; no numbers quoted from them |
