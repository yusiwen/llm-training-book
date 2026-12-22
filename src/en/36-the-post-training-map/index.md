<!--
status: draft
kind: demo
evidence: — (literature)
-->

# 36 · The post-training map

## The question

Chapters 5 and 25 said that a base model cannot chat because its loss has no term for obeying.
Chapters 26 to 35 then added one tool at a time: a chat template, a label mask, instruction
pairs, preference pairs, a reward model, PPO, DPO, GRPO. What is the one map that puts those
tools in order — what does each layer need, what does its objective add, what can it fix, what
can it never fix, and what does it cost?

This is the synthesis chapter of Part VII — **not run here**. TinyLLM has no post-training code:
its Phase 1 → Phase 2 contract adds only an SFT module. Every number below is one earlier
chapters already earned: experiment E6's masked-loss toy (chapter 28) and the hand calculations
of chapters 32 to 35, quoted again so the map carries a price tag. Nothing in this chapter is a
new measurement. The sources for the three layers are Ouyang et al. (2022) for the SFT → reward
model → PPO pipeline, Zhou et al. (2023) for supervised fine-tuning with a small curated set,
Christiano et al. (2017) and Stiennon et al. (2020) for preference optimisation, Rafailov et al.
(2023) for DPO, and Shao et al. (2024) with DeepSeek-R1 (2025) for GRPO and verifiable rewards;
they are cited by author and year and no number is attributed to them.

## Intuition first

Think of a print shop. The apprentice (SFT) copies finished letters: same words, same layout,
same sign-off. What the apprentice learns is the shape of a letter — where the heading goes, how
a paragraph ends, when to stop writing. The apprentice cannot supply a fact that was never in
the letters it copied. Then an editor (preference) is handed two drafts of the same letter and
says which one reads better; the editor has no fact-check either, only a comparison. Finally a
proofreader (verifiable rewards) has an answer key and a test: for a sum, the number; for a
program, its test suite. The proofreader is a program, not a person, and is only right about the
kinds of question its key covers.

Three things follow from that picture, and they are the map. First, the layers are taken in
order because each makes the next possible: the template and mask of chapters 26 and 28 give the
model a shape to answer in, which is what lets a preference pair even exist, and SFT gives a
model enough right answers that a group of samples contains both passes and failures. Second,
only the preference and RL layers add a term to the loss; SFT and distillation change the data
and the window, not the formula. Third, each layer fixes one kind of gap and is blind to the
next: format belongs to SFT, taste to preference, checker-verifiable truth to RLVR, and none of
the three can invent knowledge the base model never read.

Figure 36-1 draws the map as three stacked cards, one per layer, each carrying its needs, its
goal, its limit and its cost, with distillation plugged into the top layer. The figure is a
schematic, not a measurement.

<figure>
{{#include ../../../figures/36-1-the-post-training-map.en.svg}}
</figure>

Figure 36-1 · The post-training map — three layers stacked on one base model: SFT imitates,
preference scores, RLVR verifies; each card lists needs, what it can fix, what it cannot fix and
its cost, and distillation feeds a stronger teacher's outputs back into the SFT layer;
**schematic — not measured**

**Layer 1, SFT (imitate).** The input is instruction-response pairs rendered through the chat
template of chapter 26, with the prompt positions masked out as in chapter 28. The objective adds
nothing: the same cross-entropy of chapter 4, the same network, a different window. What it can
fix is everything about form — role boundaries, the end-of-turn token that lets the model stop,
and the style of an answer instead of the style of a story. What it cannot fix is knowledge it
never saw and truth: the loss rewards the token that follows in the pair, so a fluent wrong
answer is learned as faithfully as a right one. The cost is text pairs and one model.

**Layer 2, preference (score).** The input is preference pairs — a prompt with a chosen and a
rejected answer — plus the same template and a frozen copy of the SFT model as the reference.
Here a term is added: chapter 32's pairwise loss trains a reward model, chapter 33's PPO lets the
policy climb that score under a KL leash, and chapter 34's DPO shows the reward and the distance
from the reference are two views of one thing, so the pairs can be fitted directly. What it can
fix is the choice between two answers: tone, helpfulness, which reply a reader would prefer.
What it cannot fix is truth — a judge is another guess, and the policy will find its edges
(reward hacking); nor can it work without pairs someone had to write or judge. The cost is
comparison pairs and a second model or more.

**Layer 3, RLVR (verify).** The input is a checker for the task and, per prompt, a group of
sampled answers rather than a single target. A term is added, but its reward comes from a
program: arithmetic's final answer, code that passes its tests, a required format. GRPO reads
the reward from that program and normalises it against the group, so the learned reward model
and the critic both disappear (chapter 35). What it can fix is truth wherever a program can
check it, and only there. What it cannot fix is open-ended text with no key, a checker's own
blind spots, and prompts the model never half-solves: a flat group teaches nothing. The cost is
a checker per task — a program, not a model — plus many more samples per prompt.

**Where distillation plugs in.** A stronger teacher's outputs, formatted as prompt-response
pairs, are simply SFT data: that is the synthetic source of chapter 27, and it is how knowledge
a small student never read can arrive, to the extent the teacher's outputs carry it. A second
version closes the loop: a run's own answers that pass the checker are filtered, become pairs,
and train layer 1 again. Distillation is not a fourth layer; it is a way to fill layer 1's input
with data a better model — or a verified round — produced.

## The formula

Every objective in Part VII is one line with one switch. The first term is the cross-entropy of
chapter 4 with chapter 28's mask; the second term is what only the upper layers add.

$$ L_{\text{post}}(\theta) = \underset{\text{chapters 4 and 28: one loss; the mask decides } T_i}{-\frac{1}{N}\sum_{i=1}^{N}\frac{1}{|T_i|}\sum_{t \in T_i} \log \pi_\theta\big(y_{i,t} \mid x_i, y_{i,<t}\big)} \quad + \quad \underset{\text{zero for SFT and distillation}}{\mathbf{1}[\text{layer} \ge \text{preference}] \cdot \mathcal{R}(\theta)} $$

Read every symbol. $\theta$ is the weights being trained; $N$ is the number of training pairs;
$x_i$ is a prompt, $y_i$ its target answer, and $T_i$ the set of positions the mask keeps — every
position for pretraining, response positions only for SFT, where the prompt labels are $-1$;
$\pi_\theta(y_{i,t} \mid x_i, y_{i,<t})$ is the probability the model gives the target token at
position $t$. The second term $\mathcal{R}(\theta)$ is the layer's addition: chapter 32's pair
loss on a reward model, chapter 33's clipped surrogate with a KL leash, chapter 34's DPO loss on
two log-ratios, or chapter 35's group-normalised surrogate against a checker. The indicator
$\mathbf{1}[\text{layer} \ge \text{preference}]$ is the point of the map: for pretraining, SFT and
distillation it is zero, and nothing is added.

Work the mask on E6's five-target toy. There are {{num:e6.targets.all}} targets;
{{num:e6.targets.prompt}} sit in the prompt and are labelled $-1$; {{num:e6.targets.resp}} are
scored. The mean over all targets is {{num:e6.all.nats}} nats (ppl {{num:e6.all.ppl}}); over the
response only it is {{num:e6.resp.nats}} nats (ppl {{num:e6.resp.ppl}}); the ratio is
{{num:e6.ratio}}. No term appeared — only the denominator changed — and that is why an SFT loss
is not comparable with the pretraining loss of chapter 6.

The cost side is the same kind of arithmetic on copies of C-11M in fp32. One copy is
{{num:ppo.copy.bytes}} bytes, or {{num:ppo.copy.mib}} MiB (chapter 33). SFT keeps one. PPO keeps
four — policy, frozen reference, reward model, critic — at {{num:ppo.four.mib}} MiB; its clip
range is $\varepsilon = {{num:ppo.eps}}$ and its leash $\beta = {{num:ppo.beta}}$. DPO keeps two,
policy and frozen reference, at {{num:dpo.two.mib}} MiB, and at initialisation its pair loss is
$\ln 2 = {{num:dpo.init.loss}}$, the tie value chapter 32 also computed
({{num:rm.tie.loss}}). GRPO with a learned reward model keeps three at {{num:grpo.three.mib}}
MiB; with a checker the reward model goes and two remain. The reward model's head is cheap in
parameters — {{num:rm.head.params}} parameters, {{num:rm.head.share}}% of C-11M — so what layer 2
really costs is the pairs and the judge's mistakes, not the head. Figure 36-2 lines the counts up.

<figure>
{{#include ../../../figures/36-2-one-two-three-four-copies.en.svg}}
</figure>

Figure 36-2 · every layer is another copy of C-11M in memory — one fp32 copy is
{{num:ppo.copy.mib}} MiB: SFT one, DPO two at {{num:dpo.two.mib}}, GRPO three at
{{num:grpo.three.mib}}, PPO four at {{num:ppo.four.mib}}

## Where to look in TinyLLM

Read the map against the repository. `tinyllm/` holds eight modules plus `__init__.py`: `config`,
`data`, `evaluate`, `lr`, `model`, `sample`, `tokenizer`, `train`. `cross_entropy` in
`tinyllm/model.py` is the only loss, and it compares vocabulary logits with token labels; there is
no place in it for a scalar score or a ratio to an old policy. A search across `tinyllm/`,
`configs/` and `tests/` for `reward`, `preference`, `checker`, `verifier`, `sft`, `ppo`, `dpo` or
`grpo` returns nothing. Two pieces of a later layer exist as neighbours, not as post-training:
`Llama.generate` in `tinyllm/model.py` can sample a continuation, so a group sampler could call
it several times with different seeds, and `verify_manifest` in `tinyllm/data.py` checks sha256
digests of data files — not answers. Chapter 26's template experiment E5 and chapter 28's mask
arithmetic E6 are the only two blocks of the map with a local artifact, and both are data-side.

The contract agrees about the order. `TinyLLM-plan` PLAN §6, the Phase 1 → Phase 2 contract,
adds `tinyllm/sft.py`, `scripts/build_sft_data.py`, `configs/sft-c11m.yaml`, tests and reports,
needs zero edits to Phase 1 code, and reserves the last {{num:splits.reserved.stories}} stories
of the test split for Phase 2 evaluation. No line names a preference pair, a reward model, a
checker or a rollout. That is the map in one sentence: only layer 1 has a row. Its data source is
already chosen in chapter 27 — {{num:lit.lima.examples}} human-curated pairs from LIMA (Zhou et
al., 2023) as the "how little is enough" anchor, and {{num:lit.smoltalk.rows}} synthetic rows of
HuggingFaceTB/smoltalk as the teacher-generated option. The second is distillation in its plainest
form: outputs of a stronger model written out as SFT pairs.

## The lab

The arithmetic below is standard-library Python and imports nothing from TinyLLM. It recomputes
the masked toy from $\ln 2$ and the memory of one, two and four fp32 copies of C-11M:

```
python3 -c "import math; L=math.log(2); t=[L,L,2*L,3*L,4*L]; a=sum(t)/5; r=sum(t[2:])/3; print(round(L,6),round(a,6),round(r,6),round(r/a,6)); f=45633024; print(f'{f:,}',round(f/1048576,3),f'{2*f:,}',round(2*f/1048576,3),f'{4*f:,}',round(4*f/1048576,3))"
```

It prints:

```
0.693147 1.524924 2.079442 1.363636
45,633,024 43.519 91,266,048 87.038 182,532,096 174.076
```

The first line is the two log-probabilities of the prompt targets, the all-target mean, the
response-only mean and their ratio — the mask in four numbers. The second is one, two and four
copies of C-11M in bytes and MiB: the price of layer 1, of DPO (or GRPO with a checker), and of
PPO. Now check the repository:

```
ls tinyllm/*.py
grep -rnEi '\b(reward|preference|checker|verifier|sft|ppo|dpo|grpo)\b' tinyllm/ configs/ tests/ --include='*.py' --include='*.yaml' | wc -l
```

It prints nine file names and then `0`. There is no `sft.py`, no `reward.py`, no `checker.py`.
The exercise is to draw the map from memory on one page: three rows, four columns — needs, goal,
limit, cost — and then check every cell against the chapters. Ask which layer adds a term to
$\mathcal{L}_{\text{post}}$ and which only moves $x, y$ and the mask; ask where distillation
enters (layer 1, never as a new layer); ask which layer a checker belongs to and why the
"program, not a model" clause is the whole difference between chapters 33 and 35. If you can
explain why each layer is a prerequisite for the next, you have Part VII on one page.

## Three common misreadings

**Misreading 1 — "post-training teaches the model new facts."** It does not, except by imitation:
layer 1 only copies the answers in its pairs, layer 2 only ranks two answers, layer 3 only checks
what a program can check. Knowledge that was never in the pretraining corpus arrives, if at all,
through distillation — a stronger teacher's outputs written as SFT pairs — and then only as much
as the teacher put in them. The map's first limit is the base model: its loss still has no term
for obedience, and no layer adds facts to the vocabulary of what it saw.

**Misreading 2 — "SFT is just a warm-up; go straight to the layer that adds a term."** The term
needs layer 1's output to bite on. A base model answers almost nothing in the right format, so a
group of samples would be all failures: the mean and spread are zero and every advantage is
{{num:grpo.flat.adv}} (chapter 35). DPO and PPO both need a frozen reference copy of the SFT
model, and the pairs of layer 2 are written in the template layer 1 installed. If the task is
format, the added term buys only risk: SFT has the shape of the fix for free.

**Misreading 3 — "a verifiable reward is free and cannot be hacked; the reward model is what
costs."** A checker is a program someone must write per task, and its tests have edges: an
answer-only match accepts a right number reached through nonsense, a format reward is collected
while the answer is wrong, a test suite misses the case it did not include. DeepSeek-R1 (2025)
names reward hacking and language mixing among the problems its runs met. What a checker saves is
a learned judge; what it costs is the checker plus $G$ samples per prompt, against a single
completion for PPO. And when no program can check the answer, layer 3 is simply unavailable —
open-ended text falls back to layer 2's judge, with its leash.

### Self-check

1. Name the three layers, the input each needs and what each adds to $\mathcal{L}_{\text{post}}$.
   Which layer adds no term, and what does it change instead?
2. On E6's toy, give the two means and their ratio: {{num:e6.all.nats}}, {{num:e6.resp.nats}},
   {{num:e6.ratio}}. Why is an SFT loss not comparable with the pretraining loss of chapter 6?
3. Which layer can fix format, which taste, which truth? What can no layer fix on its own, and
   where does distillation plug into the map?
4. How many fp32 copies of C-11M do PPO, DPO and GRPO-with-a-checker keep
   ({{num:ppo.four.mib}} MiB and {{num:dpo.two.mib}} MiB for the last two)? What else does a
   checker cost, and why is it "a program, not a model"?
5. What does the search of `tinyllm/`, `configs/` and `tests/` return, and what does the
   Phase 1 → Phase 2 contract add? Which layer of the map has a row today?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| mask toy targets (all / prompt / response) | {{num:e6.targets.all}} / {{num:e6.targets.prompt}} / {{num:e6.targets.resp}} | E6, chapter 28 |
| all-target mean / response-only mean | {{num:e6.all.nats}} / {{num:e6.resp.nats}} nats | E6; ratio {{num:e6.ratio}} |
| all-target ppl / response-only ppl | {{num:e6.all.ppl}} / {{num:e6.resp.ppl}} | E6 |
| one fp32 copy of C-11M | {{num:ppo.copy.bytes}} bytes ({{num:ppo.copy.mib}} MiB) | chapter 33 hand calculation |
| four copies (PPO) | {{num:ppo.four.mib}} MiB | policy, reference, reward model, critic |
| two copies (DPO) | {{num:dpo.two.mib}} MiB | policy and frozen reference |
| three copies (GRPO, learned reward) | {{num:grpo.three.mib}} MiB | chapter 35 hand calculation |
| DPO loss at initialisation / tie | {{num:dpo.init.loss}} / {{num:rm.tie.loss}} | chapters 34 and 32 |
| reward-model head | {{num:rm.head.params}} parameters = {{num:rm.head.share}}% of C-11M | chapter 32 |
| SFT data anchors | {{num:lit.lima.examples}} curated (LIMA); {{num:lit.smoltalk.rows}} synthetic rows | Zhou et al. (2023); HuggingFaceTB/smol-smoltalk card |
| reserved Phase 2 stories | {{num:splits.reserved.stories}} | `reports/2026-03-21-splits.md` |
| post-training code in TinyLLM | none — contract adds only SFT | `tinyllm/`, `configs/`, `tests/`; `TinyLLM-plan` PLAN §6 |
| literature | Ouyang et al. (2022); Zhou et al. (2023); Christiano et al. (2017); Stiennon et al. (2020); Rafailov et al. (2023); Shao et al. (2024); DeepSeek-R1 (2025) | cited in the text; no numbers quoted from them |
