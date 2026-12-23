<!--
status: draft
kind: demo
evidence: — (literature)
-->

# 35 · GRPO and verifiable rewards

## The question

Chapter 33's PPO kept four models in memory — policy, frozen reference, reward model and critic —
and chapter 34 dropped the reward model but still needed a written set of preference pairs. If the
task has an answer a computer can check — the number at the end of a sum, a program that passes its
tests — can the group of answers to one prompt be its own baseline, and can the checker itself be
the reward?

This is a literature chapter — **not run here**. TinyLLM has no reinforcement-learning code: no
rollouts, no critic, no reward model, no answer checker, no preference pairs. The Phase 1 → Phase 2
contract adds only an SFT module; an RL loop is a later idea. Every number below is a toy computed
by hand and re-checked with `python3`, and the figure is a schematic, not a measurement. The
sources are Shao et al. (2024), DeepSeekMath, which introduces GRPO; DeepSeek-R1 (2025), which
reports training with rule-based rewards on reasoning tasks; Schulman et al. (2017) for the clipped
surrogate that GRPO keeps; and Rafailov et al. (2023), whose identity — reward and distance from the
reference are two views of one thing — is the same reading of the KL term used in chapter 34.

## Intuition first

Chapter 33 asked a learned critic, "was this answer better than expected for this prompt?" GRPO
does not train a second network to answer that. It answers with the prompt's own answers: send the
same prompt to the model several times, have a checker score each completion, and compare each
score with the group's own average. Think of four pupils sitting one exam. A teacher who has not
seen the exam paper can still say whether pupil three did better than the class — the class mean is
the baseline, and the class spread tells you how large a gap is. No model of "what a typical answer
scores" has to be learned; a handful of answers to this prompt already is one.

That picture removes the critic and, when the task has a checker, the reward model too. It keeps the
reference model: the KL term of chapter 33 still pulls the policy toward the frozen SFT copy, and
the clipped ratio still caps one step. Three things are new. The completions come in a group, not
one at a time. The advantage of an answer is measured against its siblings, not against a value
head's prediction. And the reward is not a learned judge but a program.

What a checker looks like: for arithmetic, take the final answer, normalise it — the paper asks for
it in a fixed format, for instance inside a box — and compare it as a string with the reference
answer; for code, run the response through a compiler and a suite of predefined tests; for a
required format, match a pattern. DeepSeek-R1 (2025) describes exactly this set: an accuracy reward
on the final answer, for code a compiler with test cases, and a format reward on the structure of
the response. The paper motivates rule-based rewards by the reward-hacking exposure of neural
reward models, the failure chapter 33 built the leash against.

This is also where long chains of thought enter the story. DeepSeek-R1 (2025) reports that under
these rewards the answers grew longer: the model began writing more tokens before committing to an
answer. Nothing in the reward asks for length — it asks only that the final answer check out. Long
working that passes more checks survives; short attempts that fail are pushed down. Length is a
by-product of which answers pass, and a side effect worth watching, not a term in the objective.
The same paper names problems it met along the way, including language mixing and reward hacking.

Figure 35-1 draws the loop: one prompt becomes a group of answers, one checker scores each, the
group's mean and spread turn the scores into advantages, and those advantages enter the same
clipped surrogate chapter 33 used. The critic and the learned reward model are shown as boxes that
are gone.

<figure>
{{#include ../../../figures/35-1-grpo-the-group-is-the-baseline.en.svg}}
</figure>

Figure 35-1 · GRPO: the group is the baseline — one prompt, a group of sampled answers, a checker on
each, group mean and spread subtracted to give each answer its advantage; no value model and no
learned reward model; **schematic — not measured**

## The formula

Chapter 33 wrote the advantage as a critic's prediction subtracted from a return,
$A_t = Q(s_t, y_t) - V_\psi(s_t)$. GRPO replaces $V_\psi$ with a number computed from samples. For a
prompt $q$, draw $G$ answers $o_1, \dots, o_G$ from $\pi_{\text{old}}$ — the policy as it stood when
the batch was generated — score each with the checker, and let $r_1,\dots,r_G$ be those scores. The
advantage of answer $i$ is

$$ A_i = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G)} $$

and the objective is the clipped surrogate with a KL leash, averaged over the group:

$$ J_{\text{GRPO}}(\theta) = \mathbb{E}\Bigg[\frac{1}{G}\sum_{i=1}^{G}\Big(\min\big(\rho_i A_i,\ \operatorname{clip}(\rho_i, 1-\varepsilon, 1+\varepsilon)\\, A_i\big) - \beta\\,\mathrm{KL}\big(\pi_\theta \Vert \pi_{\text{ref}}\big)\Big)\Bigg], \quad \rho_i = \frac{\pi_\theta(o_i \mid q)}{\pi_{\text{old}}(o_i \mid q)} $$

Read every symbol. $q$ is a prompt; $G$ is the group size, a design constant — four in the toy
below; $o_i$ is the $i$-th complete answer and $r_i$ its reward from the checker; mean and std are
taken over the group's $G$ rewards only; $A_i$ is the group-normalised advantage; $\rho_i$ is the
new policy's probability of that whole answer divided by the old policy's; $\varepsilon$ is chapter
33's clip range; $\beta$ is chapter 33's leash strength; $\pi_{\text{ref}}$ is the frozen SFT copy.
In real implementations the KL term is summed over tokens and the old policy's log-probabilities are
stored with the batch rather than kept as a fifth model; the toy below never computes KL and reuses
chapter 33's numbers for it. What GRPO changes is one line of PPO — where the advantage comes from.
The clip, the leash, the reference and the on-policy batch all stay.

Work the normalisation on a group of four. Take rewards $({{num:grpo.r1}}, {{num:grpo.r2}},
{{num:grpo.r3}}, {{num:grpo.r4}})$. The mean is {{num:grpo.mean}}; the four deviations are
{{num:grpo.dev1}}, {{num:grpo.dev2}}, {{num:grpo.dev2}} and {{num:grpo.dev2}}. Before any
normalisation those deviations are the advantages a mean-only baseline would give: an answer that
passed is worth {{num:grpo.dev1}}, each failure is
worth {{num:grpo.dev2}}. Their sample standard deviation, the $n-1$ convention, is
{{num:grpo.std.sample}}; dividing gives advantages $({{num:grpo.adv1}}, {{num:grpo.adv2}},
{{num:grpo.adv2}}, {{num:grpo.adv2}})$, which sum to {{num:grpo.adv.sum}}. Divide instead by the
population standard deviation {{num:grpo.std.pop}} and the same answer gets
${{num:grpo.adv.pop1}}$ and each failure ${{num:grpo.adv.pop2}}$ — a step
{{num:grpo.adv.ratio}} times larger for the same group. The convention is a choice, it is not
cosmetic, and code that does not say which one it uses is not reproducible. Figure 35-2 sets
that group out in numbers.

<figure>
{{#include ../../../figures/35-2-the-group-in-numbers.en.svg}}
</figure>

Figure 35-2 · the group is the baseline, in numbers — four rewards
({{num:grpo.r1}}, {{num:grpo.r2}}, {{num:grpo.r3}}, {{num:grpo.r4}}) against their mean
{{num:grpo.mean}} give deviations {{num:grpo.dev1}} and {{num:grpo.dev2}}; divided by the sample
std {{num:grpo.std.sample}} they become advantages {{num:grpo.adv1}} and {{num:grpo.adv2}}

Now the flat group. Give all four answers the reward the checker gives a correct one: the mean is
{{num:grpo.flat.mean}}, every deviation is zero, the standard deviation is {{num:grpo.flat.std}},
and the division has nothing to divide by. Every implementation guards this case and returns
{{num:grpo.flat.adv}} for all four answers. The consequence is worth more than the guard: a prompt
where the model passes every sample and a prompt where it fails every sample both teach nothing in
that batch. The useful prompts are the mixed ones, and a group of four is what makes the standard
deviation so noisy — one lucky pass among three failures is worth {{num:grpo.adv1}}, not the
reward 1. The size of a step depends on the other three answers in its group.

Then the clip, with chapter 33's $\varepsilon = {{num:ppo.eps}}$ and range
$[{{num:ppo.clip.low}}, {{num:ppo.clip.high}}]$. Take a ratio of ${{num:ppo.toy.ratio}}$ for the
answer with advantage ${{num:grpo.adv1}}$: the two terms are $\rho A = {{num:grpo.step.pos.rA}}$
and $\operatorname{clip}(\rho)A = {{num:ppo.clip.high}} \times {{num:grpo.adv1}} =
{{num:grpo.step.pos.clipA}}$, so the minimum is
{{num:grpo.step.pos.min}} and the ratio is capped — no more gradient in that direction, exactly the
stop sign of chapter 33. The same ratio for an answer with advantage
${{num:grpo.adv2}}$ gives ${{num:grpo.step.neg.rA}}$ and ${{num:grpo.step.neg.clipA}}$, minimum
{{num:grpo.step.neg.min}}: unclipped, so a below-average answer is still pushed down. On the other
side of the trust region, ratio ${{num:ppo.toy.low.ratio}}$, the positive-advantage answer scores
${{num:grpo.step.low.pos.rA}}$ against ${{num:grpo.step.low.pos.clipA}}$, minimum
{{num:grpo.step.low.pos.min}} (pulled back toward the old policy), and the negative-advantage
answer scores ${{num:grpo.step.low.neg.rA}}$ against ${{num:grpo.step.low.neg.clipA}}$, minimum
{{num:grpo.step.low.neg.min}} (clipped). Four cases, the same geometry as chapter 33's toy.

What it costs. Models: with a learned reward model GRPO keeps three copies — policy, reference,
reward model — {{num:grpo.three.bytes}} bytes, about {{num:grpo.three.mib}} MiB for C-11M in fp32.
With a verifiable reward the reward model is gone and two copies remain, {{num:dpo.two.bytes}} bytes
or {{num:dpo.two.mib}} MiB, the same count chapter 34 arrived at by a different route, against
chapter 33's four copies at {{num:ppo.four.mib}} MiB. Sampling: PPO asks for one completion per
prompt, GRPO for $G$ of them, so per prompt the toy below generates four answers instead of one and
keeps four sets of old log-probabilities. The critic's forward pass is traded for $G-1$ extra
generations — a bad trade for a long-answer task, a good one when generation is cheap and the
critic is hard to fit.

## Where to look in TinyLLM

There is no GRPO in the package, and no part of a GRPO loop either. A case-insensitive search for
`grpo`, `ppo`, `reward`, `preference`, `critic`, `advantage`, `rlhf`, `dpo`, `verifier` or
`verifiable` across `tinyllm/`, `configs/` and `tests/` returns nothing — not one line. `tinyllm/`
holds eight modules plus `__init__.py`: `config`, `data`, `evaluate`, `lr`, `model`, `sample`,
`tokenizer`, `train`. The two pieces a roll-out could reuse are there and neither is RL:
`Llama.generate(idx, max_new_tokens, temperature, top_k, top_p, seed, use_cache, eos_id)` samples a
continuation from a prompt, so a group sampler could call it $G$ times with different seeds; and
`tinyllm/sample.py` already writes deterministic samples to a markdown file with a memorisation
probe, `longest_train_match`, which checks whether a sample copies training text — a check on
text, not on an answer. There is no answer parser, no test runner, no reward function and no
checker of a final result anywhere in the package; the one function named `verify_manifest` in
`tinyllm/data.py` checks sha256 digests of data artifacts, not answers. `cross_entropy(logits,
labels, ignore_index=-1)` is still the only loss, and it compares vocabulary logits with token
labels: it has no place for a scalar advantage or a ratio to an old policy.

The contract agrees about the order. `TinyLLM-plan` PLAN §6, the Phase 1 → Phase 2 contract, adds
`tinyllm/sft.py`, `scripts/build_sft_data.py` and `configs/sft-c11m.yaml`, plus tests and reports
and commits dated after 2026-12-05, and needs zero edits to Phase 1 code; the rows 5,000–9,999 of
the test split are held back for Phase 2 evaluation. No line names a reward, a checker, a rollout or
GRPO. And SFT comes first for a reason the arithmetic above makes plain: a base model answers
almost nothing correctly, so a group of four would be four zeros, the mean and the spread would be
zero, and every advantage would be zero. Chapter 29's SFT checkpoint is what gives the groups any
mix of right and wrong to learn from.

A Phase 3 GRPO row would have to add a seeded group sampler, a checker per task, storage for the
old policy's per-token log-probabilities, the group normalisation with its zero-spread guard, the
clipped surrogate with a per-token KL to a frozen reference, and a report that logs held-out
accuracy beside reward, response length and mean KL. None of that is in this repository, so the
honest state is chapter 33's again: a recipe in the literature and no curve to show.

## The lab

The arithmetic below is standard-library Python. Run it from the book directory; it imports
nothing from TinyLLM and needs no model. It computes the group mean and deviations, the two
standard-deviation conventions, the flat group, the clipped surrogate in the four cases, and the
memory of three and two copies of C-11M:

```
python3 -c "import math; r=(1.0,0.0,0.0,0.0); n=len(r); m=sum(r)/n; d=[x-m for x in r]; s_s=math.sqrt(sum(x*x for x in d)/(n-1)); s_p=math.sqrt(sum(x*x for x in d)/n); A=[x/s_s for x in d]; print(round(m,2),[round(x,2) for x in d],round(s_s,6),round(s_p,6)); print([round(a,6) for a in A],[round(x/s_p,6) for x in d],round(sum(A),6)); e=0.2; lo,hi=1-e,1+e; c=lambda x:min(hi,max(lo,x)); f=lambda rho,a:(round(c(rho),2),round(rho*a,6),round(c(rho)*a,6),round(min(rho*a,c(rho)*a),6)); print(round(lo,2),round(hi,2),[f(rho,a) for rho,a in ((1.3,1.5),(1.3,-0.5),(0.7,1.5),(0.7,-0.5))]); r2=(1.0,1.0,1.0,1.0); m2=sum(r2)/4; d2=[x-m2 for x in r2]; s2=math.sqrt(sum(x*x for x in d2)/3); A2=[0.0]*4 if s2==0 else [x/s2 for x in d2]; print(round(m2,2),round(s2,6),[round(a,6) for a in A2]); print(f'{3*45633024:,}',round(3*45633024/1048576,3),f'{2*45633024:,}',round(2*45633024/1048576,3))"
```

It prints:

```
0.25 [0.75, -0.25, -0.25, -0.25] 0.5 0.433013
[1.5, -0.5, -0.5, -0.5] [1.732051, -0.57735, -0.57735, -0.57735] 0.0
0.8 1.2 [(1.2, 1.95, 1.8, 1.8), (1.2, -0.65, -0.6, -0.65), (0.8, 1.05, 1.2, 1.05), (0.8, -0.35, -0.4, -0.4)]
1.0 0.0 [0.0, 0.0, 0.0, 0.0]
136,899,072 130.557 91,266,048 87.038
```

The first line is the mean, the four deviations, the sample standard deviation and the population
standard deviation. The second is the advantages under each convention and their sum. The third
line is the clip: bounds, then for each pair (ratio, advantage) the clipped ratio, $\rho A$,
$\operatorname{clip}(\rho)A$ and the minimum. The fourth is the flat group: mean, spread and four
zero advantages. The fifth is the memory of three copies of C-11M (policy, reference, reward model)
and of two copies (policy, reference), in bytes and MiB. Every number has a hand-calculation record
in `facts/handcalc.toml`.

Now the repository check. In `~/git/TinyLLM`:

```
ls tinyllm/*.py
grep -rnEi '\b(grpo|ppo|reward|preference|critic|advantage|rlhf|dpo|verifier|verifiable)\b' tinyllm/ configs/ tests/ | wc -l
```

It prints the nine file names and then `0`. There is no `grpo.py`, no `ppo.py`, no `reward.py`, no
`checker.py` and no `sft.py`.

The exercise is to redo the arithmetic and then read off what is missing. Pick your own group of
four rewards — mixed, like two passes and two failures — compute the mean, the two standard
deviations and the advantages under each convention, then take the best answer's advantage and run
the clipped surrogate at ratios 1.3 and 0.7. Ask of every case whether the gradient through the
ratio is zero. Then take a group of four passes and explain in one sentence what the update does.
Finally count, in words, what a GRPO step needs that TinyLLM does not have: a group sampler, a
checker, stored old log-probabilities, a zero-spread guard, and a frozen reference with a KL sum.
If you can name those five and write the objective from memory, you have the whole of what this
chapter could not run.

## Three common misreadings

**Misreading 1 — "GRPO is PPO minus the critic, so it is cheaper and needs no reference."** The
critic goes; the reference stays, because the KL term is still measured against a frozen SFT copy,
and the old policy's log-probabilities still have to be stored so that $\rho_i$ has a denominator.
What is bought is not a free lunch but a different price list: one network's forward pass fewer per
step, $G-1$ more completions per prompt. And the group is only a baseline when the prompt produces
a mix of rewards; four zeros give four zero advantages, so the prompts that teach are the ones the
policy already half-solves. The method therefore sits on top of SFT, not in place of it.

**Misreading 2 — "a verifiable reward cannot be hacked, so the KL leash can be loosened."** A
checker is a program and programs are satisfied in ways their authors did not plan. A format reward
can be collected while the answer is wrong; an answer-only match accepts a right number reached by
incoherent working; a lenient normaliser accepts a substring of a longer expression; a test suite
that misses the edge case passes code that fails on it. DeepSeek-R1 (2025) uses an accuracy reward
beside a format reward and names reward hacking and language mixing among the problems its runs
met, which is the honest reason to keep the leash and to measure more than the reward. The checks a
report should carry: held-out accuracy on problems the roll-outs never saw, format-pass rate
reported separately from accuracy, the response-length distribution, a hand-read sample of
"solved" answers for spurious solutions, and a stricter mutating of the checker to see whether the
pass rate survives it.

**Misreading 3 — "the advantage is just the reward; the normalisation is cosmetic."** The mean
subtraction makes the sign relative to the prompt's own typical outcome: a pass in a group where
one of four passed is worth {{num:grpo.adv1}}, and a pass in a group where all four passed is worth
{{num:grpo.flat.adv}}. The standard-deviation division then sets a common scale across prompts,
which is what makes one learning rate serve easy and hard problems at once — but it also divides by
a number estimated from four samples, so the step size of one answer depends on the other three.
The same group divided by the other standard-deviation convention gives {{num:grpo.adv.pop1}}
instead of {{num:grpo.adv1}}. That is why the toy above prints both.

### Self-check

1. Write the GRPO advantage and the GRPO objective. Which term replaced the critic, which term of
   chapter 33's PPO objective is unchanged, and why does the reference model survive?
2. For rewards $({{num:grpo.r1}}, {{num:grpo.r2}}, {{num:grpo.r3}}, {{num:grpo.r4}})$, compute the
   mean, the deviations and the advantages under both standard-deviation conventions. What does a
   group of four passes give, and why does that matter for which prompts teach?
3. With $\varepsilon = {{num:ppo.eps}}$ and ratio ${{num:ppo.toy.ratio}}$, compute the clipped
   surrogate for $A = {{num:grpo.adv1}}$ and $A = {{num:grpo.adv2}}$. Which branch has zero
   gradient, and how does the negative-advantage case differ?
4. Count the copies of C-11M in fp32 for GRPO with a learned reward model and with a checker. What
   is the new cost that offsets the critic, and why is SFT a prerequisite rather than a
   replacement?
5. What does the search of `tinyllm/`, `configs/` and `tests/` return? What does the
   Phase 1 → Phase 2 contract add, and what five pieces would a GRPO row need before any reward
   number could be reported?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| group rewards (toy) | {{num:grpo.r1}} / {{num:grpo.r2}} / {{num:grpo.r3}} / {{num:grpo.r4}} | design toy for this chapter; one pass in a group of four |
| group mean / deviations | {{num:grpo.mean}} / {{num:grpo.dev1}}, {{num:grpo.dev2}} | hand calculation, `facts/handcalc.toml` |
| sample std / population std | {{num:grpo.std.sample}} / {{num:grpo.std.pop}} | the two conventions, same group |
| advantages, $n-1$ convention | {{num:grpo.adv1}} / {{num:grpo.adv2}} | $(r_i - \mathrm{mean}) / \mathrm{std}$; sum {{num:grpo.adv.sum}} |
| advantages, $n$ convention | {{num:grpo.adv.pop1}} / {{num:grpo.adv.pop2}} | {{num:grpo.adv.ratio}} times larger |
| flat group | mean {{num:grpo.flat.mean}}, std {{num:grpo.flat.std}}, advantages {{num:grpo.flat.adv}} | all four rewards equal |
| clip range ε (toy) | {{num:ppo.eps}} | chapter 33's design constant |
| surrogate at ratio {{num:ppo.toy.ratio}}, $A = {{num:grpo.adv1}}$ | {{num:grpo.step.pos.min}} | $\min(\rho A, \operatorname{clip}(\rho)A)$; clipped |
| surrogate at ratio {{num:ppo.toy.ratio}}, $A = {{num:grpo.adv2}}$ | {{num:grpo.step.neg.min}} | unclipped |
| surrogate at ratio {{num:ppo.toy.low.ratio}} | {{num:grpo.step.low.pos.min}} / {{num:grpo.step.low.neg.min}} | other side of the trust region |
| three fp32 copies of C-11M | {{num:grpo.three.bytes}} bytes ({{num:grpo.three.mib}} MiB) | policy, reference, reward model; one copy = {{num:ppo.copy.bytes}} bytes |
| two fp32 copies | {{num:dpo.two.bytes}} bytes ({{num:dpo.two.mib}} MiB) | policy and frozen reference; chapter 33's four = {{num:ppo.four.mib}} MiB |
| GRPO code in TinyLLM | none — no rollout, no critic, no checker, no reward model | `tinyllm/`, `configs/`, `tests/`; `TinyLLM-plan` PLAN §6 |
| literature | Shao et al. (2024); DeepSeek-R1 (2025); Schulman et al. (2017); Rafailov et al. (2023) | cited in the text; no numbers quoted from them |