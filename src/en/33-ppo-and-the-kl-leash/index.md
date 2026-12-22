<!--
status: draft
kind: demo
evidence: — (literature)
-->

# 33 · PPO and the KL leash

## The question

Chapter 32 built a judge that gives an answer a score; chapter 29 produced an SFT model that
can write answers. How do you train that model to climb the judge's score without its language
falling apart — and what stops it from gaming the judge instead?

This is a literature chapter — **not run here**. TinyLLM has no reinforcement-learning code: no
PPO module, no critic, no reference policy, no reward model, and no preference pairs. The
Phase 1 → Phase 2 contract adds only an SFT module; an RL loop is a later idea. Everything
numeric below is a hand calculation on a toy, re-checked with `python3`; the first figure is a
schematic, not a measurement. The sources are Schulman et al. (2017) for PPO, Christiano et al.
(2017) and Stiennon et al. (2020) for preference optimisation, and Ouyang et al. (2022) for the
SFT → reward model → PPO pipeline at scale.

## Intuition first

Imagine a puppy on a long spring leash tied to its owner. The puppy is the policy — the
language model you are training. The owner is the reference model — a frozen copy of the model
after SFT, standing still. A trainer off to the side holds up a score: the reward model of
chapter 32. The puppy wants the score to go up. Without a leash, it will happily learn anything
that raises a number printed on a card, even if that means barking in a strange pattern the
trainer happens to like. Pull too hard on the leash and the puppy cannot move at all. The
spring's tension is the KL divergence between the policy's token distribution and the
reference's; it grows as the policy puts probability where the reference puts little, and it
pulls the policy back toward the SFT language.

That picture has four models in it, and all four need to be in memory at once. The *policy*
$\pi_\theta$ is the language model being trained; it generates the responses. The *reference*
$\pi_{\text{ref}}$ is a frozen copy of the SFT model that anchors the leash — it never receives
a gradient. The *reward model* $r_\phi$ is chapter 32's scalar judge, also frozen, scoring a
whole response. The *critic* $V_\psi$ is a fourth copy of the network with a scalar value head;
its job is to predict the expected return from a prefix, so the update knows whether a response
did better or worse than expected. Only the policy and the critic are trained. The other two
stand still.

The loop: give the policy a prompt $x$ and let it generate an answer $y$ token by
token. The reward model scores the finished answer. The reference model's probabilities for
those same tokens give the leash term; the critic gives a baseline. Their combination is the
advantage and the clipped PPO objective, which updates the policy a little. Then the loop
samples fresh answers from the new policy. That freshness is the big difference from SFT:
chapter 28's objective fits a fixed pair set, while here the answers are produced by the model
being trained, so the batch is on-policy.

Figure 33-1 draws the four models and the loop, with the KL term as the spring between policy
and reference.

<figure>
{{#include ../../../figures/33-1-the-kl-leash.en.svg}}
</figure>

Figure 33-1 · The KL leash — policy, reference, reward model and critic around one PPO update,
with the KL term drawn as the spring between the policy and the frozen SFT reference;
**schematic — not measured**

Why does the leash exist at all? Because the reward model is a proxy. Chapter 32's judge was
fitted to comparisons from one policy on one distribution; as soon as optimisation pushes the
answer distribution away from that data, the score stops being a good predictor of what a person
would prefer. The policy finds inputs where the judge is confidently wrong. This is reward
hacking — Amodei et al. (2016) named it, Stiennon et al. (2020) reported the gold reward falling
once optimisation pushed far enough, and Ouyang et al. (2022) described the same over-optimisation
for language models. Without a leash two things go wrong together: the score climbs, and the text
drifts into repetitive or degenerate patterns ("language collapse"). The KL penalty makes every
step away from the SFT distribution cost something, so only moves that gain reward faster than
they cost in distance are worth taking. It is a safety valve, and it is also the thing that keeps
the model speaking like a language model.

Figure 33-2 draws that trade: the reward model's score rises with distance while a gold score falls.

<figure>
{{#include ../../../figures/33-2-reward-up-kl-up.en.svg}}
</figure>

Figure 33-2 · reward up, KL up — three leash strengths and where reward hacking starts;
**schematic — not measured**

## The formula

The whole objective of RLHF from preferences is one line:

$$ \max\_\theta \quad \mathbb{E}\_{x \sim D,\quad y \sim \pi\_\theta(\cdot \mid x)}\big[r\_\phi(x, y)\big] - \beta \mathrm{KL}\big(\pi\_\theta(\cdot \mid x) \Vert \pi\_{\text{ref}}(\cdot \mid x)\big) $$

Read it piece by piece. $x$ is a prompt drawn from a prompt set $D$; $y$ is a complete response
sampled from the current policy $\pi_\theta$ (not from a fixed dataset); $r_\phi(x,y)$ is the
frozen reward model's scalar; $\pi_{\text{ref}}$ is the frozen SFT policy; $\beta > 0$ is the
leash strength; and the KL divergence measures how far the policy's distribution has moved from
the reference's:

$$ \mathrm{KL}(\pi\_\theta \Vert \pi\_{\text{ref}}) = \mathbb{E}\_{y \sim \pi\_\theta}\Big[\ln \frac{\pi\_\theta(y \mid x)}{\pi\_{\text{ref}}(y \mid x)}\Big] $$

For a language model the response probability is a product of token probabilities, so the log
ratio of a response is a sum over its tokens. That is why implementations can subtract the
penalty token by token: with $y_t$ the token at position $t$,

$$ R(x, y) = r_\phi(x, y) - \beta \sum_{t=1}^{|y|} \ln \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{ref}}(y_t \mid x, y_{<t})} $$

This $R(x,y)$ is the score the policy actually climbs. Each token where the policy is more
confident than the reference pays a price; its expectation under the policy is
$\beta \mathrm{KL}$. The phrase "per-token KL penalty" means this sum, not a separate
regulariser bolted on.

Work the KL part by hand. Let a policy over three tokens be
$\pi = ({{num:ppo.kl.p1}}, {{num:ppo.kl.p2}}, {{num:ppo.kl.p3}})$ and the reference be
$({{num:ppo.kl.q1}}, {{num:ppo.kl.q2}}, {{num:ppo.kl.q3}})$. The three terms $p_i \ln(p_i/q_i)$
are {{num:ppo.kl.term1}}, {{num:ppo.kl.term2}} and {{num:ppo.kl.term3}}; they sum to
$\mathrm{KL} = {{num:ppo.kl.total}}$. (The raw log-ratios of the first two tokens are
{{num:ppo.logratio1}} and {{num:ppo.logratio2}}, and they are weighted by the policy's
probabilities in the expectation.) At $\beta = {{num:ppo.beta}}$ the penalty is
{{num:ppo.kl.penalty}}: a reward of {{num:ppo.reward}} becomes {{num:ppo.net}}. The divergence
is not symmetric: the reversed $\mathrm{KL}(\pi_{\text{ref}} \Vert \pi)$ is
{{num:ppo.kl.reverse}}, so the direction matters. Now move the policy farther, to
$({{num:ppo.kl2.p1}}, {{num:ppo.kl2.p2}}, {{num:ppo.kl2.p3}})$: its terms are
{{num:ppo.kl2.term1}}, {{num:ppo.kl2.term2}} and {{num:ppo.kl2.term3}}, the divergence rises to
{{num:ppo.kl2.total}}, the penalty at the same $\beta$ is {{num:ppo.kl2.penalty}}, and the net
score falls to {{num:ppo.kl2.net}}. The demonstration is tiny but carries the shape: a
policy that puts much more mass on one token pays a larger tax and keeps less of the reward.

PPO is the algorithm that climbs this objective without stepping off the cliff. It needs one
more quantity, the probability ratio between the new policy and the old policy that generated
the batch:

$$ \rho_t(\theta) = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{old}}(y_t \mid x, y_{<t})}, \quad L^{\text{CLIP}}(\theta) = \mathbb{E}_t\big[\min\big(\rho_t A_t,\quad \operatorname{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon) A_t\big)\big] $$

Here $\pi_{\text{old}}$ is a frozen copy of the policy from the moment the batch was generated,
so $\rho_t = 1$ at the start of the update. $\varepsilon$ is the clip range, a small number such
as ${{num:ppo.eps}}$ in our worked toy; the ratio gets clipped into
$[{{num:ppo.clip.low}}, {{num:ppo.clip.high}}]$. $A_t$ is the advantage — how much better this
token's action turned out to be than the critic expected from that prefix. The clipped surrogate
is the "PPO" part: it optimizes the same reward objective but refuses to give credit for moving
the probability ratio far past the trust region.

The advantage needs a baseline and that is the critic's job: $A_t = Q(s_t, y_t) - V_\psi(s_t)$,
where the return $Q$ comes from the reward $R$ and the critic's prediction $V_\psi(s_t)$ is
subtracted to reduce variance. In practice advantage estimators use generalised advantage
estimation (GAE) — a weighted blend of the critic's one-step prediction and the full sampled
return, controlled by $\lambda$; small $\lambda$ trusts the critic and is biased, large
$\lambda$ trusts the samples and is noisy. For a language-model response with one reward at the
end and a KL penalty on each token, the return is the accumulated shaped reward and the critic
is another copy of the transformer with a scalar head ({{num:rm.head.params}} parameters on
C-11M, the same shape as chapter 32's reward head).

Now the clip by hand. Take a token whose ratio is $\rho = {{num:ppo.toy.ratio}}$, with
$\varepsilon = {{num:ppo.eps}}$. The clip range is
$[{{num:ppo.clip.low}}, {{num:ppo.clip.high}}]$, so the clipped ratio is
{{num:ppo.toy.ratio.clipped}}. If the advantage is positive, $A = {{num:ppo.toy.adv_pos}}$, the
two terms are $\rho A = {{num:ppo.toy.pos.rA}}$ and
$\operatorname{clip}(\rho)A = {{num:ppo.toy.pos.clipA}}$; the minimum is
{{num:ppo.toy.pos.min}}. The objective is clipped, and the gradient through the ratio is zero:
further pushing this probability higher earns nothing. If the advantage is negative,
$A = {{num:ppo.toy.adv_neg}}$, the terms are ${{num:ppo.toy.neg.rA}}$ and
${{num:ppo.toy.neg.clipA}}$, and the minimum is {{num:ppo.toy.neg.min}} — unclipped, with
gradient ${{num:ppo.toy.grad_neg}}$ through the ratio, so a worse-than-expected token is still
penalised for becoming even more likely. On the other side, with
$\rho = {{num:ppo.toy.low.ratio}}$, a positive-advantage term is {{num:ppo.toy.low.pos.min}}
(not clipped: the model is penalised for pulling away from a good action), while a
negative-advantage term is {{num:ppo.toy.low.neg.min}} (clipped: no extra reward for pushing
further down). The min removes only the incentive to leave the trust region in the direction
that already helps — it is a stop sign, not a cap on the reward. Figure 33-3 puts both
branches on one axis.

<figure>
{{#include ../../../figures/33-3-what-the-clip-does.en.svg}}
</figure>

Figure 33-3 · what the clip does — the ratio r is fenced between {{num:ppo.clip.low}} and
{{num:ppo.clip.high}}: past {{num:ppo.clip.high}} the objective stops rewarding a bigger ratio
(positive advantage) and below {{num:ppo.clip.low}} a negative-advantage ratio stops being penalised

This is where the book's single new term finally lives. Chapters 1 to 31 trained the same loss,
$-\ln p$ of an observed token (chapter 28 only masked which tokens
counted); chapter 32 learned a scalar but still trained it on pairs of observed labels. Here
the target is no longer an observed token at all: it is the reward $r_\phi$ minus the leash
$\beta \mathrm{KL}$, and the policy's own probabilities appear as ratios $\rho_t$ against its
old self and its reference self. Chapter 5 said preference learning would add the one genuinely
new term; this reward-and-KL pair is it.

What each piece costs, in data and compute. Data: the reward model needs preference pairs
(chapter 32); the policy loop needs prompts, and from each prompt the policy generates fresh
responses. Because the batch is on-policy, it must be regenerated after the update (or reused
for a few clipped epochs), so the data is produced by the model rather than stored. Compute:
four models in memory simultaneously — policy and critic trained, reference and reward model
frozen. A C-11M model has {{num:era_b.c11m.params}} parameters; in fp32 one copy is
{{num:era_b.c11m.params}} × 4 bytes = {{num:ppo.copy.bytes}} bytes, about
{{num:ppo.copy.mib}} MiB, so four copies are {{num:ppo.four.bytes}} bytes, about
{{num:ppo.four.mib}} MiB, before gradients, optimizer states or activations for the two
trainable copies. Each update also pays for generation (one forward pass per token per
response), reward scoring, reference log-probabilities and a critic forward pass. SFT, by
contrast, needs one copy of the model and one forward-backward pass over a fixed batch.

## Where to look in TinyLLM

There is no PPO and no RL loop in the package. A case-insensitive grep for the words `ppo`,
`reward`, `preference`, `critic`, `advantage`, `rlhf`, `dpo` and `kl_penalty` across `tinyllm/`,
`configs/` and `tests/` returns nothing — not one line. `tinyllm/model.py` has the two
mechanisms an RL loop would reuse and neither is RL: `Llama.forward` returns next-token logits
and `generate()` samples a continuation, so responses can be produced;
`cross_entropy(logits, labels, ignore_index=-1)` is still the only loss in the package, and it
compares vocabulary logits against token labels. It has no place to put a scalar reward, an
advantage, a ratio to an old policy, or a reference log-probability. There is no `sft.py`
either: `tinyllm/` contains `config.py`, `data.py`, `evaluate.py`, `lr.py`, `model.py`,
`sample.py`, `tokenizer.py` and `train.py`, and nothing else.

The plan agrees about the order. `TinyLLM-plan` PLAN §6, the Phase 1 → Phase 2 contract, adds
exactly three named files for Phase 2: `tinyllm/sft.py`, `scripts/build_sft_data.py` and
`configs/sft-c11m.yaml`, plus tests and reports. A reward model (chapter 32), a policy
optimizer, a critic, a reference copy and a KL coefficient appear in none of those lines. The
reserved rows 5,000–9,999 are kept for Phase 2 evaluation (chapter 31), not for RL rollouts. A
Phase 3 would have to add all of it: a rollout loop that stores per-token log-probabilities
under the old policy and the reference, a scalar reward model and its pair data, a value head
with GAE, a β schedule and a report that logs mean reward, mean KL and response length together
— and a held-out checklist to tell whether any of it improved the answers.

The honest state is therefore the same as chapter 32's: the pipeline has a recipe in the
literature and no code in this repository. Nothing in this chapter is a TinyLLM measurement,
and there is no reward curve to show.

## The lab

The arithmetic below is standard-library Python. Run it from the book directory; it imports
nothing from TinyLLM and needs no model. It computes the clip toy (both sides of the trust
region, both advantage signs) and the two KL toys:

```
python3 -c "import math; e=0.2; lo,hi=1-e,1+e; c=lambda r:min(hi,max(lo,r)); f=lambda r,a:min(r*a,c(r)*a); print(round(lo,2),round(hi,2),round(c(1.3),2)); print(round(f(1.3,1.0),2),round(f(1.3,-1.0),2),round(f(0.7,1.0),2),round(f(0.7,-1.0),2)); print(round(math.log(0.5/0.4),6),round(math.log(0.3/0.4),6)); p=(0.5,0.3,0.2); q=(0.4,0.4,0.2); k=sum(a*math.log(a/b) for a,b in zip(p,q)); print(round(k,6),round(0.1*k,6),round(1-0.1*k,6)); p2=(0.7,0.2,0.1); k2=sum(a*math.log(a/b) for a,b in zip(p2,q)); print(round(k2,6),round(0.1*k2,6),round(1-0.1*k2,6)); print(round(sum(b*math.log(b/a) for a,b in zip(p,q)),6))"
```

It prints:

```
0.8 1.2 1.2
1.2 -1.3 0.7 -0.8
0.223144 -0.287682
0.025267 0.002527 0.997473
0.183787 0.018379 0.981621
0.025815
```

The first line is the clip bounds and the clipped ratio; the second is the four objective values
(ratio {{num:ppo.toy.ratio}} with positive then negative advantage, ratio
{{num:ppo.toy.low.ratio}} with positive then negative advantage). The third is the two token
log-ratios; the fourth is KL, its penalty at β = {{num:ppo.beta}} and the net reward for the
closer policy; the fifth does the same for the farther policy; the sixth is the reversed KL.
Every number has a hand-calculation record in `facts/handcalc.toml`.

Now the repository check. In `~/git/TinyLLM`:

```
ls tinyllm/*.py
grep -rnEi '\b(ppo|reward|preference|critic|advantage|rlhf|dpo|kl_penalty)\b' tinyllm/ configs/ tests/ | wc -l
```

It prints the eight module names and then `0`: nothing in the package, configs or tests matches
any of those words, and there is no `sft.py`, `ppo.py`, `reward.py` or `value.py`.

The exercise is to build the missing pieces on paper. Take a two-token response with the toy
distributions above. Write the shaped reward $R$ with β = {{num:ppo.beta}}, compute KL by hand,
and check the sign of every term. Then take a ratio of {{num:ppo.toy.ratio}} and fill in both
cases of the clipped surrogate for a positive and a negative advantage; say which branch has
zero gradient. Finally count the four models' weight memory for C-11M at fp32 and state which
two need gradients. If you can do these three things without looking back, you have the whole
mechanism that this chapter could not run.

## Three common misreadings

**Misreading 1 — "the KL term is just a regulariser; set β tiny and climb the reward".** The
reward model is a proxy trained on pairs from one distribution. Without a leash the policy is
free to leave that distribution and find the judge's errors; the score climbs while the answers
get worse, the classic reward-hacking curve (Amodei et al. 2016; Stiennon et al. 2020; Ouyang
et al. 2022). β is not a cosmetic weight: too small and the leash does not hold; too large and
the penalty swamps the reward, so the policy stays glued to the SFT copy and gains nothing. And
because the reward model's scale is arbitrary (chapter 32), β has no meaning until the reward is
normalised — compare β against the reward's spread, not against its raw level.

**Misreading 2 — "the clip constant is a learning rate, and clipping caps the reward".** The
ratio clip is a trust region on the probability ratio, not a step size on the weights and not a
ceiling on the score. The objective is a minimum of two terms: for a positive advantage it stops
paying for ratio increases above $1 + \varepsilon$, and for a negative advantage it stops paying
for ratio decreases below $1 - \varepsilon$; on the opposite side the term continues to pull.
That is why the toy with ratio {{num:ppo.toy.ratio}} shows the positive-advantage term clipped
to {{num:ppo.toy.pos.min}} while the negative-advantage term keeps the full
{{num:ppo.toy.neg.min}}. The reward is still whatever the reward model says; the clip only
limits how much the surrogate can be improved by moving one token's probability far in the
direction that already helps.

**Misreading 3 — "reward goes up, so the policy is getting better".** A rising reward-model
score is a statement about the proxy, not about the answers. The diagnostic is a set of numbers
read together: mean reward, mean KL from the reference, response length, and the independent
held-out checklist of chapter 31. In the over-optimisation regime the reward keeps rising while
KL rises and human or gold evaluation falls; a report that shows only reward cannot distinguish
improvement from hacking. This is also why the chapter has no improvement to report for
TinyLLM: there is no reward model, no PPO loop and no rollout data here to score.

### Self-check

1. Write the RLHF objective and define every symbol. Why did chapter 5 call the reward-and-KL
   pair the one genuinely new term, when chapters 1–31 all used $-\ln p$?
2. With $\rho = {{num:ppo.toy.ratio}}$ and $\varepsilon = {{num:ppo.eps}}$, compute the clipped
   surrogate for $A = {{num:ppo.toy.adv_pos}}$ and $A = {{num:ppo.toy.adv_neg}}$. Which one is
   clipped, and why does the min keep the other one unclipped?
3. Compute $\mathrm{KL}(\pi \Vert \pi_{\text{ref}})$ for
   $\pi = ({{num:ppo.kl.p1}}, {{num:ppo.kl.p2}}, {{num:ppo.kl.p3}})$ and the reference
   $({{num:ppo.kl.q1}}, {{num:ppo.kl.q2}}, {{num:ppo.kl.q3}})$; give the penalty at
   $\beta = {{num:ppo.beta}}$ and the net reward with $r = {{num:ppo.reward}}$. Why is the
   reverse KL different?
4. Name the four models in memory and say which two are trained. For C-11M in fp32, how many
   bytes do four copies take, and what does the critic supply to the update?
5. What does a search of `tinyllm/`, `configs/` and `tests/` return for `ppo`, `reward` and
   `critic`? Which files does `TinyLLM-plan` PLAN §6 say Phase 2 adds, and what would a Phase 3
   row have to add before any reward number could be reported?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| clip range ε (toy) | {{num:ppo.eps}} | design constant for the worked toy; PPO clip range |
| clip bounds | {{num:ppo.clip.low}} / {{num:ppo.clip.high}} | $1 - \varepsilon$ / $1 + \varepsilon$ |
| toy ratio / clipped ratio | {{num:ppo.toy.ratio}} / {{num:ppo.toy.ratio.clipped}} | hand calculation, `facts/handcalc.toml` |
| objective, positive / negative advantage | {{num:ppo.toy.pos.min}} / {{num:ppo.toy.neg.min}} | clipped surrogate on the toy ratio |
| objective at ratio {{num:ppo.toy.low.ratio}} | {{num:ppo.toy.low.pos.min}} / {{num:ppo.toy.low.neg.min}} | other side of the trust region |
| KL toy, closer policy | {{num:ppo.kl.total}} | $\sum p_i \ln(p_i/q_i)$, `facts/handcalc.toml` |
| penalty at β = {{num:ppo.beta}} / net reward | {{num:ppo.kl.penalty}} / {{num:ppo.net}} | with reward {{num:ppo.reward}} |
| KL toy, farther policy | {{num:ppo.kl2.total}} | penalty {{num:ppo.kl2.penalty}}, net {{num:ppo.kl2.net}} |
| reverse KL | {{num:ppo.kl.reverse}} | $\mathrm{KL}(\pi_{\text{ref}} \Vert \pi)$ on the same toy |
| one fp32 copy of C-11M | {{num:ppo.copy.bytes}} bytes ({{num:ppo.copy.mib}} MiB) | {{num:era_b.c11m.params}} × 4 bytes |
| four fp32 copies | {{num:ppo.four.bytes}} bytes ({{num:ppo.four.mib}} MiB) | policy, reference, reward model, critic |
| C-11M parameter count | {{num:era_b.c11m.params}} | `reports/2026-04-25-c11m.md`; chapter 19 |
| scalar head on C-11M | {{num:rm.head.params}} parameters | chapter 32 hand calculation |
| RL code in TinyLLM | none — no PPO, critic, reference, reward model, `sft.py` | `tinyllm/`, `configs/`, `tests/`; `TinyLLM-plan` PLAN §6 |
| literature | Schulman et al. (2017); Christiano et al. (2017); Stiennon et al. (2020); Ouyang et al. (2022); Amodei et al. (2016) | cited in the text |
