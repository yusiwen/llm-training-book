<!--
status: draft
kind: demo
evidence: — (hand calculation)
-->

# 34 · DPO

## The question

Chapter 33 trained a policy to climb a reward model's score with a KL leash, and needed four
models in memory and fresh samples from the policy at every step. If you already hold preference
pairs — a prompt, a chosen answer, a rejected one — do you need the reward model at all?

This is a hand-calculation chapter — **not run here**. TinyLLM has no DPO code: no preference
pairs, no reward model, no policy optimiser, no reference copy, and the Phase 1 → Phase 2 contract
adds only an SFT module. Everything numeric below is a toy computed by hand and re-checked with
`python3`; the figure draws that toy, and nothing here is a measurement. The idea is Rafailov et
al. (2023), Direct Preference Optimization, which builds on the pairwise objective of Christiano
et al. (2017) and on the SFT → reward model → PPO pipeline of Ouyang et al. (2022).

## Intuition first

Chapter 33's picture was a puppy on a spring leash with a trainer holding up a scorecard. The
puppy chased the scorecard and the spring stopped it from drifting. DPO starts from one
observation about that picture: at rest, the scorecard and the spring say the same thing. A
policy that is optimal for a reward under the leash sits at a distance from the reference that is
exactly what the reward paid for. How much more eagerly the policy writes an answer than the
frozen SFT copy would — the log-ratio of the two probabilities — is that reward divided by β.
There is no separate scorecard to learn; the scorecard can be read off the policy itself.

So DPO does not learn a scorer and then chase it. It takes each preference pair and asks the
policy directly: do you make the chosen answer more likely than the reference does, by more than
you make the rejected answer more likely? The question is a comparison of two log-ratios, and the
answer goes into chapter 32's pair loss. Nothing in the loop produces text; the pairs are fixed
data, so an epoch looks like SFT's — the same batch every time — instead of a rollout.

Two things disappear. The reward model is gone: nothing is trained on the pairs except the
policy. The critic and the sampling loop are gone: no value head, no on-policy batch, no
generation per step. Two things stay. A reference policy, frozen, because the log-ratio is
measured against it. And preference pairs, because the loss is defined on a chosen and a rejected
answer.

That leaves two models in memory instead of four: the policy being trained and a frozen copy of
the SFT model. The saving is in models and sampling, not in passes: every pair still needs a
forward pass through the policy for its log-probabilities and one through the reference, which
does not receive a gradient.

Figure 34-1 draws one pair through both paths — chapter 33's reward model and DPO's implicit
reward — and shows that they end at the same margin and the same loss.

<figure>
{{#include ../../../figures/34-1-dpo-is-a-reparameterisation.en.svg}}
</figure>

Figure 34-1 · DPO is a re-parameterisation — the same preference pair scored by a reward model
(chapter 33) and by the implicit reward $\beta \ln(\pi_\theta/\pi_{\text{ref}})$ (this chapter),
both reaching one pair loss; **hand calculation, not a measurement**

## The formula

Start from chapter 33's objective for a single prompt $x$: expected reward under the policy, minus
the leash.

$$ \max\_\pi \quad \mathbb{E}\_{y \sim \pi(\cdot \mid x)}[r(x, y)] - \beta \\, \mathrm{KL}\big(\pi(\cdot \mid x) \Vert \pi\_{\text{ref}}(\cdot \mid x)\big) $$

This one has a closed-form solution, and that is the whole trick. The maximum is at

$$ \pi^*(y \mid x) = \frac{1}{Z(x)} \\, \pi_{\text{ref}}(y \mid x) \\, \exp\\!\left(\frac{r(x, y)}{\beta}\right), \qquad Z(x) = \sum_y \pi_{\text{ref}}(y \mid x) \\, \exp\\!\left(\frac{r(x, y)}{\beta}\right) $$

$Z(x)$ is a normaliser over every response the policy could write for that prompt; it is what
makes the right-hand side sum to one. Read the equation as a statement about the best policy for
a reward: it is the reference, tilted toward high-reward answers by a factor $\exp(r/\beta)$, and
renormalised. Take the logarithm and solve for $r$:

$$ r(x, y) = \beta \ln \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \ln Z(x) $$

The first term is the implicit reward DPO uses. The second depends on $x$ only, so it is the same
for the chosen and the rejected answer of one prompt and cancels in the difference
$r(x, y_w) - r(x, y_l)$. Substitute that difference into chapter 32's Bradley–Terry loss, write
$\Delta_w = \ln(\pi_\theta(y_w \mid x)/\pi_{\text{ref}}(y_w \mid x))$ for the chosen answer and
$\Delta_l$ for the rejected one, and the loss of one pair is

$$ L_{\text{DPO}}(\theta) = -\ln \sigma\big(\beta [\Delta_w - \Delta_l]\big) $$

No reward model appears. $\theta$ is the policy's weights, the same weights that produce
$\pi_\theta$; the reference $\pi_{\text{ref}}$ never receives a gradient; $\beta$ is chapter 33's
leash strength and keeps its job. The pair is the same object chapter 32 used: prompt, chosen
answer, rejected answer.

Work the identity by hand with $\beta = {{num:dpo.beta}}$. Take three responses, reference
probabilities $({{num:dpo.id.pref1}}, {{num:dpo.id.pref2}}, {{num:dpo.id.pref3}})$ and rewards
$({{num:dpo.id.r1}}, {{num:dpo.id.r2}}, {{num:dpo.id.r3}})$. Multiply each reference probability by
$\exp(r/\beta)$: the three weights are {{num:dpo.id.w1}}, {{num:dpo.id.w2}} and {{num:dpo.id.w3}},
so $Z = {{num:dpo.id.z}}$, $\ln Z = {{num:dpo.id.lnz}}$ and
$\beta \ln Z = {{num:dpo.id.const}}$. Dividing by $Z$ gives the optimal policy
$({{num:dpo.id.opt1}}, {{num:dpo.id.opt2}}, {{num:dpo.id.opt3}})$. Now invert:
$\beta \ln(\pi^*/\pi_{\text{ref}})$ is {{num:dpo.id.lr1}}, {{num:dpo.id.lr2}} and
{{num:dpo.id.lr3}}; add $\beta \ln Z = {{num:dpo.id.const}}$ and the answers come back as
{{num:dpo.id.r1}}, {{num:dpo.id.r2}} and {{num:dpo.id.r3}} — the rewards the toy started from. For
the pair (first response, third response) the implicit margin is
$\beta({{num:dpo.id.lr1}} - ({{num:dpo.id.lr3}})) = {{num:dpo.id.margin}}$, which is exactly
$r_1 - r_3 = {{num:dpo.id.rdiff}}$. The constant did not matter for a pair, and it never enters
the loss.

Now the loss on that pair as the policy moves. At initialisation $\pi_\theta = \pi_{\text{ref}}$, so
both log-ratios are zero, the gap is zero, the margin is zero and
$\sigma(0) = {{num:dpo.init.sigma}}$: the loss is $\ln 2 = {{num:dpo.init.loss}}$, the tie value of
chapter 32, and the gradient $dL/d\Delta = \beta(\sigma - 1)$ is {{num:dpo.init.grad}} — a push of
{{num:dpo.init.push}} on each log-ratio. Suppose the policy has moved a little, to
$\Delta_w = {{num:dpo.mid.lrw}}$ and $\Delta_l = {{num:dpo.mid.lrl}}$, a gap of
{{num:dpo.mid.delta}}: the margin is {{num:dpo.mid.margin}},
$\sigma = {{num:dpo.mid.sigma}}$, the loss has fallen to {{num:dpo.mid.loss}} and the push to
{{num:dpo.mid.push}}. Take instead the optimal policy of the identity toy, with log-ratios
{{num:dpo.moved.lrw}} and {{num:dpo.moved.lrl}}: the gap is {{num:dpo.moved.delta}}, the margin
{{num:dpo.moved.margin}}, $\sigma = {{num:dpo.moved.sigma}}$, the loss {{num:dpo.moved.loss}} and
the push {{num:dpo.moved.push}}. That loss is chapter 32's right-way pair at margin 0.80, as it has
to be: the two paths in Figure 34-1 are the same arithmetic.

The gradient with respect to the policy is short. With $\Delta$ the log-ratio gap,
$\partial L/\partial \Delta = \beta(\sigma(\beta \Delta) - 1)$, negative until the pair is ranked
comfortably right, and it reaches the two answers with opposite signs:

$$ \nabla_\theta L = -\beta \\, \sigma(-\beta \Delta) \left[ \nabla_\theta \ln \pi_\theta(y_w \mid x) - \nabla_\theta \ln \pi_\theta(y_l \mid x) \right] $$

So a step raises the log-probability of the chosen answer and lowers that of the rejected one by
the same amount, weighted by how wrong the pair still is. Two things differ from SFT: one loss
compares two answers rather than one answer against a label; and the weight is not the residual
of chapter 9 but a logistic function of a margin that $\beta$ sets. Two things differ from PPO: no
reward model and no critic, and no ratio to an old policy, because there is no on-policy batch.

What $\beta$ does can be read from the sweep. Hold the gap fixed at {{num:dpo.moved.delta}} and
turn the coefficient. At $\beta = {{num:dpo.beta.low}}$ the margin is
{{num:dpo.sweep.b01.margin}}, $\sigma = {{num:dpo.sweep.b01.sigma}}$ and the loss
{{num:dpo.sweep.b01.loss}} — barely better than a coin flip. At $\beta = {{num:dpo.beta.mid}}$
the margin is {{num:dpo.sweep.b025.margin}}, $\sigma = {{num:dpo.sweep.b025.sigma}}$ and the loss
{{num:dpo.sweep.b025.loss}}; at $\beta = {{num:dpo.beta.high}}$ the margin is
{{num:dpo.sweep.b10.margin}}, $\sigma = {{num:dpo.sweep.b10.sigma}}$ and the loss
{{num:dpo.sweep.b10.loss}}. A larger $\beta$ means the same log-ratio gap buys a bigger margin, so
the loss pushes harder to separate the pair, and — the chapter 33 reading — moving away from the
reference costs more. A smaller $\beta$ lets the policy drift far from the reference before the
margin grows, so the data barely constrains it. Published DPO runs use a $\beta$ near
{{num:dpo.beta.low}} with log-ratios of several nats; this toy uses {{num:dpo.beta}} so the
numbers stay readable, and the mechanism is the same.

What it costs. Two copies of the model in memory: for C-11M at fp32, {{num:dpo.two.bytes}} bytes,
about {{num:dpo.two.mib}} MiB, against chapter 33's four copies at {{num:ppo.four.mib}} MiB. No
reward-model pass, no critic, no generation per step. What is paid is one forward pass through
the policy, with gradients, and one through the reference, without, for every pair. So the memory
and the loop shrink; the data does not: the pairs are the same preference pairs chapter 32
needed, and the reference is a second model to keep.

## Where to look in TinyLLM

The package has no DPO and no preference data. A case-insensitive search for `dpo`, `preference`
or `reward` across `tinyllm/`, `configs/` and `tests/`, in Python and YAML files, returns nothing;
a search for `sft` across `tinyllm/` and `configs/` returns nothing either. `tinyllm/` holds eight
modules plus `__init__.py` — `config`, `data`, `evaluate`, `lr`, `model`, `sample`, `tokenizer`,
`train` — so there is no `dpo.py`, no `preference.py` and no `sft.py`. `Llama.forward` returns
next-token logits, which is the tensor a log-probability would be computed from, and
`cross_entropy(logits, labels, ignore_index=-1)` returns one mean over the positions where labels
are not masked: it is built to average, not to hand back two sequences' summed log-probabilities.
`tinyllm/evaluate.py` consumes the same mask to score a split (chapter 13). Nothing loads a pair,
nothing sums a log-ratio over tokens, and nothing keeps a frozen copy of the model beside the
trained one.

The contract agrees about the order. `TinyLLM-plan` PLAN §6, the Phase 1 → Phase 2 contract, adds
`tinyllm/sft.py`, `scripts/build_sft_data.py` and `configs/sft-c11m.yaml`, plus tests and reports,
and names nothing else. A DPO row would have to add a pair builder (a prompt, two responses, one
marked chosen), a reference copy loaded from the SFT checkpoint and frozen, a per-response
log-probability sum for both models, and the pair loss above — none of which appears in the
contract. SFT is also what produces the checkpoint that pairs would be written from: chapter 32
made the point that pairs need a model that can answer, and chapter 29's SFT run is that model.

The honest state is chapter 32's and chapter 33's again: the recipe is in the literature and the
code is not in this repository. No DPO run, no preference pairs, no reward-model-free curve.

## The lab

The arithmetic below is standard-library Python. Run it from the book directory; it imports
nothing from TinyLLM and needs no model. It computes the identity toy, the three states of the
pair loss, the $\beta$ sweep, and the two-copy memory and held-out accuracy figures:

```
python3 -c "import math; s=lambda z:1/(1+math.exp(-z)); L=lambda m:math.log(1+math.exp(-m)); b=0.5; pr=(0.5,0.3,0.2); r=(0.4,0.0,-0.4); w=[p*math.exp(x/b) for p,x in zip(pr,r)]; Z=sum(w); print(round(w[0],6),round(w[1],2),round(w[2],6),round(Z,6),round(math.log(Z),6),round(b*math.log(Z),6)); opt=[x/Z for x in w]; print([round(o,6) for o in opt]); lr=[math.log(o/p) for o,p in zip(opt,pr)]; print([round(x,6) for x in lr],round(lr[0]-lr[2],2),round(b*(lr[0]-lr[2]),2)); g=lambda lw,ll:(round(lw-ll,2),round(b*(lw-ll),2),round(s(b*(lw-ll)),6),round(L(b*(lw-ll)),6),round(b*(s(b*(lw-ll))-1),6)); print(g(0.0,0.0)); print(g(0.40,-0.60)); print(g(lr[0],lr[2])); h=lambda m:(round(m,2),round(s(m),6),round(L(m),6)); print([h(bx*1.6) for bx in (0.1,0.25,1.0)]); print(f'{2*45633024:,}',round(2*45633024/1048576,3),round(7/8,3))"
```

It prints:

```
1.11277 0.3 0.089866 1.502636 0.407221 0.203611
[0.740545, 0.199649, 0.059805]
[0.392779, -0.407221, -1.207221] 1.6 0.8
(0.0, 0.0, 0.5, 0.693147, -0.25)
(1.0, 0.5, 0.622459, 0.474077, -0.18877)
(1.6, 0.8, 0.689974, 0.371101, -0.155013)
[(0.16, 0.539915, 0.616344), (0.4, 0.598688, 0.513015), (1.6, 0.832018, 0.183901)]
91,266,048 87.038 0.875
```

The first line is the three weights, $Z$, $\ln Z$ and $\beta \ln Z$. The second is the optimal
policy; the third is the three log-ratios, the gap and the margin. Lines four to six are the pair
loss at initialisation, after a little training, and at the identity toy's optimum, each as
(gap, margin, $\sigma$, loss, gradient). The seventh line is the sweep: at gap 1.60, the three
pairs (margin, $\sigma$, loss) for the three $\beta$ values. The eighth is the two-copy memory in
bytes and MiB and the held-out accuracy of 7 right pairs out of 8. Every number has a
hand-calculation record in `facts/handcalc.toml`.

Now the repository check. In `~/git/TinyLLM`:

```
ls tinyllm/*.py
grep -rnEi '\b(dpo|preference|reward)\b' tinyllm/ configs/ tests/ --include='*.py' --include='*.yaml' | wc -l
```

It prints the nine file names and then `0`. There is no `dpo.py`, no `preference.py`, no `sft.py`.

The exercise is to redo the arithmetic and then read off what is missing. Pick your own pair of
log-probabilities for a chosen and a rejected answer, compute the gap, the margin at
$\beta = {{num:dpo.beta}}$ and the loss, then rerun with $\beta = {{num:dpo.beta.low}}$ and
$\beta = {{num:dpo.beta.high}}$ and say which direction the loss pushes. Take the three-response
toy and check the inversion yourself. Then count, in words, what a DPO training step needs that
TinyLLM does not have: a file of pairs, a frozen reference, a sum of log-probabilities per
response, and a loss that reads two answers. If you can name those four and write the loss from
memory, you have the whole of what this chapter could not run.

## Three common misreadings

**Misreading 1 — "DPO is a different objective from RLHF; it is supervised learning."** The loss
looks supervised — a fixed pair, a binary label — but it is the same KL-regularised objective as
chapter 33, solved for its optimum and substituted back into the comparison loss. That is why
$\beta$ is the same symbol with the same meaning: it is the coefficient of the KL term. What
disappears is the reward model and the critic, not the reference and not the leash. The
difference is engineering: no sampling loop, so no on-policy batch, and no separate scorer to
train and re-train.

**Misreading 2 — "no reward model, so there is nothing to game; DPO cannot over-optimise."** The
implicit reward is $\beta \ln(\pi_\theta/\pi_{\text{ref}})$, so raising the chosen log-ratio and
lowering the rejected one is still the whole game, and the loss has no lower bound from a
partition function. With fixed pairs the cheapest way to widen the gap can be to make the
rejected answer much less likely, not to make the chosen one better — likelihood displacement,
where the chosen answer's probability can fall while the margin grows. Longer answers collect
more tokens and so more log-ratio, so a length or verbosity bias can appear as well. Evaluation
therefore reads more than the loss: held-out pair accuracy — a pair counts as right when the gap
is positive, which is the same as $\sigma(\beta \Delta) > 0.5$; on {{num:dpo.holdout.pairs}}
held-out pairs with {{num:dpo.holdout.correct}} ranked the right way the accuracy is
{{num:dpo.holdout.accuracy}}, and one flipped pair moves it by a further
{{num:dpo.holdout.step}} — beside a win-rate
comparison against the SFT model on fresh prompts and the independent checklist of chapter 31.
Rafailov et al. (2023) reported win rates from a judge model on summarisation, single-turn
dialogue and sentiment tasks and compared DPO with a PPO-based RLHF baseline; no number from that
paper is quoted here, because none was re-checked for this book.

**Misreading 3 — "DPO replaces SFT and needs no reference model."** It needs a frozen reference
policy, usually the SFT model: the log-ratio is defined against it, $\beta$ multiplies it, and
without it the loss has nothing to measure. It also usually starts from the SFT checkpoint, so
SFT is a prerequisite rather than a replacement. And the reference is an anchor to the SFT
distribution, not to the base model — so DPO keeps the policy near the SFT answers, which is the
same leash chapter 33 drew, only pulled by the pair loss instead of a reward model.

### Self-check

1. Starting from $\max E[r] - \beta \mathrm{KL}(\pi \Vert \pi_{\text{ref}})$, derive the closed
   form for $\pi^*$ and invert it for $r$. Why does $\beta \ln Z(x)$ drop out of a pair's margin?
2. With $\beta = {{num:dpo.beta}}$, a chosen log-ratio of {{num:dpo.mid.lrw}} and a rejected one
   of {{num:dpo.mid.lrl}}, compute the gap, the margin, $\sigma$ and the loss. Which state of the
   chapter is this, and what does the gradient do to each answer?
3. What does $\beta$ do? Give the margin and the loss at gap 1.60 for
   $\beta = {{num:dpo.beta.low}}$, {{num:dpo.beta.mid}} and {{num:dpo.beta.high}}, and say which
   side holds the policy closer to the reference.
4. Name the two models still in memory and the two things DPO still needs. Why is the batch not
   on-policy, and what is still paid for every pair?
5. What does the search of `tinyllm/`, `configs/` and `tests/` return for `dpo`, `preference` and
   `reward`? Which files does the contract add, and what four pieces would a DPO row need before
   any number could be reported?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| $\beta$ for the toys | {{num:dpo.beta}} | design constant for the worked toy; the leash coefficient of chapter 33 |
| identity toy weights | {{num:dpo.id.w1}} / {{num:dpo.id.w2}} / {{num:dpo.id.w3}} | $\pi_{\text{ref}} \exp(r/\beta)$, hand calculation |
| partition $Z$ / $\ln Z$ / $\beta \ln Z$ | {{num:dpo.id.z}} / {{num:dpo.id.lnz}} / {{num:dpo.id.const}} | `facts/handcalc.toml` |
| optimal policy | {{num:dpo.id.opt1}} / {{num:dpo.id.opt2}} / {{num:dpo.id.opt3}} | $w / Z$ |
| log-ratios of the optimal policy | {{num:dpo.id.lr1}} / {{num:dpo.id.lr2}} / {{num:dpo.id.lr3}} | $\ln(\pi^*/\pi_{\text{ref}})$ |
| gap / margin / reward difference | {{num:dpo.id.lrdiff}} / {{num:dpo.id.margin}} / {{num:dpo.id.rdiff}} | implicit margin equals $r_1 - r_3$ |
| pair loss at initialisation | {{num:dpo.init.loss}} | $\ln 2$; $\sigma = {{num:dpo.init.sigma}}$, push {{num:dpo.init.push}} |
| pair loss after a little training | {{num:dpo.mid.loss}} | gap {{num:dpo.mid.delta}}, $\sigma = {{num:dpo.mid.sigma}}$, push {{num:dpo.mid.push}} |
| pair loss at the toy's optimum | {{num:dpo.moved.loss}} | gap {{num:dpo.moved.delta}}, margin {{num:dpo.moved.margin}}, push {{num:dpo.moved.push}} |
| $\beta$ sweep at gap {{num:dpo.moved.delta}} | {{num:dpo.sweep.b01.loss}} / {{num:dpo.sweep.b025.loss}} / {{num:dpo.sweep.b10.loss}} | at $\beta = {{num:dpo.beta.low}}$ / {{num:dpo.beta.mid}} / {{num:dpo.beta.high}} |
| two fp32 copies of C-11M | {{num:dpo.two.bytes}} bytes ({{num:dpo.two.mib}} MiB) | policy + frozen reference; four copies in chapter 33 = {{num:ppo.four.mib}} MiB |
| held-out pair accuracy | {{num:dpo.holdout.accuracy}} ({{num:dpo.holdout.correct}} of {{num:dpo.holdout.pairs}}) | toy held-out set, this chapter; not a measurement |
| DPO code in TinyLLM | none — no pairs, no reference copy, no pair loss, no `sft.py` | `tinyllm/`, `configs/`, `tests/`; `TinyLLM-plan` PLAN §6 |
| literature | Rafailov et al. (2023); Christiano et al. (2017); Ouyang et al. (2022) | cited in the text |
