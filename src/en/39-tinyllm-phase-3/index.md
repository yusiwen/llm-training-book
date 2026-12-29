<!--
status: draft
kind: measured
evidence: reports/2026-12-25-pref-50k-data.md; reports/2026-12-25-recipeC-rm.md; reports/2026-12-25-recipeF-rm.md; reports/2026-12-25-recipeJ-rm.md; reports/2026-12-25-recipeK-rm.md; reports/2026-12-25-recipeB-dpo.md; reports/2026-12-25-recipeC-grpo.md; reports/2026-12-25-recipeK-ppo.md; reports/2026-12-25-recipeL-l0.md; reports/2026-12-26-recipeL-l1.md; reports/2026-12-26-recipeL-l2.md; experiments/E9_phase3_results.py; TinyLLM-plan PLAN §15.4, §15.23-§15.26
-->

# 39 · TinyLLM Phase 3: preference and RL — what was built and measured

## The question

What did TinyLLM's Phase 3 add beyond supervised fine-tuning, and which of its arms actually
passed a pre-registered bar?

Supervised fine-tuning taught the S2 checkpoint to follow the chat template. It did not add a
reward model, a way to rank two answers, or an optimizer that lets a policy climb a score.
Phase 3 added four arms on top of the same S2 checkpoint: a reward model (RM), direct
preference optimization (DPO), group-relative policy optimization with a programmatic
verifier (GRPO), and PPO with a KL leash. Three of the four met both the accuracy target and
the retention guard on the first full pass. PPO did not: it triggered its hard stop, and a
second, pre-registered stabilization protocol completed without a hard stop but with only a
modest and mixed gain. This chapter records the whole campaign: the data build, the selected
arms, the bars, the failures, and the exact numbers behind them.

## Intuition first

Picture a workshop with one machine already calibrated: the SFT model. Phase 3 is four
different ways to use that machine without wrecking it.

The first way is a **judge**: show the machine two answers to one prompt, ask which is
better, and fit a score. The score is cheap to query, so PPO can let the machine chase it.
The second way is to skip the judge: fit the preference pair directly into the machine's
own likelihood, so the policy becomes the reward model. The third way is to use a **program**
as the judge: if the task's answer can be checked, group several answers and normalize each
one's advantage against its siblings. The fourth way is **PPO**: keep a frozen reference
copy, let the policy generate fresh answers, and subtract a KL penalty for drifting from the
reference.

Each arm has two things to prove. It has to move a target metric, and it must not destroy
the language the SFT model already learned. The target is the arm's held-out accuracy or
constraint pass rate; the guard is a checklist, two length ratios, a story val bpb, and a
held-out pair loss. Figure 39-1 shows the four arms and the data each one reads.

<figure>
{{#include ../../../figures/39-1-phase-3-arms.en.svg}}
</figure>

Figure 39-1 · the Phase 3 arms — four ways to move past SFT, each card naming its data,
objective and recorded outcome; schematic, the measured values are markers in this chapter

## The formula

Chapter 32's pairwise loss says that a reward model ranks a pair correctly when its margin
is positive. The score that Phase 3 reports is the average of that indicator over held-out
pairs, with an exact tie counted as half a win:

$$ A = \frac{1}{N}\sum_{i=1}^{N} \left( \mathbf{1}[r(x_i, y_{i,+]}) > r(x_i, y_{i,-})] + \frac{1}{2}\mathbf{1}[r(x_i, y_{i,+}) = r(x_i, y_{i,-})] \right) $$

Work the selected RM by hand. On the {{num:p3.rm.pairs}} held-out pairs it has
{{num:p3.rm.wins}} wins and {{num:p3.rm.ties}} ties, so the numerator is
{{num:p3.rm.wins}} + 1 = {{num:p3.rm.wins_plus}} and the accuracy is
{{num:p3.rm.wins_plus}} / {{num:p3.rm.pairs}} = {{num:p3.rm.acc}}. The best non-learned
baseline is the S2 model's mean negative log-likelihood, {{num:p3.rm.baseline}}. The bar asks
for at least half a point above it: {{num:p3.rm.baseline}} + 0.05 = {{num:p3.rm.bar}}. The
selected RM is above that line by {{num:p3.rm.margin}}. The arithmetic is small; the important
part is that the bar was written down before the run, and the same held-out file was used for
every RM round.

The retention guard is the second axis. For an arm to count as safe, the SFT held-out pair
loss must stay at or below {{num:p3.ret.loss.limit}}, story val bpb at or below {{num:p3.ret.bpb.limit}}, the 12-item
checklist must pass {{num:p3.rm.checklist}}, and both length ratios must stay at or below
1.10×. A high accuracy with a broken guard is not a pass; chapter 37 explains why the guard is
not optional.

Two consequences follow. First, accuracy is comparable across rounds only because the same
{{num:p3.data.heldout}} reserved pairs stay fixed while the training pairs grow. Second,
retention is measured on the SFT ruler, not on the preference pairs: the checklist catches
off-distribution instructions, the length ratios catch verbosity and repetition, and the
pair loss catches general forgetting. A model can separate every corruption family in a
preference pair and still fail to follow a plain instruction, which is exactly what
happened between the 50k J2 run and the K4 repair.

## Where to look in TinyLLM

The core modules now exist. `tinyllm/verify.py` contains the programmatic constraint
checker; `tinyllm/reward.py` contains the pairwise reward model, the SFT anchor and the
report writer; `tinyllm/dpo.py`, `tinyllm/grpo.py` and `tinyllm/ppo.py` contain the three
policy optimizers. The shared phase configuration is in `tinyllm/sft.py` (template, mask
and pair evaluation) and `tinyllm/anchor.py` (the replay anchor that keeps an unfrozen
backbone near SFT).

The data side lives in `scripts/build_pref_data.py` and `scripts/build_pref_data_v2.py`
(preference pairs, including the expanded 50k build) and `scripts/build_rl_data.py` (RLVR
prompts and constraint checks). `data/manifest.json` records two preference blocks (`pref`
and `pref_50k`) and the `rlvr` block with hashes; `configs/recipe*-rm-*.yaml`,
`recipe*-dpo-*.yaml`, `recipe*-grpo-*.yaml` and `recipe*-ppo-*.yaml` hold each arm's
pre-registered settings. The reports behind this chapter are
`reports/2026-12-25-recipeK-rm.md` (RM), `reports/2026-12-25-recipeB-dpo.md` (DPO),
`reports/2026-12-25-recipeC-grpo.md` (GRPO), and
`reports/2026-12-25-recipeK-ppo.md` and `reports/2026-12-26-recipeL-l2.md` (PPO).

The important design choice was the gate order. A reward model has to clear its bar before
PPO can use it; PPO is not allowed to hide a failed RM. DPO and GRPO have their own bars
and their own retention guards. Every dev sweep read only the dev split; the selected
checkpoint read the held-out file once. Later rounds judged a failure as a negative result
instead of editing the bar.

The 50k preference build is additive on purpose. It samples candidates from rows 20,000
and above, writes a new train file of {{num:p3.data.train}} pairs and a matched dev file,
and leaves the original 20k train, 1k dev and 2,000 held-out files byte-identical; the
manifest keeps the old `pref` block beside the new `pref_50k` block. The hard families
(swap_last_two and wrong_story) are half the new mix instead of two fifths, which is the
lever that moved held-out RM accuracy from the 20k plateau around {{num:p3.rm.f4.held}} to
the 50k J2 value {{num:p3.rm.j2.acc}}. The lesson is not "more data is always better" — the
same J2 model failed retention — but that the data mix decides how much accuracy is
available before the retention trade-off starts.

The RLVR prompts also come in three files from one builder: `rlvr_train` derives from
`sft_train_100k`, `rlvr_dev` from `sft_dev_100k`, and `rlvr_heldout` from
`sft_heldout_100k`, so the held-out split still comes from reserved rows 5,000–9,999. The
four families (subject, two_subjects, target_word, three_sentences) contribute
{{num:rlvr.per.train}} / {{num:rlvr.per.dev}} / {{num:rlvr.per.heldout}} prompts each, for
{{num:rlvr.train}} / {{num:rlvr.dev}} / {{num:rlvr.heldout}} in total. Dev is read only by
the grid; held-out is read once at the end. Experiment E11 recomputes these counts together
with the product ledger.

**Products and files.** Every arm writes one `ckpt.pt` under its own `runs/<date>-<name>/`,
next to `config.yaml`, `log.jsonl`, `metrics.json` and `run.log`; the conclusions this book
quotes come from the tracked `reports/*.md`. A checkpoint is self-describing: config,
config hash, step, seed, manifest sha256 and tokenizer sha256 travel inside it, and a loader
builds the model from `ckpt["config"]` and checks the tokenizer sha256 first.

| stage | product file | what is inside | who uses it |
|---|---|---|---|
| SFT | `runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt` | full Llama `model_state_dict` plus config, hashes, step, seed and optimizer state | the shared start and frozen reference of all four arms |
| reward model | `ckpt.pt` (`kind: "reward"`) | the S2 backbone plus a scalar head; a scorer, not a chat policy | PPO's frozen reward |
| DPO / GRPO | their own `ckpt.pt` | a full Llama; each one is the model, no base needed at inference | each arm's candidate policy |
| PPO | `ckpt.pt` plus `value_head.pt` | the full policy weights and a separately saved value head; reference and reward model are external frozen checkpoints | candidate policy |
| LoRA | `adapter.pt` | the two-matrix delta, {{num:lora.run.adapter_bytes}} bytes, with base, tokenizer and manifest hashes | mounted on the frozen C-11M |

Except for the LoRA adapter, every `ckpt.pt` holds **full weights**: it starts from S2 and
evolves from there, so it is the model by itself and needs neither the pretrained nor the
SFT checkpoint at inference. The reward model's checkpoint carries the full backbone too,
but its head is a scalar with {{num:rm.head.params}} parameters and its role is scoring, not
policy. PPO writes an extra `value_head.pt` (the critic's value head, unused at inference);
the reference and the reward model are never copied into its product.

## The lab

Run the book's Phase 3 experiment. It reads no weights and trains nothing; it recomputes
the selected-arm checks from the recorded numbers:

```
python3 experiments/E9_phase3_results.py
```

It prints:

```
Phase 3 selected-arm checks
RM: held-out 0.9840 vs bar 0.9735 -> margin +0.0105 (met)
RM retention: pair 0.956691, bpb 0.402258, checklist 12/12, length 1.0417x / 0.9718x (met)
DPO: implicit 0.9850, pair 0.9684, bpb 0.405064, checklist 12/12 (met)
GRPO: families improved 3; deltas +0.305 +0.650 +0.555 +0.000; pair 0.9707, bpb 0.405310 (met)
PPO K4: hard stop step 149; sft loss 8.1299 = 7.8x limit; checklist 0/12
L2: held-out RLVR 0.3138 vs S2 0.2988 -> +0.0150; retention loss 0.960119, bpb 0.400589, checklist 12/12
L2 families: subject +0.2150, two_subjects -0.1750, target_word +0.0200, three_sentences +0.0000
```

The numbers tell a longer story. The first RM attempt froze the S2 backbone and trained only
the scalar head; it reached {{num:p3.rm.h2.held}} on held-out pairs and stopped far short of
the bar. Unfreezing the last eight blocks with an SFT anchor lifted the held-out result to
{{num:p3.rm.f4.held}} on 20,000 preference pairs, still short. The 50k build increased the
preference set from 20,000 to {{num:p3.data.train}} pairs, with
{{num:p3.data.shuffle}} shuffle, {{num:p3.data.swap}} swap, {{num:p3.data.wrong}}
wrong-story and {{num:p3.data.trunc}} truncated pairs, while keeping a fresh
{{num:p3.data.dev}}-pair dev set and the original {{num:p3.data.heldout}} held-out pairs.
The selected J2 model then reached {{num:p3.rm.j2.acc}} on held-out pairs, but its
checklist fell to {{num:p3.rm.j2.checklist}} and its checklist length ratio rose to
{{num:p3.rm.j2.len}}×; the retention guard failed. The final K4 recipe kept the 50k data
and raised the SFT anchor to 0.55 over three epochs; it reached
{{num:p3.rm.acc}}, with each family at {{num:p3.rm.fam.shuffle}} / {{num:p3.rm.fam.swap}} /
{{num:p3.rm.fam.trunc}} / {{num:p3.rm.fam.wrong}}. Its retention was a pair loss of
{{num:p3.rm.loss}}, val bpb {{num:p3.rm.bpb}}, checklist {{num:p3.rm.checklist}}, and length
ratios {{num:p3.rm.len}}× and {{num:p3.rm.len16}}×. That is the first full RM pass.

DPO did not need a separate scorer. The selected D3 run reached implicit accuracy
{{num:p3.dpo.acc}}, a held-out pair loss of {{num:p3.dpo.loss}}, val bpb
{{num:p3.dpo.bpb}}, checklist {{num:p3.dpo.checklist}}, and length ratios
{{num:p3.dpo.len.check}}× and {{num:p3.dpo.len.held}}×. All of its pre-registered checks
passed. DPO is the cheapest of the preference arms to reason about because the pair is the
loss; it is also the arm that most clearly shows what retention costs: the SFT pair loss rose
from the S2 value, and the guard is what keeps that rise bounded.

GRPO is the verifiable arm, and it is careful about what "verifiable" means here. The
TinyStories corpus has no arithmetic ground truth; the checker verifies four constraint
families, not truth. The selected CG2 run improved {{num:p3.grpo.families}} families by at
least 0.10: subject {{num:p3.grpo.subject.base}} → {{num:p3.grpo.subject.after}}
({{num:p3.grpo.delta.subject}}), two_subjects {{num:p3.grpo.two.base}} →
{{num:p3.grpo.two.after}} ({{num:p3.grpo.delta.two}}), and target_word
{{num:p3.grpo.target.base}} → {{num:p3.grpo.target.after}}
({{num:p3.grpo.delta.target}}). The fourth family, three_sentences, stayed at
{{num:p3.grpo.three}}; a hard format family with no signal in the group is not magically
solved by group normalization. Retention held: pair loss {{num:p3.grpo.loss}}, val bpb
{{num:p3.grpo.bpb}}, checklist 12/12.

PPO is the arm that failed first. Using the K4 reward checkpoint on the RLVR prompts, the
policy hit the hard-stop guard at step {{num:p3.ppo.step}} with SFT held-out pair loss
{{num:p3.ppo.loss}} ({{num:p3.ppo.excess}}× the limit), val bpb {{num:p3.ppo.bpb}}, and
checklist {{num:p3.ppo.checklist}}. The RM score fell from {{num:p3.ppo.rm.first}} to
{{num:p3.ppo.rm.last}}, true verifier pass from {{num:p3.ppo.true.first}} to
{{num:p3.ppo.true.last}}, KL mean rose from {{num:p3.ppo.kl.first}} to
{{num:p3.ppo.kl.last}}, and completions hit the {{num:p3.ppo.tok.last}}-token cap. The
diagnostic L0 on {{num:p3.l0.n}} dev prompts found the RM was not simply anti-correlated
with the verifier: Spearman(RM, pass) was {{num:p3.l0.sp.pass}}, and mean RM on passing
responses was {{num:p3.l0.rm.pass}} against {{num:p3.l0.rm.fail}} on failures, against a
pass rate of {{num:p3.l0.pass}}; length correlation was {{num:p3.l0.sp.len}}. The failure was
an optimization collapse, not a reversed scorer. The stabilized probes (advantage
normalization, a smaller learning rate, stronger KL and a guard every ten steps) were
healthy; L1a reached last-10 true pass {{num:p3.l1a.pass}} and L1b
{{num:p3.l1b.pass}}. The 300-step L2 run then finished without a hard stop: SFT pair loss
{{num:p3.l2.loss}}, val bpb {{num:p3.l2.bpb}}, checklist {{num:p3.l2.checklist}}, length
ratios {{num:p3.l2.len.check}}× / {{num:p3.l2.len.held}}×. On the RLVR held-out greedy
check it moved overall from the S2 baseline {{num:p3.l2.s2}} to {{num:p3.l2.overall}}
({{num:p3.l2.delta}}), but the families were mixed: subject {{num:p3.l2.subj.s2}} →
{{num:p3.l2.subj.ppo}} ({{num:p3.l2.delta.subj}}), two_subjects {{num:p3.l2.two.s2}} →
{{num:p3.l2.two.ppo}} ({{num:p3.l2.delta.two}}), target_word {{num:p3.l2.target.s2}} →
{{num:p3.l2.target.ppo}} ({{num:p3.l2.delta.target}}), and three_sentences at
{{num:p3.l2.three}} ({{num:p3.l2.delta.three}}). Training curves were similarly modest: RM
score {{num:p3.l2.rm.first}} → {{num:p3.l2.rm.last}}, true pass {{num:p3.l2.true.first}} →
{{num:p3.l2.true.last}}, tokens {{num:p3.l2.tok.first}} → {{num:p3.l2.tok.last}}, KL
{{num:p3.l2.kl.first}} → {{num:p3.l2.kl.last}}.

After L2, a pre-registered follow-up (Recipe M, PLAN §16.2) asked whether adding the
programmatic verifier to the terminal reward would repair the family imbalance. It kept every
L2 stabilizing setting and changed only the reward to `0.1 * (1.0 * RM + 5.0 * verifier)`.
The 300-step run completed the protocol again: SFT pair loss {{num:p3.recipeM.loss}}, val bpb
{{num:p3.recipeM.bpb}}, checklist 12/12, length guard pass, wall {{num:p3.recipeM.wall}} s,
guard not triggered. Overall held-out RLVR greedy came out at {{num:p3.recipeM.overall}} vs S2
{{num:p3.recipeM.s2}} ({{num:p3.recipeM.delta}}, slightly above L2's
{{num:p3.l2.overall}}). The pre-registered quality bar failed on all three checks: the overall
delta was below its +0.05 minimum, the worst family delta {{num:p3.recipeM.worst}} was below
−0.05 (two_subjects delta {{num:p3.recipeM.two}}), and only {{num:p3.recipeM.improved}} family
improved by at least 0.05 (subject {{num:p3.recipeM.subject}}; target_word
{{num:p3.recipeM.target}}; three_sentences {{num:p3.recipeM.three}}). The negative result is
recorded as-is; the bar was not moved, the PPO quality line is closed, and L2 remains the
protocol-completed PPO result.

## Common misreadings

**Misreading 1 — "the RM cleared its bar, so it is safe as a PPO reward."** The K4 reward
model passed accuracy and retention on the fixed preference test, and PPO still collapsed
within 50 steps on the RLVR prompts. A held-out pairwise accuracy is a statement about pairs
from one distribution; the policy's own completions are off that distribution, and the
reward's scale is arbitrary. The PPO hard stop is the empirical counter-example to the
sentence "a good reward model makes PPO safe."

**Misreading 2 — "the stabilized PPO run solved alignment."** L2 completed 300 steps, met
the retention guard and had a positive overall RLVR greedy change, but the change rested on
subject improving while two_subjects fell by {{num:p3.l2.delta.two}}. No superiority bar was
pre-registered for PPO, and the honest reading is "protocol completed, mixed quality", not
"PPO beat the baseline everywhere."

**Misreading 3 — "more preference data always fixes retention too."** Doubling to the
50k set lifted the RM's held-out accuracy, and the same model failed the checklist and the
length guard. Accuracy and generation quality moved in opposite directions until the SFT
anchor was strengthened. The checklist probe must be run during selection, not discovered
after the held-out read.

**Misreading 4 — "GRPO improved the constraint families, so the model learned truth."**
Three families improved and the fourth (three_sentences) stayed at zero. The checker scores
constraint satisfaction, not factual truth; the result is evidence about a rule, not a
measurement of helpfulness or honesty.

**Misreading 5 — "the 12-item checklist is a formality once accuracy is high."** The 50k
J2 RM reached {{num:p3.rm.j2.acc}} on held-out pairs yet passed only
{{num:p3.rm.j2.checklist}} checklist rows and stretched the checklist to
{{num:p3.rm.j2.len}}× its baseline length. The off-distribution prompts are not drawn from
the preference distribution; they are where a high scoring model still collapses into a
story. The checklist gate in the dev sweep is what kept that failure from being discovered
only after the held-out read.

### Self-check

1. Compute the selected RM's held-out accuracy from its wins and ties, and show why counting
   an exact tie as half a win makes the arithmetic reproduce {{num:p3.rm.acc}}.
2. Which two retention numbers failed for the 50k J2 RM, and what changed in K4 that fixed
   them without lowering accuracy below the bar?
3. Why did PPO trigger its hard stop at step {{num:p3.ppo.step}}, and what did the L0 diagnostic
   rule out as the cause?
4. What did the 300-step L2 run change on the RLVR held-out families, and why is its result
   not a superiority claim?
5. A model passes the checklist on the preference test; name one thing that result does not
   guarantee about its behavior after an RL update.

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| 50k RM train / dev / held-out pairs | {{num:p3.data.train}} / {{num:p3.data.dev}} / {{num:p3.data.heldout}} | `reports/2026-12-25-pref-50k-data.md` |
| train families (shuffle / swap / wrong / truncated) | {{num:p3.data.shuffle}} / {{num:p3.data.swap}} / {{num:p3.data.wrong}} / {{num:p3.data.trunc}} | `reports/2026-12-25-pref-50k-data.md` |
| S2 mean-NLL baseline / RM bar | {{num:p3.rm.baseline}} / {{num:p3.rm.bar}} | `reports/2026-12-25-recipeK-rm.md` |
| K4 RM held-out accuracy / margin | {{num:p3.rm.acc}} / {{num:p3.rm.margin}} | `reports/2026-12-25-recipeK-rm.md` |
| K4 RM families | {{num:p3.rm.fam.shuffle}} / {{num:p3.rm.fam.swap}} / {{num:p3.rm.fam.trunc}} / {{num:p3.rm.fam.wrong}} | `reports/2026-12-25-recipeK-rm.md` |
| K4 retention pair loss / bpb | {{num:p3.rm.loss}} / {{num:p3.rm.bpb}} | `reports/2026-12-25-recipeK-rm.md` |
| K4 checklist / length ratios | {{num:p3.rm.checklist}} / {{num:p3.rm.len}}× / {{num:p3.rm.len16}}× | `reports/2026-12-25-recipeK-rm.md` |
| frozen H2 held-out / probe CV / 20k best | {{num:p3.rm.h2.held}} / {{num:p3.rm.probe.cv}} / {{num:p3.rm.f4.held}} | `reports/2026-12-25-recipeC-rm.md`, `-frozen-rm-probe.md`, `-recipeF-rm.md` |
| J2 50k accuracy / checklist / length ratio | {{num:p3.rm.j2.acc}} / {{num:p3.rm.j2.checklist}} / {{num:p3.rm.j2.len}}× | `reports/2026-12-25-recipeJ-rm.md` |
| DPO D3 implicit accuracy / pair loss / bpb | {{num:p3.dpo.acc}} / {{num:p3.dpo.loss}} / {{num:p3.dpo.bpb}} | `reports/2026-12-25-recipeB-dpo.md` |
| DPO checklist / length ratios | {{num:p3.dpo.checklist}} / {{num:p3.dpo.len.check}}× / {{num:p3.dpo.len.held}}× | `reports/2026-12-25-recipeB-dpo.md` |
| GRPO CG2 family deltas (subject/two/target/three) | {{num:p3.grpo.delta.subject}} / {{num:p3.grpo.delta.two}} / {{num:p3.grpo.delta.target}} / {{num:p3.grpo.delta.three}} | `reports/2026-12-25-recipeC-grpo.md` |
| GRPO pair loss / bpb / checklist | {{num:p3.grpo.loss}} / {{num:p3.grpo.bpb}} / 12/12 | `reports/2026-12-25-recipeC-grpo.md` |
| PPO K4 hard-stop step / loss / bpb / checklist | {{num:p3.ppo.step}} / {{num:p3.ppo.loss}} / {{num:p3.ppo.bpb}} / {{num:p3.ppo.checklist}} | `reports/2026-12-25-recipeK-ppo.md` |
| L0 Spearman(RM, pass) / Spearman(RM, length) | {{num:p3.l0.sp.pass}} / {{num:p3.l0.sp.len}} | `reports/2026-12-25-recipeL-l0.md` |
| L2 retention pair loss / bpb / checklist | {{num:p3.l2.loss}} / {{num:p3.l2.bpb}} / {{num:p3.l2.checklist}} | `runs/2026-12-26-recipeL-ppo-l2/metrics.json` |
| L2 held-out RLVR overall / S2 | {{num:p3.l2.overall}} / {{num:p3.l2.s2}} | `reports/2026-12-26-recipeL-l2.md` |
| Recipe M protocol: pair loss / bpb / wall | {{num:p3.recipeM.loss}} / {{num:p3.recipeM.bpb}} / {{num:p3.recipeM.wall}} s | `reports/2026-12-27-recipeM-ppo.md` |
| Recipe M held-out overall / S2 / delta | {{num:p3.recipeM.overall}} / {{num:p3.recipeM.s2}} / {{num:p3.recipeM.delta}} | `reports/2026-12-27-recipeM-ppo.md` |
| Recipe M family deltas / improved count | {{num:p3.recipeM.subject}} / {{num:p3.recipeM.two}} / {{num:p3.recipeM.target}} / {{num:p3.recipeM.three}}; {{num:p3.recipeM.improved}} | `reports/2026-12-27-recipeM-ppo.md` |
| E9 experiment | `experiments/E9_phase3_results.py` | Phase 3 report inputs collected in `facts/experiments/E9.md` |
