<!--
status: draft
kind: measured
evidence: reports/2026-12-24-sft-d26m-2b-100k.md; reports/2026-12-25-recipeK-rm.md; reports/2026-12-25-recipeB-dpo.md; reports/2026-12-25-recipeC-grpo.md; reports/2026-12-26-recipeL-l2.md; reports/2026-12-27-sft-c11m-100k-lora.md; experiments/E11_pipeline_ledger.py; TinyLLM-plan PLAN sections 13, 15 and 16
-->

# 40 · The post-training pipeline: from data to products

## The question

If I want to reproduce TinyLLM's whole post-training run from the raw stories to the final checkpoints, what runs in what order, and what does each stage leave behind?

The previous chapters each explain one piece: the template, the mask, the SFT loss, the reward
model, PPO, DPO, GRPO, the map, the failure modes. A reader who has followed them can describe
every machine but not necessarily the factory floor. This chapter is the floor: the three data
lines, the one starting point, the four arms and their gate, the files each one writes, and the
commands that connect them. Nothing new is measured here; every number points back to the reports
and to experiment E11.

## Intuition first

Picture a small factory with three feed lines, one central station and four machines.

Two of the lines were built twice. The SFT builder first produced 20,000 pairs for the C-11M and
D-26M runs; a later pass produced 100,000 pairs from the same rules for the bar campaign and the
LoRA run. The preference builder likewise started at 20,000 pairs and grew to {{num:p3.data.train}}
when the reward model needed harder families. Growth is additive, never destructive: each build
writes a new file, the manifest keeps both blocks, and the old held-out and dev files stay
byte-identical so rounds remain comparable. The constraint prompts were built once — 4,800 training
prompts, 400 dev and 800 held-out — because the verifier, not the size, was the limit.

The feed lines are the builders. `scripts/build_sft_data.py` renders story rows into one-turn
`User: / Assistant:` pairs; `scripts/build_pref_data.py` corrupts those stories into preference
pairs; `scripts/build_rl_data.py` turns the same subjects into constraint prompts with programmatic
checks. All three are deterministic, all three record their counts and file hashes in
`data/manifest.json`, and all three respect the same row split: training rows start at 20,000, and
the reserved rows 5,000–9,999 become evaluation data — the held-out pair and prompt files — and
never a training source.

The central station is the checkpoint S2: the D-26M model after two billion pretraining tokens and a
supervised fine turn on 100,000 pairs. Every arm starts from its weights, and every preference arm
also uses a frozen copy of it as the reference it may not drift far from.

From S2 the line splits. Three machines run side by side. The reward model learns a scorer from the
preference pairs. DPO fits the same pairs straight into a policy. GRPO samples a group of answers
per constraint prompt and lets a program judge them. The fourth machine, PPO, stands behind the
reward model: it climbs that scorer's reward under a KL leash, and it only runs after the reward
model clears its own bar. LoRA is not a machine on the line; it is a side door on the SFT station,
where two small matrices are trained instead of the whole model.

The order is not a preference. SFT comes first because it is the only stage that teaches the turn
format the other arms stand on: a base model asked in the template rarely closes a turn, so a group
of samples would be all failures and every advantage would be zero. The preference layer comes
second because it needs pairs the template made comparable. The verifier layer comes third because
its reward is a program that only makes sense once the model can finish an answer at all. PPO could
in principle climb any scalar signal, which is exactly why it is gated: its reward is the learned
scorer, and a scorer that cannot pass its own held-out test would just teach the policy to imitate
its mistakes.

Every machine has two gauges. The first is its own target — accuracy, implicit accuracy, constraint
pass rate, reward. The second is shared by all of them: the retention ruler made of SFT held-out
pair loss, story val bpb, the twelve-item checklist and output length. Passing the target without
the ruler is not a pass, and a hard stop guards the PPO loop while it runs. Figure 40-1 draws the
floor.

Each arm's own target has a number frozen before the run. The reward model must reach a held-out
pairwise accuracy of {{num:p3.rm.bar}}, at least 0.05 above the strongest non-learned baseline; DPO
must clear an implicit-accuracy bar and both retention losses; GRPO must lift at least two
constraint families by {{num:p3.grpo.families}} tenths while no family drops; the gated PPO arm
carries no superiority bar at all — it only has to keep the loss below its hard-stop line
({{num:p3.ret.loss.limit}} is the retention limit, and the stop sits at 1.10 times the baseline).
The shared ruler is where they all meet: SFT held-out pair loss at most 1.05 times the S2
baseline, story val bpb at most {{num:p3.ret.bpb.limit}}, the twelve-item checklist at 12/12, and
mean response length within 1.10 times the baseline. A page that clears its own target and fails
the ruler is recorded as a bar not met — that is how the very first Phase 3 round ended.

<figure>
{{#include ../../../figures/40-1-post-training-pipeline.en.svg}}
</figure>

Figure 40-1 · TinyLLM's post-training pipeline — three data builds, one SFT start (S2), three parallel arms plus PPO behind the reward-model gate, and the shared retention ruler; schematic — measured values are in chapters 39–40 and E11

## The formula

One line says what every arm is:

$$ \theta_a = \operatorname{Fit}\big(\theta_{S2}, D_a, L_a\big) \quad \text{for } a \in \text{RM, DPO, GRPO, PPO} \qquad \text{PPO runs only if } \operatorname{Acc}_{\text{RM}} \ge \text{bar} $$

Read the symbols. $\theta_{S2}$ is the one SFT checkpoint; $D_a$ is the arm's data file (preference
pairs for RM and DPO, constraint prompts for GRPO and PPO); $L_a$ is the arm's objective
(Bradley–Terry, the DPO loss, group-normalised advantage, the clipped surrogate with a KL penalty);
$\operatorname{Acc}_{\text{RM}}$ is the reward model's held-out pairwise accuracy and the bar is its
pre-registered threshold. In words: one start, three parallel arms, one gated arm. This is also why
the arm states in memory differ: SFT keeps one copy of a C-11M-sized model, DPO two (policy and
frozen reference), GRPO three with a learned reward or two with the verifier, and PPO four —
{{num:ppo.four.mib}} MiB against the {{num:ppo.copy.mib}} MiB of one fp32 copy.

Do the arithmetic for the constraint prompts. Four families — subject, two_subjects, target_word,
three_sentences — contribute {{num:rlvr.per.train}} prompts each to training,
{{num:rlvr.per.dev}} to dev and {{num:rlvr.per.heldout}} to held-out. Multiply:
$4 \times {{num:rlvr.per.train}} = {{num:rlvr.train}}$ training prompts,
$4 \times {{num:rlvr.per.dev}} = {{num:rlvr.dev}}$ dev prompts and
$4 \times {{num:rlvr.per.heldout}} = {{num:rlvr.heldout}}$ held-out prompts. The builder derives the
three files from the three SFT files, so the held-out prompts sit on the same reserved rows as the
held-out pairs; dev is read by the grid, held-out once. The LoRA side door ends with a different
arithmetic headline: {{num:lora.c11m.params}} trainable parameters, {{num:lora.c11m.share}}% of the
base, written to a {{num:lora.run.adapter_bytes}}-byte adapter instead of a checkpoint.

The gates also leave a paper trail. Every bar is written into the plan before the code is run;
each round reads only dev to choose among candidates, reads the held-out file once for the selected
arm, and records a failure as a failure instead of moving the line. That discipline is visible in
the four arms' own histories: the reward model reached its bar only after the fifty-thousand-pair
build, whose J2 model cleared accuracy but failed the checklist; the first gated PPO run collapsed
at step {{num:p3.ppo.step}} and was stopped by the guard; the stabilized L2 run completed the
protocol with mixed family deltas; and the follow-up reward-mix run, Recipe M, missed its strict
quality bar and closed the PPO quality line. The pipeline is this sequence of records as much as
it is the five commands.

## Where to look in TinyLLM

The pipeline is five commands and a handful of files. This table is the order, not the command
index; Appendix C lists every flag.

| stage | command | data or config | product | report |
|---|---|---|---|---|
| build data | `python scripts/build_sft_data.py`, `build_pref_data.py`, `build_rl_data.py` | `data/processed/*.jsonl`, `data/manifest.json` | pairs, prompts and sha256 | phase 2/3 data blocks |
| SFT | `python -m tinyllm.sft --config configs/sft-c11m.yaml --init-from runs/archive/c11m-v0.1.pt --checklist configs/sft-checklist.yaml` | `sft_train*.jsonl` | `ckpt.pt` (S2) | `reports/2026-12-24-sft-d26m-2b-100k.md` |
| RM | `python -m tinyllm.reward --config configs/recipeK-rm-k4.yaml` | `pref_train*.jsonl` | `ckpt.pt` (reward) | `reports/2026-12-25-recipeK-rm.md` |
| DPO | `python -m tinyllm.dpo --config configs/recipeB-dpo-d3.yaml` | `pref_train.jsonl` | `ckpt.pt` | `reports/2026-12-25-recipeB-dpo.md` |
| GRPO | `python -m tinyllm.grpo --config configs/recipeC-grpo-cg2.yaml` | `rlvr_train.jsonl` | `ckpt.pt` | `reports/2026-12-25-recipeC-grpo.md` |
| PPO | `python -m tinyllm.ppo --config configs/recipeL-ppo-l2.yaml` | `rlvr_train.jsonl` + frozen RM + S2 | `ckpt.pt` + `value_head.pt` | `reports/2026-12-26-recipeL-l2.md` |
| LoRA | `python -m tinyllm.sft --config configs/sft-c11m-100k-lora.yaml` | `sft_train_100k.jsonl` | `adapter.pt` | `reports/2026-12-27-sft-c11m-100k-lora.md` |

A run writes into `runs/<date>-<name>/`: the checkpoint `ckpt.pt`, a copy of the config,
`log.jsonl`, `metrics.json` and `run.log`; PPO adds `value_head.pt`, and the LoRA run writes
`adapter.pt` in place of a checkpoint. The reports under `reports/` are what the book quotes; the
run directories are untracked. Every checkpoint is self-describing — config, config hash, step,
seed, manifest sha256 and tokenizer sha256 — and every loader builds the model from
`ckpt["config"]` and checks the tokenizer hash first. Except for the adapter, each `ckpt.pt` holds
the full weights of the model it names; the reward model's checkpoint holds a full backbone under a
{{num:rm.head.params}}-parameter scalar head and is a scorer, not a policy. The selection scripts
(`scripts/select_recipe*.py`), the checklist probe and `scripts/verify.sh` are the go/no-go
machinery around the table.

The builders are checkable without training. `scripts/build_sft_data.py`, `scripts/build_pref_data.py`
and `scripts/build_rl_data.py` each accept a check mode that re-hashes their files and re-reads
every row index, and `data/manifest.json` carries the record: the template version and sha256, a
builder sha256, the verifier sha256 for the constraint prompts, per-file counts and the row ranges.
Configs follow their arm's name — `recipeK-rm-k4.yaml`, `recipeB-dpo-d3.yaml`,
`recipeC-grpo-cg2.yaml`, `recipeL-ppo-l2.yaml` — and each side carries the evidence for its choice:
a grid report, a selection script, a probe. Because a checkpoint stores its own config hash,
tokenizer hash and manifest hash, a file that was trained under another template or another split
is refused at load time instead of quietly producing a different number.

A report is not just prose. Each one opens with the same header — device, dtype, torch, config
hash, manifest sha256, tokenizer sha256, the init checkpoint's sha256, the data file's sha256, the
template sha256 and, where used, the verifier sha256 — and each number the book prints keeps a
record that points back to that file. The `reports/` directory is therefore the pipeline's ledger of
record: a result that is not written there and hashed is not part of the book, even if a checkpoint
for it sits in `runs/`.

One real row of each data shape — pretraining text, window, SFT pair, preference pair, RLVR prompt
— is printed verbatim in Appendix I.

## The lab

Recompute the ledger from the recorded counts — no weights, no training:

```
python3 experiments/E11_pipeline_ledger.py
```

It prints:

```
Post-training pipeline ledger
rlvr: 4 families x 1,200 = 4,800 train; x 100 = 400 dev; x 200 = 800 held-out
rlvr sources: sft_train_100k -> train, sft_dev_100k -> dev, sft_heldout_100k -> held-out (reserved rows 5,000-9,999)
sft: 20,000 and 100,000 train pairs; 4,812 held-out pairs from reserved rows
pref: 20,000 -> 50,000 train pairs; dev 1,000; held-out 2,000
one S2 -> RM 0.9840 | DPO 0.9850 | GRPO +0.305 +0.650 +0.555 +0.000 | PPO L2 0.3138 vs 0.2988 | LoRA 1.0561
products: RM ckpt (scorer), DPO/GRPO/PPO ckpt (full policy), PPO value_head, LoRA adapter 605,523 bytes = 0.58 MiB
checks: 4*1200=4800, 4*100=400, 4*200=800; adapter 0.58 MiB
```

E11 asserts the three products of four families, re-derives the adapter's size in MiB and lists
which artifact each arm leaves; the numbers it reads are collected in `facts/experiments/E11.md`.
To watch the factory instead, `bash scripts/verify.sh` in TinyLLM runs lint, the test suite and a
twenty-step deterministic smoke — the same gate that guards the arms.

Try the ledger as a falsifier: change one of the four counts in your head — say, suppose only
three families existed — and the printed totals no longer match the manifest; E11's assertions
are there so that a wrong count fails loudly instead of leaking into a chapter.

## Common misreadings

**Misreading 1 — "The pipeline is a chain: SFT, then RM, then DPO, then GRPO, then PPO."** Only PPO
waits on another arm. DPO and GRPO read their own data and start from the same S2; their outcomes
are compared against their own bars, not handed to the next stage. The shape the book draws is
data → S2 → three parallel arms, with PPO hanging off the reward model.

**Misreading 2 — "Each arm's checkpoint is a small patch, and the reward model's checkpoint is just
another chat model."** Except for LoRA's adapter, every checkpoint holds the full weights and is the
model by itself; a loader needs no pretrained or SFT file beside it. The reward model's store is a
scorer — full backbone, scalar head — and PPO's store is a policy plus a separately saved value head
that inference never loads.

**Misreading 3 — "Held-out is the validation set, so I can tune on it."** Dev is carved from the
training rows for the grid; the held-out pair and prompt files come from the reserved rows
5,000–9,999, are never training data, and are read once after the grid. That separation is what
lets the selected arm's number mean something.

### Self-check

1. Which arms start from S2 directly, and which arm waits on a gate? What has to pass before it runs?
2. Name the product files of RM, DPO and PPO. Which of them need a base checkpoint at inference, and
   which needs none?
3. In the constraint-prompt data, how many prompts does each family contribute per split, and where
   does the held-out split come from?
4. What does a run leave in `runs/<date>-<name>/` besides its weights, and where does the number the
   book quotes come from?
5. A friend says "run the reward model, then DPO, then GRPO, then PPO". What is wrong with that order?

## Evidence used in this chapter

| quantity | value | source |
|---|---|---|
| SFT train pairs (20k / 100k builds) | {{num:sft.data.pairs20k}} / {{num:sft.data.pairs100k}} | E7.md |
| SFT held-out pairs | {{num:sft.data.heldout_pairs}} | E7.md |
| S2 held-out pair loss | {{num:sft.s2.heldout}} | `reports/2026-12-24-sft-d26m-2b-100k.md` |
| RLVR prompts per family (train / dev / held-out) | {{num:rlvr.per.train}} / {{num:rlvr.per.dev}} / {{num:rlvr.per.heldout}} | E11.md |
| RLVR prompts total (train / dev / held-out) | {{num:rlvr.train}} / {{num:rlvr.dev}} / {{num:rlvr.heldout}} | E11.md |
| preference pairs (50k build) / dev / held-out | {{num:p3.data.train}} / {{num:p3.data.dev}} / {{num:p3.data.heldout}} | E11.md |
| RM K4 held-out accuracy / bar | {{num:p3.rm.acc}} / {{num:p3.rm.bar}} | E9.md |
| DPO D3 implicit accuracy | {{num:p3.dpo.acc}} | E9.md |
| GRPO CG2 family deltas | {{num:p3.grpo.delta.subject}} / {{num:p3.grpo.delta.two}} / {{num:p3.grpo.delta.target}} / {{num:p3.grpo.delta.three}} | E9.md |
| PPO L2 held-out RLVR overall / S2 | {{num:p3.l2.overall}} / {{num:p3.l2.s2}} | E9.md |
| LoRA held-out pair loss / adapter bytes / trainable | {{num:lora.run.heldout}} / {{num:lora.run.adapter_bytes}} / {{num:lora.c11m.params}} | E10.md |
| one fp32 copy / PPO four copies | {{num:ppo.copy.mib}} MiB / {{num:ppo.four.mib}} MiB | chapter 33 hand calculation |
| reward-model head parameters | {{num:rm.head.params}} | chapter 32 hand calculation |
| TinyLLM post-training code | `tinyllm/{sft,reward,dpo,grpo,ppo,verify,lora}.py`, `scripts/build_*_data.py`, `configs/recipe*.yaml` | `reports/2026-12-2*`; E9–E11 |
