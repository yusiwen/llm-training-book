<!--
status: draft
kind: measured
evidence: reports/2026-12-23-sft-c11m.md; reports/2026-12-23-sft-c11m-lambda01.md; reports/2026-12-23-sft-c11m-100k.md; reports/2026-12-23-sft-c11m-100k-lr2e.md; reports/2026-12-23-sft-c11m-100k-e4.md; reports/2026-12-23-sft-d26m-100k-probe.md; reports/2026-12-24-d26m-1b.md; reports/2026-12-24-d26m-2b.md; reports/2026-12-24-sft-d26m-1b-100k.md; reports/2026-12-24-sft-d26m-2b-100k.md; reports/2026-12-24-sft-bins.md; experiments/E7_sft_contract.py; experiments/E8_d26m_ladder.py; TinyLLM-plan PLAN §6, §13, §14
-->

# 38 · TinyLLM Phase 2: what was built and measured

## The question

What did Phase 2 of TinyLLM have to add — starting from the finished C-11M checkpoint, on the
corner of the corpus that pretraining was never allowed to read — before a supervised fine-tune
in this repository could be called a measurement? And when the contract was carried out, what did
the measurement say?

In v1.0 this chapter was a route: nothing in it had been run, the three files the contract named
did not exist, and the badge in its front block said `kind: route`. They exist now, the runs
exist, and the question has an answer. The first run of the pre-registered recipe missed its
acceptance bar; a bounded campaign — seven more SFT runs (a lambda mix, a larger pair set,
two dev-only sweeps, a bigger-model probe, two full D-26M fine-tunes) — closed the gap and met
it. This chapter is the record: what Phase 2 built, what the
first run showed, how the analysis turned a miss into a plan, and what the final run measured.
The preference and RL layers were built in Phase 3 and are measured in chapter 39; this chapter is the SFT layer only.

## Intuition first

Picture the handover between two shifts in a workshop. The day shift has finished its machine,
tested it and written its report. What it leaves for the night shift is a sheet: where the
finished machine stands, which box of stock was never opened and is not to be opened tonight
either, a jig already bolted to the bench so that nobody has to build one, and a list of the tools
that must exist before any material can be cut. In v1.0 this chapter read that sheet aloud. The
night shift has now happened: the tools were built, the stock was opened for the test and not for
the work, and the log has numbers in it.

Figure 38-1 is the sheet again, with the five waypoints now stamped by what they carried. The
first is the C-11M checkpoint, loaded with `--init-from` as weights only (and, later, D-26M
checkpoints trained from scratch at 1B and 2B tokens, chapter 20). The second is the reserved
rows — rows 5,000–9,999 of the test split, untouched by Phase 1 — now materialised into a held-out
file of {{num:sft.data.heldout_pairs}} pairs ({{num:sft.data.heldout_dropped}} rows dropped for the
512-token window). The third is the templated pair: story text rendered through the chat template
of chapter 26, at template version {{num:sft.template.version}}, in a small build of
{{num:sft.data.pairs20k}} pairs and a large one of {{num:sft.data.pairs100k}}. The fourth is the
fine-tune itself, with the labels mask of chapter 28 on the prompt. The fifth is evaluation: the
story ruler of chapter 6 re-measured, the held-out pair loss, and the checklist of chapter 31.

<figure>
{{#include ../../../figures/38-1-tinyllm-phase-2-route.en.svg}}
</figure>

Figure 38-1 · Phase 2: the five waypoints — C-11M (or D-26M) checkpoint, reserved rows, templated
pairs, SFT with the labels mask, evaluation — each stamped with what the run measured; the three
files the contract named exist, and their report hashes are in Appendix D

Four expectations were written down before any run; each now has a measurement beside it. The SFT
loss falls very low, and that is the design: {{num:sft.r0.steps}} steps on
{{num:sft.data.pairs20k}} pairs took the training loss from {{num:sft.r0.first_loss}} to
{{num:sft.r0.final_loss}} while the held-out pair loss stayed at {{num:sft.r0.heldout}}. The loss
is not comparable with pretraining's because the mask changes the denominator. Something is
forgotten: C-11M's story val bpb rose from {{num:era_b.c11m.val_bpb}} to {{num:sft.r0.val_bpb}}
(Δ_forget {{num:sft.r0.delta_forget}}), and mixing a tenth of pretraining batches into the schedule
brought that down to {{num:sft.lambda1.val_bpb}} ({{num:sft.lambda1.delta_forget}}). And SFT buys
format, not knowledge: all {{num:sft.checklist.pass_rows}} checklist rows pass in every report,
while the off-distribution prompts come back as stories, because the corpus had no such forms to
imitate.

The campaign ran in a fixed order, each step decided before the next number existed. Five times
the pairs (D1) bought little; a larger learning rate and four epochs bought nothing; the larger
model at half pretraining (the probe, {{num:sft.probe.heldout}}) was worse than the smaller one
at the same pairs, which left "train the bigger model longer" as the only lever untried. D-26M 1B
(base held-out {{num:d26m_1b.base_heldout}}) landed at {{num:sft.s1.heldout}} — {{num:sft.s1.reduction}}%,
a thousandth above the line — and the decision rule written into PLAN §14 before that run said:
if the held-out loss is at most 1.03 and beats the previous base by at least 0.02, continue to
2B. It did; 2B (base {{num:d26m_2b.base_heldout}}) landed at {{num:sft.s2.heldout}}, {{num:sft.s2.reduction}}%,
and the bar was met. Every step is a report in Appendix D. Figure 38-2 plots the reductions
against the pre-registered line.

<figure>
{{#include ../../../figures/38-2-the-bar-campaign.en.svg}}
</figure>

Figure 38-2 · The bar campaign: held-out pair loss reduction (1 − L_after / L_base, each against
its own base) for the five runs that carried the line, with the pre-registered 20% bar dashed;
S2 is the only run above it

## The formula

One line, and the switch is a mask. This is chapter 28's objective written for the pairs Phase 2
built:

$$ L_{\text{SFT}}(\theta) = -\frac{1}{N}\sum_{i=1}^{N}\frac{1}{|T_i|} \sum_{t \in T_i} \log \pi_\theta\big(y_{i,t} \mid x_i, y_{i,<t}\big) $$

Read every symbol. $\theta$ is the weights being trained; $N$ is the number of pairs; $x_i$ is a
prompt and $y_i$ its target answer; $y_{i,t}$ is the answer's token at position $t$;
$\pi_\theta(y_{i,t} \mid x_i, y_{i,<t})$ is the probability the model gives that token after the
prompt and the earlier answer tokens; $T_i$ is the set of positions the loss is allowed to count.
For pretraining, $T_i$ is every position. For SFT it is the response positions only: the labels
array has $-1$ where the prompt sits, and the loss ignores any position whose label is $-1$. The
network, the cross-entropy and the optimiser do not change.

That denominator is the whole of the comparability problem, so work it on the template's own
dialogue. E7 renders `User: Hi!` / `Assistant: Hello!` through template v{{num:sft.template.version}}:
{{num:sft.mask.total}} token ids in all, {{num:sft.mask.prompt}} of them prompt (through the
`Assistant:` role pieces) and {{num:sft.mask.response}} response (the answer plus EOS). The labels
array has {{num:sft.mask.total}} entries, {{num:sft.mask.prompt}} of them $-1$; the denominator
$|T_i|$ is {{num:sft.mask.response}}, not {{num:sft.mask.total}}. Note which label sits at the
boundary: the last prompt position's *target* in a shifted loss is the first response token, so
that position is masked too (`labels[15] = -1`, `labels[16] = 316` in E7) — the detail that turns
a twelve-scored claim into an eleven-scored bug if missed. With the same response losses, a
prompt masked away would put the reported mean at {{num:sft.mask.total}}/{{num:sft.mask.response}}
of a full-window mean; the shift in the denominator is what makes an SFT loss comparable with
another SFT loss on the same mask and never with a pretraining loss over all tokens.

The acceptance line has a formula too, because it was pre-registered before the base number
existed. With $L_{\text{base}}$ the base model's held-out pair loss and $L_{\text{after}}$ the
fine-tuned model's, the bar was

$$ \text{reduction} = 1 - \frac{L_{\text{after}}}{L_{\text{base}}}, \qquad \text{bar met} \iff L_{\text{after}} \le 0.8\\, L_{\text{base}} = {{num:sft.bar.target}} $$

The base was measured after the first run: a pass of `--eval-only` with
`runs/archive/c11m-v0.1.pt` scored the same {{num:sft.data.heldout_pairs}} pairs at
{{num:sft.base.heldout}}, so the line landed at {{num:sft.bar.target}}. Because the held-out loss
is a masked mean over response tokens with the question already hinting at the story, the
starting point is far below pretraining's story val loss — the comparison is like for like only
because both sides use the same pairs and the same mask.

## Where to look in TinyLLM

Start with what the contract named, now present. Three paths exist, with the tests and reports
that pin them:

| Path | What it holds | Pinned by |
|---|---|---|
| `tinyllm/sft.py` | `turn_ids`, `make_example`, `SFTDataset`, `train_sft`, `evaluate_pairs`, `run_checklist`, `write_report`, the CLI | `tests/test_sft_mask.py`; every SFT report |
| `scripts/build_sft_data.py` | the pair builder, `--tag` variants, `--dev-pairs`, `--check` | `tests/test_sft_data.py`; manifest `sft` block; E7 |
| `configs/sft-c11m.yaml` (+ `-100k`, `sft-d26m-*-100k`, `sft-checklist.yaml`) | the fine-tune's own configs and the {{num:eval.checklist.prompts}}-item checklist | `configs/`; reports |

`tinyllm/model.py` still carries the masked loss as a named function, and `tinyllm/sft.py` passes
it the mask of chapter 28. `tinyllm/train.py`'s `init_from_checkpoint` and `--init-from` are what
`python -m tinyllm.sft --init-from` calls; the run prints `INIT_FROM <path> step=0 (weights only)`
and refuses a checkpoint whose architecture or tokenizer sha256 does not match. `tinyllm/evaluate.py`
accepts `--split` with the two choices `val` and `test` and nothing else — the held-out pair
evaluation and the checklist live in `sft.py`, not there.

`data/manifest.json` is where the data half is recorded. It still has `"schema": 1`, `row_splits`
with `reserved` at 5,000–9,999, and `reserved_rows_skipped` equal to
{{num:splits.reserved.stories}}; what v0.2 added is the `sft` block: template version
{{num:sft.template.version}} and its sha256, the builder sha256, and for the train, dev and
held-out files their sha256, pairs and scored-token counts — {{num:sft.data.pairs20k}} pairs
({{num:sft.data.scored20k}} scored tokens) in the base build, a `variants["100k"]` build of
{{num:sft.data.pairs100k}} pairs ({{num:sft.data.scored100k}} scored tokens) with
{{num:sft.data.dev_pairs}} dev pairs carved from the training rows, and the
{{num:sft.data.heldout_pairs}} held-out pairs ({{num:sft.data.heldout_scored}} scored tokens).
`scripts/build_sft_data.py check` re-hashes every file and re-reads every row number. The archive
checkpoint sits beside its `.sha256` file in the local checkout (untracked); every run's
checkpoint and log stay under `runs/` (untracked), while the reports under `reports/` and
their hashes in Appendix D are tracked. `TinyLLM-plan` PLAN §6 is the contract; §13 is the
pre-registration with the bar; §14 is the Phase 2.1 pre-registration that set the decision rule
for continuing from 1B to 2B before either run.

## The lab

Five read-only checks in the TinyLLM checkout: the files exist, the manifest carries the `sft`
block, the builder verifies its own hashes, the mask boundary on a toy turn, and the bar
arithmetic. None of them trains anything and none of them reads the reserved rows.

```bash
for f in tinyllm/sft.py scripts/build_sft_data.py configs/sft-c11m.yaml; do test -e "$f" && echo "present $f" || echo "absent $f"; done
python3 -c "import json; s=json.load(open('data/manifest.json'))['sft']; print(s['template_version'], s['train']['pairs'], s['variants']['100k']['train']['pairs'], s['heldout']['pairs'])"
python3 scripts/build_sft_data.py check
python3 -c "labels=[-1]*16+[0]*5; print(len(labels), sum(1 for x in labels if x!=-1))"
```

```text
present tinyllm/sft.py
present scripts/build_sft_data.py
present configs/sft-c11m.yaml
1 20000 100000 4812
sft manifest OK: train 20000 pairs, heldout 4812 pairs, template v1
21 5
```

Then run `../TinyLLM/.venv/bin/python experiments/E7_sft_contract.py` for the mask on the real
template, the checklist counts and the bar arithmetic, and open
`reports/2026-12-24-sft-d26m-2b-100k.md`: recompute its reduction and its Δ_forget from the
report's own numbers and check them against the line above.

## Common misreadings

**Misreading 1 — "the first run missed the bar, so SFT did not work."** The first run did what
the format side of SFT can do, and almost all of it: of its {{num:sft.r0.reduction}}% reduction,
{{num:sft.decomp.format_share_pct}} points came from the response's first sixteen tokens — the
base model's first story token alone cost {{num:sft.decomp.base_tok1}} nats, the fine-tuned one's
{{num:sft.decomp.r0_tok1}} — and only the rest came from story modelling. The bar needed another
{{num:sft.decomp.r0_gap}} nats from the story bins, and SFT-side levers stopped: five times the
pairs bought {{num:sft.decomp.d1_gain}} nats ({{num:sft.d1.heldout}}), a larger learning rate made
dev worse ({{num:sft.d2a.dev}}), four epochs overfit (train {{num:sft.d2b.final_loss}}, dev
{{num:sft.d2b.dev}}), and the larger model at half pretraining was a negative probe
({{num:sft.probe.heldout}}). The floor moved when pretraining moved: D-26M at 1B tokens
({{num:d26m_1b.val_bpb}} val bpb) brought the held-out loss to {{num:sft.s1.heldout}} —
{{num:sft.s1.reduction}}%, short of the line by a thousandth — and at 2B tokens
({{num:d26m_2b.val_bpb}}) to {{num:sft.s2.heldout}}, {{num:sft.s2.reduction}}%, which is the bar
met.

**Misreading 2 — "Phase 2 is a second pretraining run, and the reserved rows are free training
data."** Phase 2 is a fine-tune from a finished checkpoint: weights loaded, optimizer fresh, a
new config file, and no edit to any Phase 1 module. The reserved block is the opposite of training
data — it is the evaluation set the splits of chapter 13 protected, and the one-shot test of rows
0–4,999 was already spent. Pairs come from training-area stories, row 20,000 and up; the reserved
rows become the held-out file only. If a pair were derived from rows 5,000–9,999, the ruler for
this stage would be gone before the stage began.

**Misreading 3 — "when the run lands, its loss will drop below the pretraining loss, so it
worked."** A masked mean with a smaller denominator is not on the same scale. D-26M 2B's
pretraining val loss is {{num:d26m_2b.val_loss}} and its SFT held-out pair loss
{{num:sft.s2.heldout}}; the smaller number is a different objective, with a question hinting at
the story. What answers "did it work" is the held-out pair loss against a frozen base, the
pretraining val loss re-measured after the fine-tune (Δ_forget: {{num:sft.s2.delta_forget}} bpb
for S2, {{num:sft.r0.delta_forget}} for R0), and the checklist ({{num:sft.checklist.pass_rows}}).
Format is what SFT buys; knowledge it can only copy from its pairs; a fluent wrong answer is
learned as faithfully as a right one.

### Self-check

1. Name the three files the Phase 1 → Phase 2 contract added and the two Phase 1 mechanisms the
   fine-tune relies on. Which of the contract's files exist today?
2. A pair has {{num:sft.mask.total}} ids: {{num:sft.mask.prompt}} prompt, {{num:sft.mask.response}}
   response. How many labels are $-1$, what is the denominator, and by what factor at most does the
   masked mean exceed an all-position mean over the same positions?
3. Which rows are reserved, what are they used for now, and what would go wrong if pairs were
   built from them?
4. R0's held-out loss was {{num:sft.r0.heldout}}. Compute its reduction against
   {{num:sft.base.heldout}} and compare it with the pre-registered line {{num:sft.bar.target}};
   then say which part of the loss carried the gain (E7 and the bins report).
5. Between C-11M and S2, what moved the held-out loss — SFT or pretraining? Use the base held-out
   ladder ({{num:sft.base.heldout}} → {{num:d26m_1b.base_heldout}} → {{num:sft.s1.heldout}} →
   {{num:sft.s2.heldout}}) and explain why the S2 gain is {{num:sft.s2.reduction}}% against the
   C-11M base but {{num:sft.s2.own_reduction}}% against its own base.

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| the three files Phase 2 adds | `tinyllm/sft.py`, `scripts/build_sft_data.py`, `configs/sft-c11m.yaml` — all present | `tinyllm/`, `scripts/`, `configs/`; `tests/test_sft_data.py`; `tests/test_sft_mask.py` |
| start checkpoint | `runs/archive/c11m-v0.1.pt` + `.sha256`, untracked, kept for Phase 2 | `TinyLLM-plan` PLAN §6; `reports/2026-11-07-test-once.md` |
| reserved rows | rows 5,000–9,999 of the test split → {{num:sft.data.heldout_pairs}} held-out pairs ({{num:sft.data.heldout_dropped}} dropped) | `data/manifest.json` (`row_splits.reserved`, `sft.heldout`); E7 |
| template and data build | template v{{num:sft.template.version}}; {{num:sft.data.pairs20k}} / {{num:sft.data.pairs100k}} pairs; {{num:sft.data.dev_pairs}} dev pairs | `experiments/E7_sft_contract.py`; `data/manifest.json` `sft` block |
| scored tokens | {{num:sft.data.scored20k}} / {{num:sft.data.scored100k}}; held-out {{num:sft.data.heldout_scored}} | same |
| mask on the toy turn | {{num:sft.mask.prompt}} / {{num:sft.mask.response}} / {{num:sft.mask.total}} ids | `experiments/E7_sft_contract.py` |
| masked loss | `cross_entropy(logits, labels, ignore_index=-1)`; `make_example` | `tinyllm/model.py`; `tinyllm/sft.py`; PLAN §13 |
| base held-out pair loss (C-11M) | {{num:sft.base.heldout}} | `reports/2026-12-24-sft-bins.md`; `--eval-only` |
| first run R0 (λ=0): steps, train loss, held-out, reduction | {{num:sft.r0.steps}}; {{num:sft.r0.first_loss}} → {{num:sft.r0.final_loss}}; {{num:sft.r0.heldout}}; {{num:sft.r0.reduction}}% | `reports/2026-12-23-sft-c11m.md`; bins report |
| R0 val bpb (Δ), wall | {{num:sft.r0.val_bpb}} ({{num:sft.r0.delta_forget}}); {{num:sft.r0.wall_s}} s | same report |
| λ=0.1 run: held-out, reduction, val bpb (Δ) | {{num:sft.lambda1.heldout}}; {{num:sft.lambda1.reduction}}%; {{num:sft.lambda1.val_bpb}} ({{num:sft.lambda1.delta_forget}}) | `reports/2026-12-23-sft-c11m-lambda01.md` |
| position decomposition (base → R0) | format {{num:sft.decomp.base_format}} → {{num:sft.decomp.r0_format}}; story {{num:sft.decomp.base_story}} → {{num:sft.decomp.r0_story}}; gain {{num:sft.decomp.format_gain}} format + {{num:sft.decomp.story_gain}} story; share {{num:sft.decomp.format_share_pct}}% | `reports/2026-12-24-sft-bins.md`; hand calculation |
| decomposition at S2 | format {{num:sft.decomp.s2_format}}; story {{num:sft.decomp.s2_story}} | same report |
| pre-registered bar | {{num:sft.bar.target}}; R0 gap {{num:sft.decomp.r0_gap}} | hand calculation |
| 100k run D1: steps, dev, held-out, reduction | {{num:sft.d1.steps}}; {{num:sft.d1.dev}}; {{num:sft.d1.heldout}}; {{num:sft.d1.reduction}}% | `reports/2026-12-23-sft-c11m-100k.md`; bins report |
| D1 val bpb (Δ), wall | {{num:sft.d1.val_bpb}} ({{num:sft.d1.delta_forget}}); {{num:sft.d1.wall_s}} s | same report |
| dev-only sweeps: lr 2e-4 / 4 epochs | {{num:sft.d2a.dev}} / {{num:sft.d2b.dev}}; final train {{num:sft.d2a.final_loss}} / {{num:sft.d2b.final_loss}} | `reports/2026-12-23-sft-c11m-100k-lr2e.md`; `-e4.md` |
| D-26M 0.5B probe: base → after | {{num:d26m_0p5b.base_heldout}} → {{num:sft.probe.heldout}} ({{num:sft.probe.reduction}}%) | `reports/2026-12-23-sft-d26m-100k-probe.md` |
| D-26M 1B pretrain: val bpb, base held-out | {{num:d26m_1b.val_bpb}}; {{num:d26m_1b.base_heldout}} | `reports/2026-12-24-d26m-1b.md`; base-eval JSON |
| S1 (D-26M 1B + SFT): held-out, reduction, dev, val bpb (Δ) | {{num:sft.s1.heldout}}; {{num:sft.s1.reduction}}%; {{num:sft.s1.dev}}; {{num:sft.s1.val_bpb}} ({{num:sft.s1.delta_forget}}) | `reports/2026-12-24-sft-d26m-1b-100k.md`; bins report |
| D-26M 2B pretrain: val bpb, base held-out | {{num:d26m_2b.val_bpb}}; {{num:d26m_2b.base_heldout}} | `reports/2026-12-24-d26m-2b.md` |
| S2 (D-26M 2B + SFT): held-out, reduction, dev, val bpb (Δ), wall | {{num:sft.s2.heldout}}; {{num:sft.s2.reduction}}%; {{num:sft.s2.dev}}; {{num:sft.s2.val_bpb}} ({{num:sft.s2.delta_forget}}); {{num:sft.s2.wall_s}} s | `reports/2026-12-24-sft-d26m-2b-100k.md`; bins report |
| S2 against its own base | {{num:sft.s2.own_reduction}}% | hand calculation |
| checklist | {{num:eval.checklist.prompts}} items = {{num:eval.checklist.format}} + {{num:eval.checklist.instruction}} + {{num:eval.checklist.off_distribution}}; pass rows {{num:sft.checklist.pass_rows}} | `configs/sft-checklist.yaml`; E7; the reports |
| D-26M ladder (ch20) | 0.5B {{num:d26m.val_bpb}}; 1B {{num:d26m_1b.val_bpb}}; 2B {{num:d26m_2b.val_bpb}} | `reports/2026-06-20-d26m.md`; `-1b.md`; `-2b.md`; E8 |
| literature | Ouyang et al. (2022); Zhou et al. (2023) | cited in the text; no numbers quoted from them |
