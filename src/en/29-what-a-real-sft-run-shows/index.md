<!--
status: draft
kind: measured
evidence: reports/2026-12-23-sft-c11m.md; reports/2026-12-23-sft-c11m-lambda01.md; reports/2026-12-23-sft-c11m-100k.md; reports/2026-12-23-sft-c11m-100k-lr2e.md; reports/2026-12-23-sft-c11m-100k-e4.md; reports/2026-12-23-sft-d26m-100k-probe.md; reports/2026-12-24-sft-d26m-1b-100k.md; reports/2026-12-24-sft-d26m-2b-100k.md; reports/2026-12-24-sft-bins.md
-->

# 29 · What a real SFT run shows

## The question

You have the data (chapter 27) and the objective (chapter 28). You run the fine-tune. What will
the log look like — and which of its numbers will mislead you?

In v1.0 this was a route chapter: SFT had not been run, Figure 29-1 was a schematic and the
chapter could only list the columns a report would have to print. It has since been run — eight
SFT reports, listed at the end — so the five pieces of folklore below can now be checked against
this repository's own logs. Figure 29-1 stays a schematic of the columns; the numbers in the
tables are measured.

## Intuition first

A training log for a fine-tune has the same columns as a pretraining log (chapter 9): a loss, a
gradient norm, a learning rate, and an evaluation printed at intervals. What changes is which of
them carry information. The loss is on pairs; the gradient norm spikes whenever the pair batch
hits formatting it has not seen; the learning rate is small; and the evaluation is only meaningful
if it is on instructions the run did not train on. A log that shows these four columns and one
evaluation on training pairs tells you almost nothing about whether the fine-tune worked.

Five things show up in almost every real SFT run, and all five are about watching the right
number.

<figure>
{{#include ../../../figures/29-1-what-a-real-sft-run-looks-like.en.svg}}
</figure>

Figure 29-1 · What a real SFT run looks like — **schematic of the columns**: the SFT loss on the
pairs falls fast and flattens (overfitting the pairs is normal), while the pretraining validation
loss, re-measured on the same story split after the fine-tune, rises (forgetting)

*The SFT loss falls fast, and overfitting the pairs is normal.* With on the order of a thousand
curated pairs (LIMA, Zhou et al., 2023) or a few hundred thousand synthetic rows
(smol-smoltalk, Allal et al., 2025) the scored token count is small next to pretraining's
(chapter 27's "epochs" arithmetic), so a run of one to three epochs drives the training loss very
low — often towards where E4's toy went (chapter 11). That is not a warning sign; it is the loss
doing exactly what it is asked on data it sees repeatedly. The number that would tell you whether
the fine-tune *worked* is not this loss; it is an evaluation on prompts the model did not train on
(chapter 31). TinyLLM's first run shows it in one line: {{num:sft.r0.steps}} steps on
{{num:sft.data.pairs20k}} pairs take the training loss from {{num:sft.r0.first_loss}} to
{{num:sft.r0.final_loss}} (mean {{num:sft.r0.mean_loss}}), and the held-out pair loss stays at
{{num:sft.r0.heldout}}.

*A much smaller learning rate than pretraining.* A fine-tune is a short trip from a good point,
not a search from scratch: the weights already encode the language, and the job is to move them
enough that the response distribution changes. Large learning rates (relative to pretraining)
destroy that starting point — the same argument chapter 8 makes about a single step, now over
hundreds of steps. TinyLLM's contract keeps the choice explicit: Phase 2 adds its own config
(`configs/sft-c11m.yaml`), a new file rather than an edit to the pretraining configs. The built
recipe uses a learning rate of 1e-4 with a warmup and a cosine tail over {{num:sft.d1.steps}}
steps; doubling it to 2e-4 on the same {{num:sft.data.pairs100k}} pairs made the dev loss worse
({{num:sft.d2a.dev}} against {{num:sft.d1.dev}}), which is the same argument measured rather than
asserted.

*One to three epochs.* Compare with pretraining's epoch count: chapter 24 measured 1.69 epochs for
C-11M over the whole corpus. SFT datasets are small, so one pass is often far too little; the usual
recipe is a handful of epochs with early stopping on a held-out set — held out from pairs, not
stories. Two epochs on {{num:sft.data.pairs100k}} pairs is {{num:sft.d1.steps}} steps; four epochs
({{num:sft.d2b.steps}} steps) drove the training loss down to {{num:sft.d2b.final_loss}} while the
dev loss got worse, {{num:sft.d2b.dev}} against {{num:sft.d1.dev}} — overfitting the pairs, on
schedule.

*Forgetting, and the number that shows it.* After fine-tuning, re-measure the pretraining
validation loss (the {{num:splits.val.stories}}-story val split of chapter 6). It typically rises:
the network has spent capacity on the pair format and moved away from the story distribution. This
is "catastrophic forgetting" in the literature's words (Kirkpatrick et al., 2017) and the same
tension chapter 11's E4 showed in a single story — at scale it is a small rise on the base
distribution that the SFT loss does not see. The standard mitigations are simple and all of them
have a cost: a lower learning rate, fewer steps, a fraction of pretraining batches mixed back into
the SFT batches, or a parameter-efficient adapter instead of full fine-tuning. InstructGPT's
recipe (Ouyang et al., 2022) is the canonical description of a fine-tune stage that reports both
what it learned and what it lost. Measured: the pure fine-tune on C-11M raised story val bpb from
{{num:era_b.c11m.val_bpb}} to {{num:sft.r0.val_bpb}} (Δ_forget {{num:sft.r0.delta_forget}}); the
run that mixed a tenth of pretraining batches into the schedule paid {{num:sft.lambda1.delta_forget}}
({{num:sft.lambda1.val_bpb}}) instead, at the same held-out pair loss ({{num:sft.lambda1.heldout}}
against {{num:sft.r0.heldout}}).

*Loss values are not comparable across stages.* Chapter 28's arithmetic is enough to see why: the
pretraining loss averages over all tokens of stories, the SFT loss over response tokens only. A
report that prints "loss" without saying which objective produced it cannot be compared with
anything, including its own earlier runs. TinyLLM's D-26M 2B run is a trap of exactly this shape:
its pretraining val loss was {{num:d26m_2b.val_loss}} and its SFT loss {{num:sft.s2.heldout}} — the
smaller number is not "better", it is a different denominator with a question in the prompt.

How would you notice forgetting without a pretraining re-measure? Three ways, all of them
already in this book. The val bpb of chapter 6 is a quick proxy: score the fine-tuned checkpoint
on the {{num:splits.val.stories}}-story val split with `tinyllm/evaluate.py` and compare with the
base model's {{num:era_b.c11m.val_bpb}}. The prompt pack of chapter 1 is the qualitative check: if
`Once upon a time` continues worse than it did before the fine-tune, something was traded away.
And chapter 24's memorisation probe is the extreme control: a fine-tuned model that can no longer
reproduce a known 8-token training span has lost part of the base distribution outright. None of
the three is a substitute for the pretraining val loss, but each is a number the repository can
compute today, on any checkpoint, with code that already exists.

## The formula

Three lines make the run's bookkeeping exact. The SFT loss is chapter 28's masked mean; the
forgetting is a difference of pretraining losses measured before and after:

$$ \mathcal{L}\_{\text{SFT}}(\theta) = \frac{\sum\_p -\ln p\_\theta(x\_t \mid x\_{<t}) m\_t}{\sum\_p m\_t}, \qquad \Delta\_{\text{forget}} = L\_{\text{pre}}(\theta\_{\text{after}}) - L\_{\text{pre}}(\theta\_{\text{before}}) $$

where the sums run over the pair positions and $m_t$ is 1 on response tokens. If the batches mix
a fraction $\lambda$ of pretraining data, the step's objective is a convex combination:

$$ \mathcal{L}(\theta) = (1 - \lambda) \\, \mathcal{L}\_{\text{SFT}}(\theta) + \lambda \\, \mathcal{L}\_{\text{pre}}(\theta) $$

with $\lambda = 0$ the pure fine-tune and $\lambda = 1$ no fine-tune at all; the interesting choices
are small nonzero $\lambda$, and the trade is visible in the two evaluations: larger $\lambda$
keeps $L_{\text{pre}}$ closer to its base value and slows the SFT-side learning. Epochs are
chapter 27's sum:

$$ \text{epochs} = \frac{\text{steps} \times \text{batch} \times \text{block}}{N_{\text{scored}}} $$

Nothing in these three lines is specific to TinyLLM. The repository now fills them, and the
runs show what each column is worth:

| run | base / pairs | final train loss | dev | held-out (ppl) | reduction | val bpb (Δ) | checklist | wall |
|---|---|---|---|---|---|---|---|---|
| R0 λ=0 | C-11M / {{num:sft.data.pairs20k}} | {{num:sft.r0.final_loss}} | — | {{num:sft.r0.heldout}} ({{num:sft.r0.ppl}}) | {{num:sft.r0.reduction}}% | {{num:sft.r0.val_bpb}} ({{num:sft.r0.delta_forget}}) | {{num:sft.checklist.pass_rows}} | {{num:sft.r0.wall_s}} s |
| D1 | C-11M / {{num:sft.data.pairs100k}} | {{num:sft.d1.final_loss}} | {{num:sft.d1.dev}} | {{num:sft.d1.heldout}} ({{num:sft.d1.ppl}}) | {{num:sft.d1.reduction}}% | {{num:sft.d1.val_bpb}} ({{num:sft.d1.delta_forget}}) | {{num:sft.checklist.pass_rows}} | {{num:sft.d1.wall_s}} s |
| probe | D-26M 0.5B / {{num:sft.data.pairs100k}} | {{num:sft.probe.final_loss}} | {{num:sft.probe.dev}} | {{num:sft.probe.heldout}} (—) | {{num:sft.probe.reduction}}% | {{num:sft.probe.val_bpb}} ({{num:sft.probe.delta_forget}}) | {{num:sft.checklist.pass_rows}} | {{num:sft.probe.wall_s}} s |
| S1 | D-26M 1B / {{num:sft.data.pairs100k}} | {{num:sft.s1.final_loss}} | {{num:sft.s1.dev}} | {{num:sft.s1.heldout}} ({{num:sft.s1.ppl}}) | {{num:sft.s1.reduction}}% | {{num:sft.s1.val_bpb}} ({{num:sft.s1.delta_forget}}) | {{num:sft.checklist.pass_rows}} | {{num:sft.s1.wall_s}} s |
| S2 | D-26M 2B / {{num:sft.data.pairs100k}} | {{num:sft.s2.final_loss}} | {{num:sft.s2.dev}} | {{num:sft.s2.heldout}} ({{num:sft.s2.ppl}}) | {{num:sft.s2.reduction}}% | {{num:sft.s2.val_bpb}} ({{num:sft.s2.delta_forget}}) | {{num:sft.checklist.pass_rows}} | {{num:sft.s2.wall_s}} s |

The two dev-only sweeps behind the lr and epoch sentences above sit in the same table's footnotes:
lr 2e-4 reached a dev loss of {{num:sft.d2a.dev}} (final train {{num:sft.d2a.final_loss}},
{{num:sft.d2a.wall_s}} s), and four epochs reached {{num:sft.d2b.dev}} (final train
{{num:sft.d2b.final_loss}}, {{num:sft.d2b.steps}} steps, {{num:sft.d2b.wall_s}} s), both against
D1's {{num:sft.d1.dev}}. A defensible report prints exactly these columns — the SFT loss on pairs,
the loss on held-out pairs, the pretraining val loss before and after, the epoch count, and the
mask behind each number.

A concrete reading of the mixing weight: with $\lambda$ equal to one tenth, one batch in ten is
pretraining text and nine are pairs, so the run's pair steps shrink by the same tenth while the
base distribution keeps being refreshed. The number to watch in that run is not the SFT loss (it
will still fall) but the pretraining val loss *and* the held-out instruction evaluation together;
if the second stalls while the first stabilises, $\lambda$ is too large. That two-sided reading is
what makes the choice empirical instead of folklore, and it is the sort of thing a Phase 2 report
would settle once for TinyLLM's scale.

## Where to look in TinyLLM

The Phase 1 → Phase 2 contract in `TinyLLM-plan` PLAN §6 is the thing to read, and it is mostly a
list of what Phase 1 *kept* so that the fine-tune is purely additive: Phase 2 adds
`tinyllm/sft.py`, `scripts/build_sft_data.py` and `configs/sft-c11m.yaml`, plus tests, reports and
new commits (a v0.2.0 bump), and edits no Phase 1 code. All of it exists now: `tinyllm/sft.py`
(template split, mask, dataset, trainer, held-out evaluation, checklist runner, report writer,
CLI), the data builder with its manifest `sft` block (chapter 27), the configs `sft-c11m.yaml` /
`sft-c11m-100k.yaml` / `sft-d26m-1b-100k.yaml` / `sft-d26m-2b-100k.yaml`, the checklist
`configs/sft-checklist.yaml`, and `tests/test_sft_data.py` / `tests/test_sft_mask.py`. It relies
on the Phase 1 pieces the contract named: the byte-fallback tok2048 tokenizer (instruction text
encodes without `<unk>`, chapter 14), the reserved test rows, the archived
`runs/archive/c11m-v0.1.pt` checkpoint with `--init-from` (weights only, fresh optimizer, step 0;
`init_from_checkpoint()` checks config and tokenizer sha, chapter 27), and the masked loss with
`labels = -1` (`cross_entropy(...)`, `tests/test_model.py::test_masked_labels_ignore_index`,
chapter 28).

One correction belongs here because the previous chapter got it wrong and the contract says
otherwise: the reserved rows 5,000–9,999 are held for **Phase 2 evaluation**, not as the source of
the training pairs ("never read by any Phase 1 script, report, or tokenizer sample" is the
contract's wording; `data/manifest.json`'s `row_splits.reserved` is the machine-readable record).
Chapter 27's prose and its self-check have been corrected in this commit; the figure card now reads
"held for phase 2 evaluation". The pair set itself is derived by templating story text from the
corpus, which is why the contract also keeps the per-story `.jsonl` around.

What a run actually shows is now in the reports: each run writes a markdown report with its
header (device, dtype, torch version, config hash, manifest / tokenizer / init-checkpoint hashes,
the train-file sha256 and the template sha256) and four sections — training, dev pairs (when a dev
file is given), held-out pairs, and the story val re-check with Δ_forget — plus the 12-item
checklist table. The reports are `reports/2026-12-23-sft-c11m.md`, `-lambda01.md`, `-100k.md`,
`-100k-lr2e.md`, `-100k-e4.md`, `reports/2026-12-23-sft-d26m-100k-probe.md`,
`reports/2026-12-24-sft-d26m-1b-100k.md` and `reports/2026-12-24-sft-d26m-2b-100k.md`; the
decomposition by response position is `reports/2026-12-24-sft-bins.md`. The checkpoints and logs
stay under `runs/` (untracked); the reports and their hashes are tracked, and the determinism
claim is the one chapter 15 taught: two runs of the same config and seed agree on the final loss.

## The lab

Read a real report and check its arithmetic. No training, no network:

```
python -m tinyllm.sft --help
python3 scripts/build_sft_data.py check
../TinyLLM/.venv/bin/python experiments/E7_sft_contract.py
```

Open `reports/2026-12-23-sft-c11m-100k.md` and recompute its two headline numbers by hand:
the held-out reduction against the base ({{num:sft.base.heldout}}) and Δ_forget against its own
base val bpb; then check the report's claim that its val split is the same {{num:splits.val.stories}}
stories as pretraining's. The exercise has a second half: with the table above in front of you,
propose $\lambda$ and the epoch count for a new run, and say which of the two evaluations would
move first if $\lambda$ were too large.

## Common misreadings

**Misreading 1 — "the SFT loss is almost zero, so the model is excellent at following
instructions".** The loss is measured on the pairs the model trained on. E4 showed how fast a
small model can drive one window to nearly zero (chapter 11) without becoming better at anything
else; the four-epoch sweep measured the same thing at TinyLLM's scale — final training loss
{{num:sft.d2b.final_loss}}, dev loss {{num:sft.d2b.dev}} (worse than D1's {{num:sft.d1.dev}}). The
evidence that a fine-tune works is on pairs held out of training (chapter 31), not on its training
loss. Driving the training loss to near zero and answering a held-out instruction correctly are
two different things; only the second can serve as the verdict.

**Misreading 2 — "forgetting means the fine-tune was too long".** Forgetting is a trade-off, not
only an accident of schedule: lowering the learning rate, mixing a small $\lambda$ of pretraining
batches and spending fewer epochs all push it down at the price of a slower SFT side. The measured
pair makes it visible: a tenth of pretraining batches turned Δ_forget from {{num:sft.r0.delta_forget}}
into {{num:sft.lambda1.delta_forget}} without moving the held-out pair loss
({{num:sft.r0.heldout}} against {{num:sft.lambda1.heldout}}). A report that prints
$\Delta_{\text{forget}}$ lets a reader see the trade; one that does not has hidden it. Chapter 11's dropout is the same kind of trade: give up a little fit for a little generalisation, buy
regularisation with noise. Forgetting is a trade too, just on other sides: the base distribution
rises a little while the answer distribution moves. Neither is a bug; what the report should print
is the price of the trade.

### Self-check

1. Why does an SFT run's training loss fall so fast, and what number should be watched instead?
   Give the measured pair from R0 or the four-epoch sweep.
2. Write $\Delta_{\text{forget}}$ and name the two evaluations whose difference it is.
3. What does the mixing weight $\lambda$ trade off? What would you expect to see in both
   evaluations as it rises?
4. What are the reserved rows for, and why must the training pairs not come from them?
5. Which files does the Phase 1 → Phase 2 contract say Phase 2 adds, and which Phase 1 artifacts
   does it rely on (name at least three)? Which of those exist today, and which report shows
   their output?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| Phase 2 additions (all present) | `tinyllm/sft.py`, `scripts/build_sft_data.py`, `configs/sft-c11m.yaml`, `configs/sft-checklist.yaml`, v0.2.0/v0.3.0 | `TinyLLM-plan` PLAN §6, §14; `TinyLLM` repo |
| reserved rows (Phase 2 evaluation) | {{num:splits.reserved.stories}} | `data/manifest.json` `row_splits.reserved` |
| val split of the pretraining re-measure | {{num:splits.val.stories}} stories | `data/manifest.json`; chapter 6 |
| the base model's score before any fine-tune | val bpb {{num:era_b.c11m.val_bpb}} | `reports/2026-05-06-compare.md` |
| init point | `--init-from runs/archive/c11m-v0.1.pt` | `tinyllm/train.py`; `tinyllm/sft.py` |
| the mask | `cross_entropy(..., ignore_index=-1)` | `tinyllm/model.py`; `tinyllm/sft.py`; `tests/test_sft_mask.py` |
| first run (R0 λ=0): pairs, steps, losses | {{num:sft.data.pairs20k}} pairs; {{num:sft.r0.steps}} steps; {{num:sft.r0.first_loss}} → {{num:sft.r0.final_loss}} | `reports/2026-12-23-sft-c11m.md` |
| first run held-out, reduction, val bpb (Δ) | {{num:sft.r0.heldout}}; {{num:sft.r0.reduction}}%; {{num:sft.r0.val_bpb}} ({{num:sft.r0.delta_forget}}) | same report; `reports/2026-12-24-sft-bins.md` |
| λ=0.1 run held-out, reduction, val bpb (Δ) | {{num:sft.lambda1.heldout}}; {{num:sft.lambda1.reduction}}%; {{num:sft.lambda1.val_bpb}} ({{num:sft.lambda1.delta_forget}}) | `reports/2026-12-23-sft-c11m-lambda01.md` |
| 100k run (D1): steps, dev, held-out, reduction | {{num:sft.d1.steps}}; {{num:sft.d1.dev}}; {{num:sft.d1.heldout}}; {{num:sft.d1.reduction}}% | `reports/2026-12-23-sft-c11m-100k.md`; bins report |
| 100k run val bpb (Δ), wall | {{num:sft.d1.val_bpb}} ({{num:sft.d1.delta_forget}}); {{num:sft.d1.wall_s}} s | same report |
| dev-only sweeps: lr 2e-4 / 4 epochs | dev {{num:sft.d2a.dev}} / {{num:sft.d2b.dev}}; final train {{num:sft.d2a.final_loss}} / {{num:sft.d2b.final_loss}} | `reports/2026-12-23-sft-c11m-100k-lr2e.md`; `-e4.md` |
| D-26M probe (0.5B): held-out, dev, val bpb (Δ) | {{num:sft.probe.heldout}}; {{num:sft.probe.dev}}; {{num:sft.probe.val_bpb}} ({{num:sft.probe.delta_forget}}) | `reports/2026-12-23-sft-d26m-100k-probe.md` |
| D-26M 1B (S1): held-out, dev, val bpb (Δ) | {{num:sft.s1.heldout}}; {{num:sft.s1.dev}}; {{num:sft.s1.val_bpb}} ({{num:sft.s1.delta_forget}}) | `reports/2026-12-24-sft-d26m-1b-100k.md` |
| D-26M 2B (S2): held-out, dev, val bpb (Δ) | {{num:sft.s2.heldout}}; {{num:sft.s2.dev}}; {{num:sft.s2.val_bpb}} ({{num:sft.s2.delta_forget}}) | `reports/2026-12-24-sft-d26m-2b-100k.md` |
| checklist pass rows (every SFT report) | {{num:sft.checklist.pass_rows}} | `experiments/E7_sft_contract.py`; the reports' checklist tables |
| literature | InstructGPT (Ouyang et al. 2022); LIMA (Zhou et al. 2023); SmolLM2/smol-smoltalk (Allal et al. 2025); EWC (Kirkpatrick et al. 2017) | cited in the text |
