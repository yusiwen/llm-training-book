<!--
status: draft
kind: demo
evidence: reports/gate-v0.1.md; reports/2026-11-07-test-once.md; reports/2026-04-25-c11m.md
-->

# Preface

## The question

Where do you start if you want to understand how a language model is trained — not call one, but see where every number comes from?

## Intuition first

Most explanations of training show you a diagram and then a number: 3.2, 0.9, a loss curve going down. The diagram is easy to nod at; the number is where the understanding should be, and usually it is not, because you cannot tell what was counted, on which text, with which tokenizer, on which card.

This book takes the other route. It trains one very small language model — a decoder with {{num:era_a.a260k.params}} parameters at the low end and {{num:era_b.c11m.params}} at the top of the main sequence — on a corpus small enough to read, and it shows the arithmetic of every step: the probability table, the loss, the gradient, the split, the tokenizer, the kernel, and what a post-training objective adds to the same loss. Nothing is quoted that you cannot recompute on a laptop in seconds, and every measured number is a line of a dated report from the companion project.

Three habits hold the whole thing up.

**One example, end to end.** The model is TinyLLM: 260K parameters, then 1M, 11M and 26M, trained in Python from tinyllm/model.py and tinyllm/train.py. Every chapter stays on that project. There is no hop from a toy example to a real model — the toy *is* the real one, scaled so that its numbers fit on a page.

**Every number is a receipt.** A printed number is not prose about a run; it is a marker resolved at build time from a table that names the report file, the file's sha256, and the device, dtype and torch version that produced it. Chapter 6 makes the case for the ruler (bits per byte) that survives a change of tokenizer; Appendix D lists where every number printed here comes from.

**What was not run says so.** Chapters come in three kinds, and each page prints its kind in the opening block. **Measured** (17 chapters): a number from a run of this project settles the claim. **Demo** (24): a command you can run now, a hand calculation, or cited literature settles it, with no training involved. **Route** (0 in this edition): a contract for an experiment not yet run, naming its artifacts and printing no report number. The gate still enforces that badge (G4), and Appendix G is the ledger of the nine chapters the plan calls R (27, 29, 30, 31, 33, 35, 36, 37, 38). Five of them — 27, 29, 30, 31 and 38 — are `measured` now: the Phase 2 SFT artifacts landed first, and chapter 30 flipped with the Phase 4 LoRA arm (v0.17.0, E10). Chapter 39 is the new `measured` record of Phase 3, covering the preference and RL layers that chapters 33, 35, 36 and 37 describe; those four keep their hand-calculation or literature badge and point to chapter 39 for the measurements. A reader can therefore read only the measured chapters, or read the lot, and always know which is which.

**What this edition contains.** Forty-one chapters in eight parts, eight appendices, 60 bilingual figure pairs, 510 recorded numbers, 493 hand calculations, and eleven experiments (E1–E11) runnable beside the companion project. Two editions: English is the source text; the Chinese edition is an independent rewrite that carries the same claims, markers and figures, and every chapter's slug is shared so one URL swap reaches the other language. The text is complete through TinyLLM v0.18.0 and the status of every page is still `draft`: the edition is finished as a book. Phase 2's SFT layer and Phase 3's preference and RL layers are both built and measured — chapter 39 records the RM, DPO, GRPO and PPO campaign, including the first PPO hard stop and the stabilized L2 completion, and chapter 30 records the rank-8 attention LoRA bar (v0.17.0), and chapter 39 records the pre-registered Recipe M follow-up whose strict quality bar was missed (v0.18.0, negative result). Chapter 40 lays the whole post-training pipeline on one page: three data builds, one SFT start, four arms behind one gate, and the file each arm leaves. The table in the README tracks that state.

## The formula

The book holds itself to one rule, and it is worth writing down as a formula because it is checked by a program:

$$ \text{a printed number} \\;=\\; \text{a record} \\;\wedge\\; \text{a dated report} \\;\wedge\\; \text{a gate that re-checks it} $$

Read $\wedge$ as "and all three". The *record* is a line in `facts/numbers.toml` (or `facts/handcalc.toml`) with a key, a value, a source and a chapter; the page prints a `{{num:<key>}}` marker, not the digits. The *report* is a markdown file under the project's `reports/`, whose header names the device, the dtype, the torch version and four hashes, and whose sha256 is stored in the record. The *gate* is `scripts/check-numbers.py`: it re-reads each cited report, re-hashes it and looks for the value, so a report edited after the fact turns the build red instead of quietly making the book wrong.

When a claim has no record, the book does not smuggle in a number. It either computes the quantity by hand and stores the arithmetic as a hand calculation, or it says *not run here* and becomes a route chapter. That is what `kind:` in the front block of each page is for, and what `scripts/gate.py` checks: a route chapter may not print a report or experiment number at all.

## Where to look in TinyLLM

The companion project is [TinyLLM](https://github.com/yusiwen/TinyLLM), v0.16.0, MIT licence: a LLaMA-style decoder written in plain PyTorch, training runs from 260K to 26M parameters, SFT and preference/RL layers (reward model, DPO, GRPO, PPO), and a dated report per run. Nothing from it is vendored into this book — the book reads it as a sibling checkout, `../TinyLLM`; E5 and E7 import code from there, and E8 needs only the standard library.

- `tinyllm/model.py` — RMSNorm, RoPE, grouped-query attention, SwiGLU, the loss; `tinyllm/train.py` — the loop, AdamW, the learning-rate schedule, checkpointing; `tinyllm/sft.py` — template split, labels mask, trainer, held-out pair evaluation, checklist runner, report writer; `tinyllm/reward.py`, `tinyllm/dpo.py`, `tinyllm/grpo.py`, `tinyllm/ppo.py`, `tinyllm/verify.py` and `tinyllm/anchor.py` — the Phase 3 reward model, preference and RL arms, constraint checker and replay anchor.
- `tinyllm/data.py`, `tinyllm/tokenizer.py` — the binary shards, the offset index, the two sentencepiece models (`tok512`, `tok2048`).
- `tinyllm/sample.py`, `tinyllm/evaluate.py` — generation and the valuation that becomes bits per byte.
- `configs/a260k.yaml`, `b1m.yaml`, `c11m.yaml`, `d26m.yaml`, `d26m-2b.yaml` and the `sft-*.yaml` set — each run is a short file; `reports/` — a dated report per run and per experiment, each with its hashes.
- `scripts/prep_corpus.py`, `scripts/make_tokenizer.py`, `scripts/export_bin.py`, `scripts/build_sft_data.py`, and the project's own `scripts/verify.sh`.
- On a clean clone beside the data manifest, the project's gate reports {{num:gate.v0_1.tests_passed}} tests passed and {{num:gate.v0_1.tests_skipped}} skipped, and a 20-step determinism smoke agreeing on a final loss of {{num:gate.v0_1.smoke_loss}} in {{num:gate.v0_1.wall_seconds}} seconds of CPU time — the numbers `reports/gate-v0.1.md` records.

The C-11M run of the main sequence ends at {{num:era_b.c11m.val_bpb}} bits per byte on the validation split and {{num:test.c11m.bpb}} on the held-out test split, scored once — chapters 6 and 13 explain both numbers and why the second one was spent only once.

## The lab

Two clones side by side and one command. From the book's checkout:

```
git clone https://github.com/yusiwen/TinyLLM ../TinyLLM
bash scripts/verify.sh
```

You should see ten steps: the gate's own self-test, the wrap check, the figures re-rendered, the number markers resolved, the number sources re-hashed, the Appendix D drift check, the figure-index check, the gate itself, both books built, the mathematics check, and the build assertions — ending in `VERIFY OK`. That is the same script CI runs before publishing the site, so a green run here is the same evidence as a green check mark there. Appendix C lists every command in the book; each is one command or one hand calculation.

If you only want the small version of this: the project's own gate is `bash scripts/verify.sh` inside the TinyLLM checkout, a CPU-only run that needs no graphics card and no downloaded data.

## Common misreadings

**Misreading 1 — "a small model is a toy, so its numbers teach nothing".** A 260K model makes the same decisions as a large one with arithmetic you can check in a sentence; that is why it is here. Where scale changes the answer — when a bigger model stops winning (chapter 20), when a model memorises its corpus (chapter 24), when a reward proxy gets gamed (chapters 32–37) — the book says which end of the scale it is talking about.

**Misreading 2 — "route chapters are unfinished".** They are finished chapters about things that have not been run; they print no report number, say so on their face, and each is ledgered in Appendix G with the evidence that would settle it. No chapter needs that badge in this edition — Phase 2 turned the four SFT chapters into measurements — but the rule is what keeps the remaining `demo` chapters honest. The honest alternative to a chapter nobody measured is a chapter that says it did not measure anything — not a paragraph of plausible numbers.

### Self-check

1. A page prints a number. Which three files or checks stand between that number and its source, and which one would fail if the report were edited afterwards?
2. Chapters 38 and 39 are marked measured now. Which files and reports did Phase 2 and Phase 3 add, and where does a reader look to see what the remaining demo chapters still lack?
3. This edition's pages are still `draft`. What kind of change moved chapters 27, 29, 31 and 38 to `measured` — an editorial edit or a run?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| A-260K / C-11M parameters | {{num:era_a.a260k.params}} / {{num:era_b.c11m.params}} | `reports/2024-05-25-a260k-baseline.md`, `reports/2026-04-25-c11m.md` |
| C-11M val bpb, test bpb | {{num:era_b.c11m.val_bpb}} / {{num:test.c11m.bpb}} | `reports/2026-04-25-c11m.md`, `reports/2026-11-07-test-once.md` |
| clean-clone gate: passed / skipped | {{num:gate.v0_1.tests_passed}} / {{num:gate.v0_1.tests_skipped}} | `reports/gate-v0.1.md` |
| smoke loss, wall time | {{num:gate.v0_1.smoke_loss}} / {{num:gate.v0_1.wall_seconds}} s | `reports/gate-v0.1.md` |
