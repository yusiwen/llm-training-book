# Changelog

All notable changes to this book. Dates are the edition's own commit dates.

## Unreleased

- **Appendix I — the shape of the training data** (EN+ZH, `appendix/i-data-shapes`):
  a specimen sheet of real rows from the seed-1234 TinyLLM data build — pretraining
  `text` row, pretraining id window, SFT pair, rendered template with the scored
  boundary, preference pair with the four corruption families, RLVR prompt rows with
  `checks`, and the on-the-fly GRPO group — plus a shape comparison table, lab
  commands and chapter pointers from ch 12, 14, 26, 27, 28, 32, 35 and 40. Counts:
  9 appendices (preface, ch 0, README, SUMMARY updated).
- **Post-training pipeline chapter** — new chapter 40 (EN+ZH), figure 40-1 and
  experiment E11 (`experiments/E11_pipeline_ledger.py`, `facts/experiments/E11.md`);
  6 new recorded numbers for the RLVR split counts (504 → 510), 41 chapters and 60
  bilingual figure pairs. Chapter 39 gains a products-and-files table and RLVR
  held-out provenance. Preface, README, Appendix C, Appendix D, Appendix H and
  provenance updated.
- **Recipe M follow-up recorded** — TinyLLM v0.18.0 adds the reward-mix PPO run
  (`reward_source: mix`, `0.1*(1.0*RM+5.0*verifier)`, 300 steps). It completed
  the protocol (retention all pass) but missed the pre-registered strict quality
  bar: overall RLVR greedy 0.3225 vs S2 0.2988 (+0.0237 < +0.05), worst family
  delta -0.145, one family improved by >=0.05. Chapter 39 records the negative
  result; 12 new recorded numbers (492 → 504); preface, README, Appendix G and
  provenance updated.
- **LoRA becomes measured** — TinyLLM v0.17.0 adds the rank-8 attention adapter
  arm (`tinyllm/lora.py`, `configs/sft-c11m-100k-lora.yaml`). Chapter 30 flips
  from `kind: demo` to `kind: measured` (EN+ZH); new E10 ledger
  (`experiments/E10_lora_ledger.py`, `facts/experiments/E10.md`); 11 new recorded
  numbers (481 → 492); ten experiments (E1–E10); 16 measured / 24 demo chapters.
  The pre-registered bar was met (held-out pair loss 1.0561 ≤ 1.1496; checklist
  12/12; val bpb 0.438254 ≤ 0.440544). Preface, README, Appendix G and provenance
  are updated.
- **Phase 3 measured** — TinyLLM's preference and RL layers are built and run
  (v0.4.0–v0.16.0): new chapter 39 (EN+ZH), experiment E9, figure 39-1, 98+ new
  recorded numbers (380 → 481), 40 chapters and 59 bilingual figure pairs. The
  chapter records the RM data expansion (20k → 50k hard-family pairs, K4 RM bar met
  at 0.9840 with checklist 12/12), DPO D3 (implicit 0.9850), GRPO CG2 (three
  families improved, retention met), the gated PPO hard stop at step 149, and the
  stabilized Recipe L L2 completion (300 steps, retention all pass, mixed family
  result). Chapters 32–37 no longer claim the code is absent and point to chapter
  39 for the measurements; preface, README, Appendix G and provenance are updated.
- **Phase 2 measured** — TinyLLM's SFT layer is built and run (v0.2.0–v0.3.0): two new
  experiments (E7, E8), a new figure 38-2 (57 → 58 bilingual pairs), 108 new recorded numbers
  (272 → 380) and 17 new hand calculations (476 → 493). Chapters 20, 27, 28, 29, 31 and 38
  carry the result; 27, 29, 31 and 38 move to `kind: measured`, so no chapter is `route`
  anymore, the guard moves to a 12-item checklist (`off_distribution`, not refusal), and
  Appendix G, the preface and the README are updated to match.
- **Preface** (`src/{en,zh}/preface/`) — why the book exists, what is measured and what
  is not, the book's own contract (a printed number = record ∧ dated report ∧ gate), the
  companion TinyLLM project, and the reading lab.
- **Parts in the sidebar** — `SUMMARY.md` now carries the eight parts the README always
  named (Part 0 · Before we start … Part VII · Post-training II: preference and RL) plus the
  appendices, and lists the chapters in numeric order.
- **Mathematics** — 24 display formulas that markdown had read as emphasis (two subscript
  underscores in one formula produce `<em>` and MathJax renders nothing), a form feed that
  had eaten `\frac` in the Chinese chapter 10, and a doubled `\_` in chapter 9; guarded by
  `scripts/check-math.py`, now a step of `verify.sh`.
- **CI and GitHub Pages** — `.github/workflows/pages.yml` runs `scripts/verify.sh` on
  pushes and pull requests (with the TinyLLM sibling checked out so the number sources are
  re-verified) and publishes the built site.
- **Ten new figures** (47 → 57 bilingual pairs). The four the plan had specified and chapter
  work had not drawn yet: 05-1 and 05-2 (chapter 5 — the book's central claim, previously the
  only chapter with no figure: every position weighs the same; what would have to change),
  06-2 (loss → perplexity → bits per byte), 07-2 (tied vs untied embedding). Six more for
  beginners: 00-2 (the route through the book), 11-2 (dropout in training, none at eval),
  30-2 (LoRA as two thin matrices), 33-3 (what the clip does), 35-2 (the group advantages in
  numbers), 36-2 (one, two, three, four copies of C-11M in memory).
- **Appendix H · Index of figures** — every figure in reading order with its chapter, its
  caption word for word, and how it is drawn (G generated, S schematic); the table is
  generated by `scripts/gen_figure_index.py` from the captions and the rendered files, with
  `--check` as a new step of `verify.sh`.

## v1.0.0 — 2026-12-20

First complete edition: 39 chapters and 7 appendices in English and Chinese, plus the
facts ledger, the figure set, the six book experiments and the verification gate.

### Book

- **Parts 0–V (chapters 0–24)** — from one token to one number, training, data, the model
  internals, and the same model at 0.5M, 1M, 11M and 26M parameters across three GPUs.
  Every measured number is a `[[number]]` record in `facts/numbers.toml` with its dated
  report and the sha256 of the file it came from.
- **Part VI (chapters 25–31)** — why a base model cannot chat, the dialogue template, SFT
  data, the masked SFT loss, what a real SFT run shows, LoRA arithmetic, and evaluating
  after SFT.
- **Part VII (chapters 32–38)** — the reward model, PPO and the KL leash, DPO, GRPO and
  verifiable rewards, the post-training map, failure modes and safety, and the Phase 2
  route (chapter 38 declares `kind: route`; its figure is stamped NOT RUN).
- **Appendices A–G** — glossary (59 terms, generated from `standards/glossary.toml`),
  formula sheet and hand-calculation pages, command index, provenance table (generated
  from the facts files, drift-checked), twenty common misreadings, data and licence,
  and the ROUTE ledger.
- **Two editions** — English is the source text; the Chinese edition is an independent
  rewrite with the same claims, numbers and figures. Chapter slugs are shared, so the
  other edition is always one URL swap away.

### Figures

- Bilingual SVG pairs rendered from Python masters and label tables; every number in a
  figure is a facts value; schematics with no numeric content are stamped
  `schematic — not measured`.

### Experiments

- `experiments/E1_loss_decomposition.py` — the log-softmax / cross-entropy loss taken
  apart term by term.
- `experiments/E2_gradient_step.py` — one parameter, two AdamW steps, by hand.
- `experiments/E3_base_continuation.py` — five instruction-shaped prompts on a base model,
  with per-token probabilities (no SFT anywhere in the step).
- `experiments/E4_single_story_overfit.py` — one story memorised and the validation loss
  rising above the uniform line.
- `experiments/E5_template_render.py` — the chat template rendered through the tokenizer.
- `experiments/E6_mask_loss.py` — five targets, three of them response tokens: the same
  loss on a different window.

### Gate and tooling

- `scripts/verify.sh` — the single entry point: gate self-test, figures, number markers,
  number sources, Appendix D drift check, the gate, and both builds.
- `scripts/gate.py` — rules G1–G8 over parity, templates, word bands, figure numbers,
  figure style, glossary terms, command existence and front-block kinds, with a selftest.
- `scripts/check-numbers.py` — every number record re-checked against the report file it
  cites (sha256 where the source is a file).
- `scripts/gen_appendix_d.py` — regenerates the provenance tables and fails on any byte
  difference.
