# Changelog

All notable changes to this book. Dates are the edition's own commit dates.

## Unreleased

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
