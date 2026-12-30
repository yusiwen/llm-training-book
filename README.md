# Learning LLM Training the Hard Way

### Training a Small Language Model from Scratch in Python

<p align="center">

[![mdBook 0.5](https://img.shields.io/badge/mdBook-0.5-informational?logo=rust&logoColor=white)](#)
[![Chapters: 41](https://img.shields.io/badge/chapters-41-lightgrey)](#)
[![Editions: English + 中文](https://img.shields.io/badge/text-English%20%2B%20%E4%B8%AD%E6%96%87-blue)](#)
[![Release: v1.0](https://img.shields.io/badge/release-v1.0-blue)](#)
[![Publish the book](https://github.com/yusiwen/llm-training-book/actions/workflows/pages.yml/badge.svg)](https://github.com/yusiwen/llm-training-book/actions/workflows/pages.yml)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-green)](LICENSE-BOOK.md)
[![Reference model](https://img.shields.io/badge/reference-TinyLLM-orange)](https://github.com/yusiwen/TinyLLM)

</p>

**中文章名：《从零训练一个小语言模型：损失、数据与后训练》**

A beginner-first book that explains **how a language model is trained**: the objective
function, the optimiser, the data, the evaluation, and what post-training changes — using
**TinyLLM**, a 260K–11M-parameter LLaMA-style model trained from scratch in Python, as the
single running example. Every measured number is a real logged run, traceable to a dated
report; every claim that is *not* measured says so on the page.

Series: *Learning LLM Inference the Hard Way* (sibling book, inference in Rust) ·
*Learning LLM Training the Hard Way* (this book, training in Python).

## Read it

The built site lives at `yusiwen.cn/llm-training-book/` (English at `/en/`, Chinese at
`/zh/`). To build it locally:

```
bash scripts/build.sh        # into book/en and book/zh (+ a landing page)
bash scripts/verify.sh       # the whole gate: self-test, facts, both builds
```

`scripts/md.sh` uses `mdbook` when it is on PATH and otherwise `nix develop` with the
pinned flake, so a laptop and CI take the same path. The scripts need only Python's
standard library; the book's own experiments (E1–E11) additionally need the sibling TinyLLM
package.

CI (`.github/workflows/pages.yml`) runs the same `scripts/verify.sh` and publishes the
built site to GitHub Pages. To re-check every printed number against the report file it
cites, clone the reference implementation as a sibling checkout —
`git clone https://github.com/yusiwen/TinyLLM ../TinyLLM` — which is exactly what CI does;
without it the number-source step is skipped rather than failed.

## Reading order

There are five ways in. Pick the one that matches the hour you have.

1. **Linear, cover to cover** — the preface, then chapters 0 → 40 in order. That is the
   intended path: every chapter assumes only the ones before it, and each closes with a
   self-check.
2. **"I want to watch a loss go down in ten minutes"** — chapters 0, 1, 2, 3, 4, 8, 9.
   That chain ends with a real optimiser step on a real parameter; nothing the step needs
   is skipped.
3. **"I have trained a model; I want the part that surprises people"** — chapters 5, 12,
   13, 20, 24, then Part VI and VII (25–38).
4. **"I only care about post-training"** — chapters 5, 25, 26, 27, 28, 31, 32, 33, 34, 35, 39, 40,
   36, 37, 38. Chapter 5 is the hook the whole of Part VI is built on: the loss has no term
   for obeying.
5. **"I want the reference tables"** — Appendix B (formula sheet and hand-calculation
   pages), Appendix C (every lab command), Appendix D (the provenance of every number),
   Appendix G (the ROUTE ledger: what made the R chapters measured, and what the rest still need).

Each chapter carries a **kind** badge — M, D or R (table below). A reader who wants only
claims the repository has actually measured can read the M chapters and treat D as a
pointer; no chapter carries R in this edition, and Appendix G still ledgers the nine R
chapters with what each needed to become a measurement.

## What is in here

| Path | What it is |
|---|---|
| `src/en/`, `src/zh/` | the two editions; `preface/`, one directory per chapter (`NN-slug/index.md`) and per appendix (`appendix/x-slug/index.md`) |
| `figures/` | the SVG set — masters, bilingual labels, and the rendered `.en.svg` / `.zh.svg` pairs |
| `facts/` | `numbers.toml` (every printed number and its report), `handcalc.toml`, `pending.toml`, `experiments/` |
| `experiments/` | the eleven book experiments (E1–E11); E5 and E7 import the sibling TinyLLM package, E8–E11 are standard-library only |
| `standards/glossary.toml` | the glossary; Appendix A and the Chinese figure labels come from it |
| `scripts/` | `build.sh`, `verify.sh`, `gate.py` (G1–G8), number expansion, figure rendering, the Appendix D and Appendix H generators |
| `AUTHORING.md`, `REVIEW.md` | the writing contract and the six human review checks |

## Book status

Status legend: **M** measured (a number from a TinyLLM report or a book experiment) ·
**D** demo (a runnable toy, a hand calculation or literature — no training) · **R** route
(not run here; ledgered in Appendix G). The kind is the `kind:` line in each chapter's
front block, and `scripts/gate.py` checks it against the numbers the chapter prints.

| Part | Chapters | Kinds in chapter order |
|---|---|---|
| 0 Before we start | 0–2 | M · M · M |
| I From one guess to one number | 3–6 | M · M · D · M |
| II Training is turning knobs | 7–11 | D · D · M · D · D |
| III Data is the other half | 12–15 | D · D · D · D |
| IV Inside the model | 16–19 | D · D · D · D |
| V Same model, different sizes and devices | 20–24 | M · D · M · D · M |
| VI Post-training I: SFT | 25–31 | D · D · M · D · M · M · M |
| VII Post-training II: preference and RL | 32–40 | D · D · D · D · D · D · M · M · M |

A preface, 41 chapters in the eight parts listed above, 9 appendices (A glossary · B
formula sheet · C command index · D provenance · E misreadings · F data and licence · G
route ledger · H index of figures · I data shapes). No chapter declares `kind: route` in this edition: TinyLLM's Phase 2 SFT layer (v0.2.0–v0.3.0), Phase 3 preference/RL layer (v0.4.0–v0.16.0), Phase 4 LoRA arm (v0.17.0) and Recipe M follow-up (v0.18.0, negative quality bar) are built and measured, so chapters 27, 29, 30, 31 and 38 are `measured`, plus the new chapters 39 and 40. Appendix G still records, chapter by chapter, what the remaining demo chapters would need to become measurements.

## Licence

Prose: CC BY-NC-SA 4.0 (`LICENSE-BOOK.md`). Code, scripts and experiments: Apache-2.0
(`LICENSE`). The dataset (TinyStories-gpt4-clean) stays under its own CDLA-Sharing-1.0
licence — see Appendix F. Nothing from TinyLLM is vendored; it is read as a sibling
checkout.
