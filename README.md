# Learning LLM Training the Hard Way

### Training a Small Language Model from Scratch in Python

<p align="center">

[![mdBook 0.5](https://img.shields.io/badge/mdBook-0.5-informational?logo=rust&logoColor=white)](#)
[![Chapters: 39](https://img.shields.io/badge/chapters-39-lightgrey)](#)
[![Editions: English + 中文](https://img.shields.io/badge/text-English%20%2B%20%E4%B8%AD%E6%96%87-blue)](#)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-green)](LICENSE-BOOK.md)
[![Reference model](https://img.shields.io/badge/reference-TinyLLM-orange)](https://github.com/yusiwen/TinyLLM)

</p>

**中文章名：《从零训练一个小语言模型：损失、数据与后训练》**

A beginner-first book that explains **how a language model is trained**: the objective
function, the optimiser, the data, the evaluation, and what post-training changes — using
**TinyLLM**, a 260K–11M-parameter LLaMA-style model trained from scratch in Python, as the
single running example. Every measured number is a real logged run, traceable to a dated
report.

Series: *Learning LLM Inference the Hard Way* (sibling book, inference in Rust) ·
*Learning LLM Training the Hard Way* (this book, training in Python).

## Read it

The built site will live at `yusiwen.cn/llm-training-book/` (English at `/en/`, Chinese at
`/zh/`). Until the site is published, build it locally:

```
bash scripts/build.sh        # into book/en and book/zh (+ a landing page)
bash scripts/verify.sh       # the whole gate: self-test, facts, both builds
```

`scripts/md.sh` uses `mdbook` when it is on PATH and otherwise `nix develop` with the
pinned flake, so a laptop and CI take the same path. The scripts need only Python's
standard library.

## What is in here

| Path | What it is |
|---|---|
| `src/en/`, `src/zh/` | the two editions; one directory per chapter, `NN-slug/index.md` |
| `figures/` | the SVG set — masters, bilingual labels, and the rendered `.en.svg` / `.zh.svg` pairs |
| `facts/` | `numbers.toml` (every printed number and its report), `handcalc.toml`, `pending.toml`, `experiments/` |
| `experiments/` | the six book experiments (E1–E6), which import the sibling TinyLLM package |
| `standards/glossary.toml` | the glossary; Appendix A and the Chinese figure labels come from it |
| `scripts/` | `build.sh`, `verify.sh`, `gate.py` (G1–G8), number expansion and figure rendering |
| `AUTHORING.md`, `REVIEW.md` | the writing contract and the six human review checks |

## Book status

Status legend: **M** measured (number from a TinyLLM report or a book experiment) ·
**D** demo (runnable now, no training) · **R** route (not run here; literature + hand
calculation, ledgered in Appendix G).

| Part | Chapters | Kind |
|---|---|---|
| 0 Before we start | 0–2 | M · M · M |
| I From one guess to one number | 3–6 | M |
| II Training is turning knobs | 7–11 | M |
| III Data is the other half | 12–15 | M |
| IV Inside the model | 16–19 | M |
| V Same model, different sizes and devices | 20–24 | M |
| VI Post-training I: SFT | 25–31 | D · D · R · D · R · R · R |
| VII Post-training II: preference and RL | 32–38 | R (hand calculations in 32, 34) |

39 chapters, 7 appendices (A glossary · B formula sheet · C command index · D provenance
· E misreadings · F data and licence · G route ledger).

## Licence

Prose: CC BY-NC-SA 4.0 (`LICENSE-BOOK.md`). Code, scripts and experiments: Apache-2.0
(`LICENSE`). The dataset (TinyStories-gpt4-clean) stays under its own CDLA-Sharing-1.0
licence — see Appendix F. Nothing from TinyLLM is vendored; it is read as a sibling
checkout.
