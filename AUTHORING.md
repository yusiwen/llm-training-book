# AUTHORING.md — how a chapter is written

This is the contract between the book and `scripts/gate.py`. If a rule here is worth
enforcing, it is a check in the gate; if the gate cannot check it, it is a line in
REVIEW.md instead. Read this whole file before writing a chapter.

## 1. What the book is

A beginner-first book that explains how a language model is trained, using **TinyLLM**
(`../TinyLLM`, a 260K–11M-parameter LLaMA-style model trained from scratch in Python) as
the one running example. Every measured number comes from a dated TinyLLM report or from
one of this book's own experiments. The thesis: training is one idea learned in four
bricks — conditional probability, −log p of the true token, averaging over positions, and
gradient descent — and everything else is a choice about *which tokens the average runs
over and over what data*.

The reader knows a little Python and has never trained a model. No linear algebra, no
calculus beyond "slope".

## 2. Two editions, one book

- **English leads.** `src/en/NN-slug/index.md` is written and committed first; the Chinese
  edition `src/zh/NN-slug/index.md` follows as an authored edition (not a word-for-word
  translation) with the same claim set, the same figures and the same report citations.
- Same slug directory name in both trees, same chapter number, same figure numbers.
- The Chinese edition's chapter title is a Chinese noun phrase; code, commands, file names,
  figure numbers and slugs stay in English in both editions.
- A term in Chinese prose is the **glossary's** term (`standards/glossary.toml`); the same
  term is used in figure labels.
- English and Chinese code blocks carry the same code (review check, not a gate check).

## 3. Chapter skeleton — six blocks, always in this order

| # | English heading | Chinese heading | What goes there |
|---|---|---|---|
| 1 | `## The question` | `## 问题` | one beginner's question, one sentence; the chapter answers it |
| 2 | `## Intuition first` | `## 先建立直觉` | one analogy + the chapter's figure; no formula yet |
| 3 | `## The formula` | `## 公式` | at most one formula, every symbol defined, a worked number |
| 4 | `## Where to look in TinyLLM` | `## 在 TinyLLM 里看哪里` | file and function names; ≤ 15 lines of code, only if it carries meaning |
| 5 | `## The lab` | `## 动手环节` | one command or one hand calculation, its real output, the report it cites |
| 6 | `## Common misreadings` | `## 常见误解` | the wrong mental models this page corrects and the fix, as many as the page really has (no fixed count); closes with `### Self-check` / `### 自测` and three questions |

Rules that the gate checks (G5): all six headings present, in this order; the file opens
with the front block below; word band (§6).

The preface (`src/<lang>/preface/index.md`, slug `preface`) and the appendices
(`appendix/<x-slug>/index.md`) are pages like any other for these rules: six blocks,
front block, Self-check — only the word band exempts them (§6). In `SUMMARY.md` the parts
are `# ` headings (`# Part I · From one guess to one number`, `# Appendices`), the preface
is the first entry, and every chapter and appendix appears exactly once, in order.

Front block — first lines of the file, before the H1:

```
<!--
status: draft
kind: measured
evidence: reports/2026-05-06-compare.md
-->
```

- `status` ∈ `outline`, `draft`, `review`, `done`. An `outline` may be short; `draft`,
  `review` and `done` must be inside the word band.
- `kind` ∈ `measured` (a number of this repo proves the claim), `demo` (a runnable command
  proves it, no training), `route` (nothing run here: the chapter is theory + literature,
  says so in its header line, appears in Appendix G, and prints **no** Report/experiment
  numbers — gate G4).
- `evidence` names the TinyLLM report(s) or experiment(s) the chapter leans on, or `—`.

## 4. Figures

Full rules are in `figures/README.md`. The chapter side:

```
<figure>
{{#include ../../../figures/NN-1-slug.en.svg}}
</figure>

Figure NN-1 · short caption with no full stop
```

- The include path is always `../../../figures/<file>` — the same depth from both trees.
- The caption line sits on the line right after `</figure>`; the sentence that first
  mentions `Figure NN-k` (`图 NN-k`) must be within 30 lines of the caption.
- Numbering: `Figure NN-k`, NN = chapter number, k = 1, 2, … in order of appearance.
- One figure minimum per chapter.

## 5. Numbers

**A measured number is never typed into prose.** Write a marker and let the build expand it:

```
The validation loss was {{num:era_a.a260k.val_loss.a2000}} nats per token.
```

- Markers are identical in both editions: `{{num:key}}`.
- `key` must exist in `facts/numbers.toml` (report, experiment or literature numbers) or
  in `facts/handcalc.toml` (Appendix B hand calculations). Gate G3 fails on an unknown key.
- Adding a number: add one `[[number]]` record (key, value, kind, source, sha256 when
  kind = report) or one `[[calc]]` record, then run `python3 scripts/check-numbers.py`.
- A number-looking literal in prose (three or more decimals, e.g. `0.436430`) outside a
  marker fails G3 — it is either a missing marker or a typo.
- Dates, chapter numbers, counts of words ("four bricks"), formula constants and numbers
  inside code/output blocks are not markers and are not checked.

## 6. Word band

Counted by `scripts/gate.py` on **prose only** (front block, fenced code, tables, headings,
figure includes, inline code and link targets removed):

- English: 1,800–2,800 words per chapter (calibrated on chapter 1, plan O7).
- Chinese: 3,000–4,300 汉字 per chapter.

Appendices and the preface have no band. `outline` chapters have no band either.

## 7. Citations and evidence

- Every claim that carries a number cites the report (or the paper, for `route` chapters).
- Each chapter ends with a `## Evidence used in this chapter` table: number, value, source.
- `route` chapters cite primary sources only (the list is plan §11) and say "not run in
  this repository" in their header line.
- Report paths are the same in both editions (`reports/2026-05-06-compare.md`), never
  translated.

## 8. Commands

- Every `python -m tinyllm.<module>` (or `tinyllm` CLI) in a chapter must exist in the
  sibling `../TinyLLM` checkout — gate G6.
- Output blocks are copied verbatim from a real run on the hardware the chapter names.
- No class of command that trains a model is presented as run-without-warning: a full run
  gets its wall-clock time and device in the same paragraph.

## 9. Statuses, figures and the gate: the short list

| Rule | Gate |
|---|---|
| both trees have the same chapter dirs and SUMMARY order (one pending slug allowed) | G2 |
| every number is a resolvable marker; no stray measurement literals | G3 |
| status + kind badge present; `route` chapters in Appendix G, no report/experiment numbers | G4 |
| six headings in order; word band | G5 |
| `tinyllm` commands exist in TinyLLM | G6 |
| figures exist as en/zh pairs, cited, caption and mention close | G7 |
| figure style, language of each file, numbers on figures, glossary labels | G8 |
| both editions build clean | G1 (verify.sh) |

## 10. Tone

Short sentences. Second person for the reader, first person plural only for "we compute".
No "clearly", no "simply", no "just". A failure gets its own paragraph and its number.
Never hide a step: if the arithmetic takes three lines, write the three lines.

## 11. Line breaks: English wraps, Chinese does not

CommonMark turns a single newline inside a paragraph into a space. In the English edition that is
harmless — the source wraps at ~88 columns, and a wrap sits where a space already was. In Chinese it
injects a visible space in the middle of a sentence: `数据、后` + newline + `训练` renders as
`数据、后 训练`. So in `src/zh` every paragraph, list item and figure caption is written on one
line; only `src/zh` (English keeps its wrap). `scripts/check-wrap.py --check` fails on a wrapped
Chinese paragraph, and `scripts/verify.sh` runs it.

## 12. Mathematics and the markdown escaper

mdBook renders markdown with a backslash escaper before MathJax sees the text, and the escaper eats
one backslash in front of punctuation while leaving `\x` before a letter alone. Inside `$...$` and
`$$...$$` write:

- LaTeX commands with a single backslash: `\theta`, `\frac`, `\begin{pmatrix}`;
- LaTeX punctuation escapes with **two**: `\\,` (thin space), `\\;` (medium space), `\\!`
  (negative space), `\\{` `\\}` — the escaper reduces them back to one before MathJax.
  A single backslash before any of `, ; : ! = { }` is eaten outright (`\\;` becomes a literal `;`
  in the page); `scripts/check-math.py` flags it in the source;
- a LaTeX row break in an environment with **four**: `\\\\` so MathJax receives `\\`.

Getting this wrong fails silently and only in the rendered page (a comma where a thin space should be,
a matrix printed on one line), so check a formula in the built HTML after adding one.

**Underscores are markdown, not just math.** CommonMark runs over the page before MathJax sees it, so
a formula with two subscript underscores (`\mathcal{L}_{\text{SFT}}` … `N_{\text{resp}}`) gets `<em>`
slapped into the middle of the math and renders as nothing. When a formula has more than one
underlined group, escape each subscript underscore as `\_` in the source — the escaper turns it back
into the `_` MathJax wants. Never write `\_` *inside* `\text{...}` (MathJax prints the backslash);
inside `\text{}` a plain underscore is safe, so `\text{grad_accum}` needs no escape when it is the
only one in the formula. `scripts/check-math.py` (step `math` in verify.sh) scans the built pages and
fails on `<em>` inside math, on a stray `\_`, and on control characters in the sources.
