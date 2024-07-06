# Figures — the rules (§14 of the plan), in five lines

1. **One geometry, two languages.** `figures/masters/NN-k-slug.svg` (hand-drawn, with `{{slot}}`
   placeholders) or `scripts/figures/fig_NN_k.py` (generated from `facts/`) plus
   `figures/labels/NN-k-slug.toml` (`slot = { en = "…", zh = "…" }`) render to
   `figures/NN-k-slug.en.svg` and `.zh.svg` through `scripts/figures/build.py`. Never hand-edit a
   rendered file — `build.py --check` re-renders and fails on any difference.
2. **Inline only, in both editions**: a chapter pulls its own language's file with
   `{{#include ../../../figures/NN-k-slug.en.svg}}` inside `<figure>`, caption on the next line
   after `</figure>` (`Figure NN-k · …` / `图 NN-k · …`), and the sentence that mentions the figure
   within 30 lines of it.
3. **Theme-neutral**: viewBox integers, width 760, no `width`/`height`, `stroke`/`fill` only
   `none` or `currentColor` (+ `opacity`), font-size 11/12/13/14, no `<script>`, `<image>`,
   `<foreignObject>`, no hex colours.
4. **Numbers on a figure are facts**: every `<text>` number must be a `facts/numbers.toml` or
   `facts/handcalc.toml` value; ROUTE chapters draw schematics with no numbers at all.
5. **Labels are words from the glossary** (`standards/glossary.toml`): where the glossary has the
   term, the Chinese label uses its zh column, so picture and prose spell a term the same way.
