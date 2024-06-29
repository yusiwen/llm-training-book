<!--
status: outline
kind: measured
evidence: reports/YYYY-MM-DD-*.md
-->

# NN · Chapter title in sentence case

## The question

One beginner's question, one sentence. The chapter promises exactly one answer to it.

## Intuition first

One analogy, one figure, no formula yet. Mention the figure where the reader needs it
(`Figure NN-1`), and see AUTHORING.md §4 for the `<figure>` block:

<figure>
{{#include ../../../figures/NN-1-slug.en.svg}}
</figure>

Figure NN-1 · short caption, no full stop

## The formula

At most one formula, every symbol defined, one worked numeric example. A measured number
is never typed: write `{{num:chapter.key}}` and the build expands it from `facts/`.

## Where to look in TinyLLM

File and function names. A short excerpt only if it carries meaning; never more than 15 lines.

## The lab

One command or one hand calculation, the number it should print, the report it cites.
Every printed number is a `{{num:...}}` marker, and the output block is copied verbatim
from a real run.

## Three common misreadings

**Misreading 1 — ...** The wrong mental model. The fix.

**Misreading 2 — ...**

**Misreading 3 — ...**

### Self-check

1. ...
2. ...
3. ...
