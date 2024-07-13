# REVIEW.md — the six checks before a chapter is marked `done`

The gate (G1–G8) proves the two editions are the same book and that every number resolves.
It cannot read. A human does these six checks on the English and Chinese editions side by
side, and only then edits the front block to `status: done`.

| # | Check | What fails it |
|---|---|---|
| 1 | **Same claims** | a sentence in one edition that is not in the other, or two editions that draw different conclusions from one number |
| 2 | **Six blocks hold** | block 2 explains with a formula already; block 3 has two formulas; block 4 pastes code the reader cannot connect to a function named in the text |
| 3 | **The lab reproduces** | the printed output was not copied from a run, or the command needs something the chapter did not mention |
| 4 | **The number has a home** | a number whose report is not cited in the evidence table, or a value that changed since the report was written |
| 5 | **Figures say the thing** | a figure the caption claims but the picture does not show; a label that is not the glossary term; a caption that repeats the sentence instead of naming the picture |
| 6 | **The beginner can follow** | an undefined symbol; a step skipped between the formula and the worked example; jargon before its definition (chapter order in SUMMARY is the contract) |

After the six checks: `bash scripts/verify.sh` must be green, then commit.

A finding that needs no fix goes in `tmp/review-notes.md` (gitignored) so the next
reviewer—often yourself six months later—can see what was already doubted.
