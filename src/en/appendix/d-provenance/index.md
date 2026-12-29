<!--
status: draft
kind: demo
evidence: facts/numbers.toml; facts/handcalc.toml
-->

# Appendix D · Provenance

## The question

Where does every number in this book come from, and how can a reader check that a printed value
still matches the file it claims to come from?

Every number in the book is recorded once in a facts file before it is used. Chapters refer to
it with a `num:` marker naming the key; the build expands the marker to the recorded string, so
the two editions and every repetition of the same quantity cannot disagree. This appendix is the complete
ledger of those records, generated from `facts/numbers.toml` and `facts/handcalc.toml`. It is not
a selection of interesting values and it is not typed by hand: a script reads the facts files and
prints every row, and the gate refuses a page whose table differs by even one byte from a fresh
generation. The result is a receipt book the reader can use to trace a value back to a dated file
in the TinyLLM repository, an experiment page in this repository, a paper, or a pencil
calculation in Appendix B.

## Intuition first

Picture a parcels depot where every box that leaves the counter gets a shipping label. The label
carries five things: a name for the box, its contents, which of four classes it belongs to, the
address it came from, and a short fingerprint of the manifest at that address. The depot does not
trust the worker to remember what was in the box. It prints the label from the ledger, and a
second clerk re-weighs the ledger against the shelves before the door opens. If someone edits a
label by hand, the door stays shut.

That is the shape of this appendix. Each number is a box. Its key is the name the chapters call
it by; its value is what the page prints, character for character; its kind says which class of
evidence produced it; its source names where the value was read; and its fingerprint — a short
form of a SHA-256 digest — says which bytes of that source were read. The four classes are
separate drawers in the depot:

- **report** numbers come from a file in the sibling TinyLLM checkout: a dated report under
  `reports/`, a config, or a note under `docs/`. The path is relative to that checkout and the
  digest is of that file.
- **experiment** numbers come from a page under `facts/experiments/`, which records a run of one
  of this book's own six experiment scripts (E1–E6) or a figure experiment such as the token
  counts of chapter 2.
- **literature** numbers are quoted from a named paper or dataset card. Nothing in either
  repository can re-hash a paper, so these rows have no digest; their check is the chapter's
  citation block and a human reader.
- **handcalc** rows are the worked arithmetic of Appendix B, recorded in `facts/handcalc.toml`.
  They are pencil values, not measurements, and carry no digest either.

Rows are grouped by chapter because the chapter is where a number carries an argument. A reader
who wants to audit chapter 20's C-11M comparison finds every value that chapter uses in one place,
with the sequence of reports behind it. Read a row across: key, value, kind, source, digest. If
the value is also shown in a figure, the figure's label is checked against the same facts file by
gate rule G8; if it appears in prose, G3 insists it is a marker. Nothing in the book is allowed to
be the only place a decimal lives.

## The formula

One provenance row is the five-tuple

$$
\mathrm{row} = (k,\\; v,\\; \kappa,\\; s,\\; h_{12})
$$

where $k$ is the key (the string after `num:` in a marker), $v$ is the value recorded in the facts
file exactly as printed, $\kappa \in \{\text{report}, \text{experiment}, \text{literature},
\text{handcalc}\}$ is the kind, $s$ is the source string, and $h_{12}$ is the first 12 hexadecimal
digits of the recorded SHA-256 digest when the kind is report; for the other three kinds the
cell holds an em dash. The full 64-digit digest lives in `facts/numbers.toml`, not on this page:
12 digits are enough to compare by eye, while `scripts/check-numbers.py` compares all 64.

Take one row. A-260K's validation loss on the baseline report is
{{num:era_a.a260k.val_loss}} nats per token. Its record has key `era_a.a260k.val_loss`, value
`1.683051`, kind `report`, source `reports/2024-05-25-a260k-baseline.md`, and a digest beginning
`bb3ab2839f29`; the table below shows that row under the report section's chapter 0 group. Look
the key up in `facts/numbers.toml` and the same five fields are there, with the whole digest.
If you change a character in that report, `check-numbers.py` re-hashes the file and fails; if you
change the value in the facts file without regenerating this page, the gate's byte comparison
fails. A hand-calculated row works the same way without a hash: the toy table's loss before one
step is {{num:toy4.loss_before}} nats, key `toy4.loss_before`, source `facts/handcalc.toml`, and
`check-numbers.py` requires the value to match the `[[calc]]` record with the same key. A
literature row may hold a non-arithmetic string: the LIMA arXiv identifier is stored as
`2305.11206` in a value cell and is a quotation, not a measurement.

Why keep a digest at all? The key and value say what the book claims; the source and digest say
which bytes of which file the claim was taken from. A report can be edited later — a typo fixed,
a table reordered — and the digest is how this book notices that the evidence behind a printed
number is no longer the evidence the number was recorded against. It does not say the experiment
was designed well, that the loss generalises, or that the file is the latest one. It pins
provenance, which is one specific and checkable thing.

## Where to look in TinyLLM

The ledger lives on the book side; the evidence it points at lives mostly on the TinyLLM side.
Six files carry the chain.

| Path | What it holds | Who checks it |
|---|---|---|
| `facts/numbers.toml` | `[[number]]` records: key, value, kind, source, sha256, chapter, optional note | `check-numbers.py`; gate G3 |
| `facts/handcalc.toml` | `[[calc]]` records: key, value, chapter, note | `check-numbers.py`; gate G3 |
| `facts/experiments/` | the book's experiment pages E1–E6 and figure experiments | `check-numbers.py` for experiment rows |
| `scripts/check-numbers.py` | re-hashes report sources, finds each value in them, checks experiment and handcalc rows | `verify.sh` step "number sources" |
| `scripts/gen_appendix_d.py` | generates this page's tables from both facts files | `verify.sh` step "appendix d" |
| `../TinyLLM/reports/`, `configs/`, `docs/` | the source files named in report rows | hashed by `check-numbers.py` |

The report rows are named "report" because the class began with the dated reports, but the
source column shows that the class also covers `configs/a260k.yaml` and notes such as
`docs/data-notes.md`. The rule is not "the file lives under reports/"; the rule is "the file lives
in the TinyLLM checkout, its bytes are hashed, and the recorded value appears in its text".
`docs/data-migration.md` is a report-kind source for the same reason a dated report is: it is a
dated artefact of the measured project that pins a value. Chapter 15 explains the project's own
gate, including how config hashes and report headers work; this appendix is the index across all
of that project's surfaces rather than a second explanation of any one of them.

On the book side, `scripts/check-numbers.py` checks report rows only when the sibling `../TinyLLM`
is present. In a rehearsal clone without the sibling the step still validates every record's
shape, experiment page and hand-calc match, and prints a note that report sources were not
re-hashed; `verify.sh` passes `--allow-missing-sibling` automatically in that case. The appendix D
check has no such dependency: it reads only the two facts files and the two pages, so it runs in
any clone with a bare `python3`.

## The lab

Two commands are enough to read the ledger and to prove the page has not drifted from it. Run
them from the book repository root. The first prints the counts:

```
python3 scripts/gen_appendix_d.py --stats
```

Its output on the current facts files:

```
appendix D: 747 rows — 233 report, 32 experiment, 6 literature, 476 handcalc
chapters: 36 (ch0–37)
sources: 23 report, 4 experiment, 6 literature
```

The first line is the whole ledger by kind. The second counts the chapters that contribute at
least one row: 36 of the 38 numbered chapters; chapters 29 and 36 are schematic literature
chapters with no facts records. The third counts distinct sources per class — 23 files in the
TinyLLM checkout for the report rows, 4 experiment pages, 6 cited works.

The second command is the drift check that `verify.sh` runs as one step before the gate:

```
python3 scripts/gen_appendix_d.py --check
```

On a complete checkout it prints:

```
appendix D: en table matches facts
appendix D: zh table matches facts
```

It regenerates each edition's block in memory and compares it byte-for-byte with the block
between the `<!-- BEGIN GENERATED: provenance -->` and `<!-- END GENERATED: provenance -->`
markers on the page. Any difference — a changed value, a reordered row, a missing chapter, a
stray space — prints a unified diff and exits non-zero. The two editions carry the same rows in
the same order; only the section labels and column headers are translated. To change the tables
you change the facts file and run `python3 scripts/gen_appendix_d.py --lang en --write`, then the
same for `--lang zh`; you never edit a cell by hand. Before the Chinese page exists, `--check`
prints a pending line for it and checks the English page alone.

The generated tables follow.

<!-- BEGIN GENERATED: provenance -->

### Report numbers — 346 rows

#### Chapter 0 — 12 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `era_a.a260k.iters` | `100,000` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.a260k.params` | `260,032` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.a260k.train_tokens` | `6,553,600,000` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.a260k.val_loss` | `1.683051` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.a260k.val_ppl` | `5.38195` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.gate.smoke_loss` | `4.853927` | report | `reports/2024-06-22-gate.md` | `674b47e213b7` |
| `era_a.gate.tests` | `48` | report | `reports/2024-06-22-gate.md` | `674b47e213b7` |
| `era_a.gate.wall_seconds` | `9.6` | report | `reports/2024-06-22-gate.md` | `674b47e213b7` |
| `era_a.tok512.tokens_per_byte` | `0.369689` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.tok512.vocab` | `512` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.val.bytes` | `19,092,678` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.val.tokens` | `7,058,360` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |

#### Chapter 1 — 4 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `c11m.samples.max_new_tokens` | `128` | report | `reports/2026-07-25-samples.md` | `70f79d9fd31d` |
| `c11m.samples.seed_base` | `1234` | report | `reports/2026-07-25-samples.md` | `70f79d9fd31d` |
| `c11m.samples.temperature` | `1.0` | report | `reports/2026-07-25-samples.md` | `70f79d9fd31d` |
| `c11m.samples.top_p` | `0.9` | report | `reports/2026-07-25-samples.md` | `70f79d9fd31d` |

#### Chapter 2 — 4 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `era_b.tok2048.byte_pieces` | `256` | report | `docs/data-migration.md` | `489fe51dea6e` |
| `era_b.tok2048.merges` | `1,789` | report | `docs/data-migration.md` | `489fe51dea6e` |
| `tokenizer.tok2048.vocab` | `2048` | report | `docs/tokenizer.md` | `bdbb233c2ec2` |
| `tokenizer.tok512.vocab` | `512` | report | `docs/tokenizer.md` | `bdbb233c2ec2` |

#### Chapter 6 — 12 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `cmp.a260k.bin1` | `1.417893` | report | `reports/2026-04-18-a260k-gpt4clean.md` | `f65a70055933` |
| `cmp.a260k.bin2` | `1.588661` | report | `reports/2026-04-18-a260k-gpt4clean.md` | `f65a70055933` |
| `cmp.a260k.bin3` | `1.757544` | report | `reports/2026-04-18-a260k-gpt4clean.md` | `f65a70055933` |
| `cmp.a260k.targets` | `2,851,445` | report | `reports/2026-04-18-a260k-gpt4clean.md` | `f65a70055933` |
| `cmp.a260k.val_loss` | `1.574107` | report | `reports/2026-05-06-compare.md` | `4a10410595b4` |
| `cmp.a260k.val_ppl` | `4.826432` | report | `reports/2026-05-06-compare.md` | `4a10410595b4` |
| `cmp.a260k.windows` | `10,610` | report | `reports/2026-05-06-compare.md` | `4a10410595b4` |
| `cmp.c11m.targets` | `2,174,207` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `cmp.c11m.tokens` | `2,184,469` | report | `reports/2026-05-06-compare.md` | `4a10410595b4` |
| `cmp.c11m.windows` | `10,262` | report | `reports/2026-05-06-compare.md` | `4a10410595b4` |
| `cmp.delta_bpb` | `0.372549` | report | `reports/2026-05-06-compare.md` | `4a10410595b4` |
| `cmp.factor` | `1.85` | report | `reports/2026-05-06-compare.md` | `4a10410595b4` |

#### Chapter 8 — 3 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `era_a.a260k.grad_clip` | `1.0` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.lr` | `1.0e-3` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.warmup_iters` | `1000` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |

#### Chapter 9 — 12 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `era_a.a260k.batch_size` | `128` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.beta1` | `0.9` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.beta2` | `0.99` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.block_size` | `512` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.eval_interval` | `5000` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.log_interval` | `50` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.min_lr_ratio` | `0.1` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.ms_per_iter` | `106.55` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.a260k.seed` | `1234` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |
| `era_a.a260k.tok_per_s` | `615,081` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.a260k.wall` | `2 h 57 min 34 s` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.a260k.weight_decay` | `0.01` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |

#### Chapter 10 — 13 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `exp.lr_sweep.bpb_1e3` | `1.079104` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.bpb_3e4` | `1.356518` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.delta_bpb` | `0.277` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.eval_interval` | `500` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.loss_1e3` | `2.023260` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.loss_3e4` | `2.543396` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.ppl_1e3` | `7.5629` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.ppl_3e4` | `12.7228` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.seed` | `1234` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.steps` | `3,000` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.train_1e3` | `2.080755` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.train_3e4` | `2.592699` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |
| `exp.lr_sweep.warmup` | `100` | report | `reports/2025-02-08-lr-sweep.md` | `ed7f2dc5ef40` |

#### Chapter 12 — 21 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `data.corpus.bytes` | `672825299` | report | `data/manifest.json` | `613d0e42c624` |
| `notes.leak.dropped` | `6,601` | report | `docs/data-notes.md` | `3eb238330d3f` |
| `notes.probe.max_run` | `35` | report | `docs/data-notes.md` | `3eb238330d3f` |
| `notes.probe.min_run` | `12` | report | `docs/data-notes.md` | `3eb238330d3f` |
| `notes.probe.samples` | `6` | report | `docs/data-notes.md` | `3eb238330d3f` |
| `notes.train.stories` | `2,112,888` | report | `docs/data-notes.md` | `3eb238330d3f` |
| `notes.val.stories` | `21,990` | report | `docs/data-notes.md` | `3eb238330d3f` |
| `splits.reserved.stories` | `5,000` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.test.bytes` | `4,041,951` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.test.stories` | `5,000` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.test.tokens` | `1,443,529` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.test.tpb` | `0.357137` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.total.rows` | `2,732,634` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.train.bytes` | `2,177,189,749` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.train.stories` | `2,712,634` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.train.tokens` | `776,287,417` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.train.tpb` | `0.356555` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.val.bytes` | `8,034,331` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.val.stories` | `10,000` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.val.tokens` | `2,862,055` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.val.tpb` | `0.356228` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |

#### Chapter 13 — 15 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `splits.reserved.end` | `9,999` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.reserved.start` | `5,000` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.test.end` | `4,999` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.train.end` | `2,732,633` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.train.start` | `20,000` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.val.end` | `19,999` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `splits.val.start` | `10,000` | report | `reports/2026-03-21-splits.md` | `538a338d82e4` |
| `test.a260k.loss` | `1.582209` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.a260k.ppl` | `4.865694` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.a260k.scored_targets` | `1,438,197` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.a260k.windows` | `5,332` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.c11m.ppl` | `3.070913` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.c11m.scored_targets` | `1,094,958` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.c11m.tokens` | `1,100,097` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.c11m.windows` | `5,139` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |

#### Chapter 15 — 5 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `gate.clean_clone.manifest_files` | `22` | report | `reports/2026-10-17-gate.md` | `cfa787aa405f` |
| `gate.v0_1.smoke_loss` | `4.853927` | report | `reports/gate-v0.1.md` | `1223d580ee0c` |
| `gate.v0_1.tests_passed` | `62` | report | `reports/gate-v0.1.md` | `1223d580ee0c` |
| `gate.v0_1.tests_skipped` | `4` | report | `reports/gate-v0.1.md` | `1223d580ee0c` |
| `gate.v0_1.wall_seconds` | `9.34` | report | `reports/gate-v0.1.md` | `1223d580ee0c` |

#### Chapter 16 — 1 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `era_a.a260k.dropout` | `0.05` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |

#### Chapter 17 — 1 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `era_a.a260k.rope_theta` | `10000.0` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |

#### Chapter 18 — 1 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `era_a.a260k.rmsnorm_eps` | `1.0e-6` | report | `configs/a260k.yaml` | `f0c33cdb6da1` |

#### Chapter 19 — 7 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `era_b.a260k_clean.val_bpb` | `0.808979` | report | `reports/2026-04-18-a260k-gpt4clean.md` | `f65a70055933` |
| `era_b.c11m.ckpt_mb` | `131` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `era_b.c11m.params` | `11,408,256` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `era_b.c11m.tokens_per_byte` | `0.271892` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `era_b.c11m.val_bpb` | `0.436430` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `era_b.c11m.val_loss` | `1.112613` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `era_b.c11m.val_ppl` | `3.042297` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |

#### Chapter 20 — 40 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `cmp.c11m.bin1` | `1.077903` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `cmp.c11m.bin2` | `1.122389` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `cmp.c11m.bin3` | `1.166630` | report | `reports/2026-04-25-c11m.md` | `13dbaea99e29` |
| `d26m.bin1` | `1.081654` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.bin2` | `1.132562` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.bin3` | `1.187084` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.ckpt_mb` | `298` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.final_loss` | `1.111429` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.ms_iter` | `217.6` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.params` | `25,960,960` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.peak_gb` | `5.647` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.steps` | `15250` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.tflops` | `23.444` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.tok_s` | `150,509` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.tokens` | `499,712,000` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.val_bpb` | `0.439991` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.val_loss` | `1.121691` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.val_ppl` | `3.070040` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m.wall_inloop_s` | `3,320.14` | report | `reports/2026-06-20-d26m.md` | `211f51d1a986` |
| `d26m_0p5b.base_heldout` | `1.227991` | report | `reports/2026-12-23-sft-d26m-100k-probe.md` | `73c5850fe479` |
| `d26m_1b.base_heldout` | `1.160908` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.final_loss` | `0.961533` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.steps` | `30,500` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.tok_s` | `151,737` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.tokens` | `999,424,000` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.val_bpb` | `0.409138` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.val_loss` | `1.043035` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.val_ppl` | `2.837817` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.wall_h` | `1.83` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_1b.wall_s` | `6586.5` | report | `reports/2026-12-24-d26m-1b.md` | `c92264e373e7` |
| `d26m_2b.base_heldout` | `1.118457` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.final_loss` | `0.950300` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.steps` | `61,000` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.tok_s` | `152,663` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.tokens` | `1,998,848,000` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.val_bpb` | `0.385990` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.val_loss` | `0.984023` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.val_ppl` | `2.675197` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.wall_h` | `3.64` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |
| `d26m_2b.wall_s` | `13093.2` | report | `reports/2026-12-24-d26m-2b.md` | `5a5bd4c16d68` |

#### Chapter 21 — 30 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `dev.2080ti.ms_iter` | `63.57` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.2080ti.tok_s` | `1,030,938` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.2080ti.val_loss` | `1.683172` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.2080ti.val_ppl` | `5.382603` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.a2000.ms_iter` | `105.97` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.delta.bpb_2080` | `0.000065` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.delta.bpb_gb10` | `0.001226` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.delta.loss_2080` | `0.000121` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.delta.loss_gb10` | `0.002298` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.delta.ppl_2080` | `0.000652` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.factor.2080_vs_a2000` | `1.68` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.factor.gb10_vs_2080ti` | `1.49` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.factor.gb10_vs_a2000` | `1.13` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.gb10.ckpt_mb` | `3.1` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.gb10.ms_iter` | `94.56` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.gb10.peak_gb` | `1.610` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.gb10.smoke_loss` | `4.854008` | report | `reports/2025-10-18-gb10-smoke.md` | `766e1e714571` |
| `dev.gb10.tok_s` | `692,512` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.gb10.val_bpb` | `0.898879` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.gb10.val_loss` | `1.685349` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.gb10.val_ppl` | `5.394334` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.gb10.wall_inloop_s` | `9,463.52` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.rel_2080_pct` | `0.007` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `dev.rel_gb10_pct` | `0.1` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `dev.tokens_per_iter` | `65,536` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `era_a.a260k.val_bpb.2080ti` | `0.897718` | report | `reports/2024-07-20-a260k-2080ti.md` | `d483099b9e18` |
| `era_a.a260k.val_bpb.a2000` | `0.897654` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.gate.bpb_target` | `0.70` | report | `reports/2025-11-08-a260k-gb10.md` | `794fabef7087` |
| `era_a.val.targets` | `7,034,420` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |
| `era_a.val.windows` | `23,940` | report | `reports/2024-05-25-a260k-baseline.md` | `bb3ab2839f29` |

#### Chapter 22 — 43 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `compile.a260k.compiled_ms` | `52.78` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.a260k.compiled_tok_s` | `1,241,726` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.a260k.eager_ms` | `92.94` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.a260k.eager_tok_s` | `705,172` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.a260k.peak_compiled_gb` | `0.998` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.a260k.peak_eager_gb` | `1.610` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.a260k.speedup` | `1.76` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.a260k.total_compiled_s` | `25.67` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.a260k.total_eager_s` | `19.07` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.compiled_ms` | `41.96` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.compiled_tok_s` | `780,961` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.eager_ms` | `94.79` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.eager_tok_s` | `345,686` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.peak_compiled_gb` | `1.339` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.peak_eager_gb` | `2.231` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.speedup` | `2.26` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.total_compiled_s` | `21.02` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.b1m.total_eager_s` | `19.48` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.compiled_ms` | `114.44` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.compiled_tok_s` | `286,333` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.eager_ms` | `275.32` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.eager_tok_s` | `119,018` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.peak_compiled_gb` | `3.339` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.peak_eager_gb` | `5.277` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.speedup` | `2.41` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.total_compiled_s` | `32.86` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.c11m.total_eager_s` | `55.63` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.compiled_ms` | `206.40` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.compiled_tok_s` | `158,758` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.eager_ms` | `479.97` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.eager_tok_s` | `68,271` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.peak_compiled_gb` | `5.647` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.peak_eager_gb` | `8.734` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.speedup` | `2.33` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.total_compiled_s` | `53.44` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `compile.d26m.total_eager_s` | `96.58` | report | `reports/2026-05-24-compile.md` | `30fe0cbf19b9` |
| `tput2080.elapsed_s` | `30.90` | report | `reports/2025-07-15-throughput-2080ti.md` | `d345a13f7fbd` |
| `tput2080.final_loss` | `6.238877` | report | `reports/2025-07-15-throughput-2080ti.md` | `d345a13f7fbd` |
| `tput2080.ms_iter` | `61.8` | report | `reports/2025-07-15-throughput-2080ti.md` | `d345a13f7fbd` |
| `tput2080.peak_gb` | `1.675` | report | `reports/2025-07-15-throughput-2080ti.md` | `d345a13f7fbd` |
| `tput2080.steps` | `500` | report | `reports/2025-07-15-throughput-2080ti.md` | `d345a13f7fbd` |
| `tput2080.tflops` | `1.6545` | report | `reports/2025-07-15-throughput-2080ti.md` | `d345a13f7fbd` |
| `tput2080.tok_s` | `1,060,460` | report | `reports/2025-07-15-throughput-2080ti.md` | `d345a13f7fbd` |

#### Chapter 24 — 26 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `probe.a260k.matched` | `6` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.max` | `35` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.mean` | `20.33` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.min` | `12` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.n` | `8` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.p1` | `35` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.p2` | `22` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.p3` | `22` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.p4` | `15` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.p5` | `16` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.p6` | `12` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.samples` | `6` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.a260k.train_tokens` | `698,220,094` | report | `reports/2024-06-08-samples.md` | `b2eb4c1ef903` |
| `probe.c11m.matched` | `6` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.max` | `34` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.max_new` | `128` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.mean` | `28.17` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.n` | `8` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.p1` | `32` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.p2` | `33` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.p3` | `25` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.p4` | `23` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.p5` | `22` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.p6` | `34` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.samples` | `6` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |
| `probe.c11m.train_tokens` | `592,119,157` | report | `reports/2026-06-13-probe.md` | `5eb9966740c5` |

#### Chapter 29 — 55 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `sft.base.heldout` | `1.246891` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.d1.delta_forget` | `+0.004114` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.dev` | `1.0286` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.final_loss` | `1.0509` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.first_loss` | `1.2374` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.heldout` | `1.052300` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.d1.mean_loss` | `1.0294` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.ppl` | `2.86` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.reduction` | `15.6` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.steps` | `3124` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.val_bpb` | `0.440544` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.val_loss` | `1.1231` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d1.wall_s` | `1431.3` | report | `reports/2026-12-23-sft-c11m-100k.md` | `08510eb048d6` |
| `sft.d2a.dev` | `1.0379` | report | `reports/2026-12-23-sft-c11m-100k-lr2e.md` | `ca4bd3dc563b` |
| `sft.d2a.final_loss` | `1.0424` | report | `reports/2026-12-23-sft-c11m-100k-lr2e.md` | `ca4bd3dc563b` |
| `sft.d2a.mean_loss` | `1.0391` | report | `reports/2026-12-23-sft-c11m-100k-lr2e.md` | `ca4bd3dc563b` |
| `sft.d2a.wall_s` | `1434.9` | report | `reports/2026-12-23-sft-c11m-100k-lr2e.md` | `ca4bd3dc563b` |
| `sft.d2b.dev` | `1.0382` | report | `reports/2026-12-23-sft-c11m-100k-e4.md` | `15d38869c7cc` |
| `sft.d2b.final_loss` | `0.9188` | report | `reports/2026-12-23-sft-c11m-100k-e4.md` | `15d38869c7cc` |
| `sft.d2b.steps` | `6248` | report | `reports/2026-12-23-sft-c11m-100k-e4.md` | `15d38869c7cc` |
| `sft.d2b.wall_s` | `2869.0` | report | `reports/2026-12-23-sft-c11m-100k-e4.md` | `15d38869c7cc` |
| `sft.decomp.base_format` | `0.1334` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.decomp.base_story` | `1.1135` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.decomp.base_tok1` | `7.8044` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.decomp.d1_story` | `1.0260` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.decomp.r0_format` | `0.0277` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.decomp.r0_story` | `1.0361` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.decomp.r0_tok1` | `0.2782` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.decomp.s2_format` | `0.0253` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.decomp.s2_story` | `0.9220` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.lambda1.delta_forget` | `+0.004685` | report | `reports/2026-12-23-sft-c11m-lambda01.md` | `99e2bccf4076` |
| `sft.lambda1.heldout` | `1.0635` | report | `reports/2026-12-23-sft-c11m-lambda01.md` | `99e2bccf4076` |
| `sft.lambda1.reduction` | `14.7` | report | `reports/2026-12-23-sft-c11m-lambda01.md` | `99e2bccf4076` |
| `sft.lambda1.val_bpb` | `0.441115` | report | `reports/2026-12-23-sft-c11m-lambda01.md` | `99e2bccf4076` |
| `sft.lambda1.wall_s` | `334.9` | report | `reports/2026-12-23-sft-c11m-lambda01.md` | `99e2bccf4076` |
| `sft.probe.delta_forget` | `+0.006773` | report | `reports/2026-12-23-sft-d26m-100k-probe.md` | `73c5850fe479` |
| `sft.probe.dev` | `1.0376` | report | `reports/2026-12-23-sft-d26m-100k-probe.md` | `73c5850fe479` |
| `sft.probe.final_loss` | `1.0343` | report | `reports/2026-12-23-sft-d26m-100k-probe.md` | `73c5850fe479` |
| `sft.probe.heldout` | `1.0641` | report | `reports/2026-12-23-sft-d26m-100k-probe.md` | `73c5850fe479` |
| `sft.probe.reduction` | `13.3` | report | `reports/2026-12-23-sft-d26m-100k-probe.md` | `73c5850fe479` |
| `sft.probe.val_bpb` | `0.446764` | report | `reports/2026-12-23-sft-d26m-100k-probe.md` | `73c5850fe479` |
| `sft.probe.wall_s` | `1700.4` | report | `reports/2026-12-23-sft-d26m-100k-probe.md` | `73c5850fe479` |
| `sft.r0.delta_forget` | `+0.005745` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.final_loss` | `0.9954` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.first_loss` | `1.2451` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.heldout` | `1.063760` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.r0.mean_loss` | `1.0253` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.ppl` | `2.90` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.reduction` | `14.7` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.steps` | `624` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.val_bpb` | `0.442175` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.val_loss` | `1.1273` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.r0.wall_s` | `307.0` | report | `reports/2026-12-23-sft-c11m.md` | `f2e5bb3b91fb` |
| `sft.s1.heldout` | `0.998195` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |
| `sft.s2.heldout` | `0.947252` | report | `reports/2026-12-24-sft-bins.md` | `30afa2706554` |

#### Chapter 30 — 6 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `lora.run.adapter_bytes` | `605523` | report | `reports/2026-12-27-sft-c11m-100k-lora.md` | `47237de92bcc` |
| `lora.run.delta_forget` | `+0.001824` | report | `reports/2026-12-27-sft-c11m-100k-lora.md` | `47237de92bcc` |
| `lora.run.heldout` | `1.0561` | report | `reports/2026-12-27-sft-c11m-100k-lora.md` | `47237de92bcc` |
| `lora.run.reduction` | `15.3` | report | `reports/2026-12-27-sft-c11m-100k-lora.md` | `47237de92bcc` |
| `lora.run.val_bpb` | `0.438254` | report | `reports/2026-12-27-sft-c11m-100k-lora.md` | `47237de92bcc` |
| `lora.run.wall_s` | `1519.7` | report | `reports/2026-12-27-sft-c11m-100k-lora.md` | `47237de92bcc` |

#### Chapter 31 — 5 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `test.a260k.bpb` | `0.815216` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.a260k.bpb_delta` | `0.006237` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.c11m.bpb` | `0.440552` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.c11m.bpb_delta` | `0.004122` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |
| `test.c11m.loss` | `1.121975` | report | `reports/2026-11-07-test-once.md` | `18105d254e68` |

#### Chapter 38 — 18 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `sft.s1.delta_forget` | `+0.009224` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s1.dev` | `0.9680` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s1.final_loss` | `0.9667` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s1.first_loss` | `1.1354` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s1.mean_loss` | `0.9579` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s1.ppl` | `2.71` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s1.reduction` | `19.9` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s1.val_bpb` | `0.418362` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s1.wall_s` | `1700.7` | report | `reports/2026-12-24-sft-d26m-1b-100k.md` | `2690f75b7e7b` |
| `sft.s2.delta_forget` | `+0.011021` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |
| `sft.s2.dev` | `0.9120` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |
| `sft.s2.final_loss` | `0.8968` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |
| `sft.s2.first_loss` | `1.0869` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |
| `sft.s2.mean_loss` | `0.8966` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |
| `sft.s2.ppl` | `2.58` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |
| `sft.s2.reduction` | `24.0` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |
| `sft.s2.val_bpb` | `0.397011` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |
| `sft.s2.wall_s` | `1700.0` | report | `reports/2026-12-24-sft-d26m-2b-100k.md` | `e0f762de1dba` |

#### Chapter 39 — 12 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `p3.recipeM.bpb` | `0.402803` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.delta` | `+0.0237` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.improved` | `1` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.loss` | `0.9692` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.overall` | `0.3225` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.s2` | `0.2988` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.subject` | `+0.1950` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.target` | `+0.0450` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.three` | `+0.0000` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.two` | `-0.1450` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.wall` | `4021.9` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |
| `p3.recipeM.worst` | `-0.1450` | report | `reports/2026-12-27-recipeM-ppo.md` | `df63a6950de7` |

### Experiment numbers — 158 rows

#### Chapter 1 — 5 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `fig_01_1.step1.top1_p` | `0.94` | experiment | `facts/experiments/01-1-next-token.md` | `—` |
| `fig_01_1.step1.top2_p` | `0.06` | experiment | `facts/experiments/01-1-next-token.md` | `—` |
| `fig_01_1.step2.top1_p` | `0.73` | experiment | `facts/experiments/01-1-next-token.md` | `—` |
| `fig_01_1.step2.top2_p` | `0.23` | experiment | `facts/experiments/01-1-next-token.md` | `—` |
| `fig_01_1.step2.top3_p` | `0.03` | experiment | `facts/experiments/01-1-next-token.md` | `—` |

#### Chapter 2 — 5 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `fig_02_1.chars` | `48` | experiment | `facts/experiments/02-1-tokenize.md` | `—` |
| `fig_02_1.tok2048.pieces` | `13` | experiment | `facts/experiments/02-1-tokenize.md` | `—` |
| `fig_02_1.tok2048.unk_cafe` | `0` | experiment | `facts/experiments/02-1-tokenize.md` | `—` |
| `fig_02_1.tok512.pieces` | `16` | experiment | `facts/experiments/02-1-tokenize.md` | `—` |
| `fig_02_1.tok512.unk_cafe` | `2` | experiment | `facts/experiments/02-1-tokenize.md` | `—` |

#### Chapter 25 — 5 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `fig_25_1.eos_p_max` | `0.0022` | experiment | `facts/experiments/E3.md` | `—` |
| `fig_25_1.first_p` | `0.1421` | experiment | `facts/experiments/E3.md` | `—` |
| `fig_25_1.p_max` | `0.8191` | experiment | `facts/experiments/E3.md` | `—` |
| `fig_25_1.p_min` | `0.1106` | experiment | `facts/experiments/E3.md` | `—` |
| `fig_25_1.tokens` | `32` | experiment | `facts/experiments/E3.md` | `—` |

#### Chapter 26 — 17 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `fig_26_1.id.1` | `1` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.1975` | `1975` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.1979` | `1979` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.1983` | `1983` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.1984` | `1984` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.2` | `2` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.2008` | `2008` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.2030` | `2030` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.2033` | `2033` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.285` | `285` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.296` | `296` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.309` | `309` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.316` | `316` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.388` | `388` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.561` | `561` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.651` | `651` | experiment | `facts/experiments/E5.md` | `—` |
| `fig_26_1.id.714` | `714` | experiment | `facts/experiments/E5.md` | `—` |

#### Chapter 27 — 10 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `sft.data.dev_pairs` | `1,000` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.data.heldout_dropped` | `188` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.data.heldout_pairs` | `4,812` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.data.heldout_scored` | `981,825` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.data.pairs100k` | `100,000` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.data.pairs20k` | `20,000` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.data.scored100k` | `20,447,738` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.data.scored20k` | `4,078,192` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.template.sha256` | `82d82d55ca28651409a480ce5275ea16ec596fb1dc01a9a7fd06585a2b159ae9` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.template.version` | `1` | experiment | `facts/experiments/E7.md` | `—` |

#### Chapter 28 — 3 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `sft.mask.prompt` | `16` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.mask.response` | `5` | experiment | `facts/experiments/E7.md` | `—` |
| `sft.mask.total` | `21` | experiment | `facts/experiments/E7.md` | `—` |

#### Chapter 30 — 5 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `lora.run.bar` | `1.1496` | experiment | `facts/experiments/E10.md` | `—` |
| `lora.run.checklist` | `12/12` | experiment | `facts/experiments/E10.md` | `—` |
| `lora.run.full_reduction` | `15.6` | experiment | `facts/experiments/E10.md` | `—` |
| `lora.run.margin` | `+0.0935` | experiment | `facts/experiments/E10.md` | `—` |
| `lora.run.recovered` | `98.0` | experiment | `facts/experiments/E10.md` | `—` |

#### Chapter 31 — 1 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `sft.checklist.pass_rows` | `12/12` | experiment | `facts/experiments/E7.md` | `—` |

#### Chapter 39 — 107 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `p3.data.dev` | `1,000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.data.heldout` | `2,000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.data.shuffle` | `20,000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.data.swap` | `15,000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.data.train` | `50,000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.data.trunc` | `5,000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.data.wrong` | `10,000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.dpo.acc` | `0.9850` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.dpo.bpb` | `0.405064` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.dpo.checklist` | `12/12` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.dpo.len.check` | `1.007` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.dpo.len.held` | `0.961` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.dpo.loss` | `0.9684` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.bpb` | `0.405310` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.delta.subject` | `+0.305` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.delta.target` | `+0.555` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.delta.three` | `+0.000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.delta.two` | `+0.650` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.families` | `3` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.loss` | `0.9707` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.subject.after` | `0.990` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.subject.base` | `0.685` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.target.after` | `0.760` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.target.base` | `0.205` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.three` | `0.000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.two.after` | `0.955` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.grpo.two.base` | `0.305` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l0.n` | `128` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l0.pass` | `0.2266` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l0.rm.fail` | `2.07` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l0.rm.pass` | `16.84` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l0.sp.len` | `-0.604` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l0.sp.pass` | `+0.519` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l1a.pass` | `0.1719` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l1b.pass` | `0.1406` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.bpb` | `0.400589` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.checklist` | `12/12` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.delta` | `+0.0150` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.delta.subj` | `+0.2150` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.delta.target` | `+0.0200` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.delta.three` | `+0.0000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.delta.two` | `-0.1750` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.kl.first` | `-0.0008` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.kl.last` | `+0.0194` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.len.check` | `0.8605` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.len.held` | `0.8517` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.loss` | `0.960119` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.overall` | `0.3138` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.rm.first` | `+4.7891` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.rm.last` | `+4.6204` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.s2` | `0.2988` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.subj.ppo` | `0.900` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.subj.s2` | `0.685` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.target.ppo` | `0.225` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.target.s2` | `0.205` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.three` | `0.000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.tok.first` | `179.4` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.tok.last` | `171.9` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.true.first` | `0.2325` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.true.last` | `0.2400` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.two.ppo` | `0.130` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.l2.two.s2` | `0.305` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.bpb` | `1.003877` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.checklist` | `0/12` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.excess` | `7.8` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.kl.first` | `+0.3496` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.kl.last` | `+3.6971` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.loss` | `8.1299` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.rm.first` | `+3.9323` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.rm.last` | `-0.0600` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.step` | `149` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.tok.first` | `163.0` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.tok.last` | `192.0` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.true.first` | `0.3312` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ppo.true.last` | `0.0000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ret.bpb.limit` | `0.405990` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.ret.loss.limit` | `0.994615` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.acc` | `0.9840` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.bar` | `0.9735` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.baseline` | `0.9235` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.bpb` | `0.402258` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.checklist` | `12/12` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.f4.held` | `0.97225` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.fam.shuffle` | `1.0000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.fam.swap` | `0.9600` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.fam.trunc` | `1.0000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.fam.wrong` | `0.9600` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.h2.dev` | `0.9220` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.h2.held` | `0.9080` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.j2.acc` | `0.9855` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.j2.checklist` | `11/12` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.j2.len` | `1.1798` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.len` | `1.0417` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.len16` | `0.9718` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.loss` | `0.956691` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.margin` | `+0.0105` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.pairs` | `2000` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.probe.cv` | `0.9320` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.ties` | `2` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.wins` | `1967` | experiment | `facts/experiments/E9.md` | `—` |
| `p3.rm.wins_plus` | `1968` | experiment | `facts/experiments/E9.md` | `—` |
| `rlvr.dev` | `400` | experiment | `facts/experiments/E11.md` | `—` |
| `rlvr.heldout` | `800` | experiment | `facts/experiments/E11.md` | `—` |
| `rlvr.per.dev` | `100` | experiment | `facts/experiments/E11.md` | `—` |
| `rlvr.per.heldout` | `200` | experiment | `facts/experiments/E11.md` | `—` |
| `rlvr.per.train` | `1,200` | experiment | `facts/experiments/E11.md` | `—` |
| `rlvr.train` | `4,800` | experiment | `facts/experiments/E11.md` | `—` |

### Literature numbers — 6 rows

#### Chapter 20 — 1 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `lit.chinchilla.tpp` | `20` | literature | `Hoffmann et al. 2022, Training Compute-Optimal Large Language Models (Chinchilla)` | `—` |

#### Chapter 27 — 5 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `lit.lima.arxiv` | `2305.11206` | literature | `Zhou et al. 2023, LIMA: Less Is More for Alignment` | `—` |
| `lit.lima.examples` | `1,000` | literature | `Zhou et al. 2023, LIMA: Less Is More for Alignment (arXiv:2305.11206)` | `—` |
| `lit.smoltalk.arxiv` | `2502.02737` | literature | `Allal et al. 2025, SmolLM2 / HuggingFaceTB/smol-smoltalk` | `—` |
| `lit.smoltalk.rows` | `484,570` | literature | `HuggingFaceTB/smol-smoltalk dataset card (arXiv:2502.02737): train 460,341 + test 24,229` | `—` |
| `lit.smoltalk.train` | `460,341` | literature | `HuggingFaceTB/smol-smoltalk dataset card, train split` | `—` |

### Hand calculations — 493 rows

#### Chapter 0 — 2 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `metrics.inv_e` | `0.367879` | handcalc | `facts/handcalc.toml` | `—` |
| `metrics.log2_e` | `1.442695` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 3 — 13 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `toy4.chain.a_time` | `0.045` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.chain.upon_a` | `0.15` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.entropy` | `1.142` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.loss_after` | `0.857` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.loss_before` | `1.204` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.loss_if_top` | `0.693` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.p_once` | `0.05` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.p_time` | `0.15` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.p_true` | `0.30` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.p_true_after` | `0.424` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.p_upon` | `0.50` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.row_sum` | `1.00` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.uniform_baseline` | `1.386` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 4 — 28 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `ce.example.mean` | `1.461` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.example.ppl` | `4.309` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.ln2048` | `7.625` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.ln512` | `6.238` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.neglog.p001` | `4.605` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.neglog.p01` | `2.303` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.neglog.p05` | `0.693` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.ppl.toy4_after` | `2.356` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.ppl.toy4_before` | `3.331` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.ppl.uniform512` | `512` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.toy2.mean` | `0.948` | handcalc | `facts/handcalc.toml` | `—` |
| `ce.toy2.ppl` | `2.582` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.a260k.bin1.share_loss` | `21.3` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.a260k.bin1.share_targets` | `23.6` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.a260k.bin2.share_loss` | `61.7` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.a260k.bin2.share_targets` | `61.1` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.a260k.bin3.share_loss` | `17.1` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.a260k.bin3.share_targets` | `15.3` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.a260k.recombined` | `1.574108` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.a260k.total_nll` | `4,488,481.14` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.c11m.bin1.share_loss` | `29.1` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.c11m.bin1.share_targets` | `30.0` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.c11m.bin2.share_loss` | `62.4` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.c11m.bin2.share_targets` | `61.8` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.c11m.bin3.share_loss` | `8.5` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.c11m.bin3.share_targets` | `8.1` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.c11m.recombined` | `1.112613` | handcalc | `facts/handcalc.toml` | `—` |
| `e1.c11m.total_nll` | `2,419,050.62` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 5 — 3 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `e3.answered` | `0` | handcalc | `facts/handcalc.toml` | `—` |
| `e3.max_new_tokens` | `32` | handcalc | `facts/handcalc.toml` | `—` |
| `e3.prompts` | `5` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 6 — 10 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `metrics.a260k.bpb_recomputed` | `0.808978` | handcalc | `facts/handcalc.toml` | `—` |
| `metrics.a260k.nats_per_byte` | `0.560741` | handcalc | `facts/handcalc.toml` | `—` |
| `metrics.a260k.per_nat` | `0.513928` | handcalc | `facts/handcalc.toml` | `—` |
| `metrics.c11m.bpb_recomputed` | `0.436431` | handcalc | `facts/handcalc.toml` | `—` |
| `metrics.c11m.nats_per_byte` | `0.302511` | handcalc | `facts/handcalc.toml` | `—` |
| `metrics.c11m.per_nat` | `0.392257` | handcalc | `facts/handcalc.toml` | `—` |
| `metrics.ln2` | `0.693147` | handcalc | `facts/handcalc.toml` | `—` |
| `ppl_toy.geomean` | `4` | handcalc | `facts/handcalc.toml` | `—` |
| `ppl_toy.loss_nats` | `1.386294` | handcalc | `facts/handcalc.toml` | `—` |
| `ppl_toy.ppl` | `4` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 7 — 22 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `a260k.params.attn_layer` | `12,288` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.attn_total` | `61,440` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.blocks` | `227,200` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.emb` | `32,768` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.head` | `64` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.head_dim` | `8` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.hidden_dim` | `172` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.kv` | `4,096` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.kv_dim` | `32` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.mlp_layer` | `33,024` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.mlp_matrix` | `11,008` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.mlp_total` | `165,120` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.norm_layer` | `128` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.norm_total` | `704` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.per_layer` | `45,440` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.qo` | `8,192` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.share_attn` | `23.6` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.share_emb` | `12.6` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.share_mlp` | `63.5` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.share_norm` | `0.3` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.total` | `260,032` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.params.untied` | `292,800` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 8 — 10 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `toy4.grad.a` | `0.70` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.grad.once` | `0.05` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.grad.time` | `0.15` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.grad.upon` | `0.50` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.slope` | `0.765` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.tangent_pred` | `0.822` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.y_once` | `0.00` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.y_one` | `1.00` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.y_time` | `0.00` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.y_upon` | `0.00` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 9 — 2 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `a260k.tflops_est` | `0.96` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.tokens_per_step` | `65,536` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 10 — 10 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `exp.lr_sweep.floor_high` | `0.0001` | handcalc | `facts/handcalc.toml` | `—` |
| `exp.lr_sweep.floor_low` | `0.00003` | handcalc | `facts/handcalc.toml` | `—` |
| `exp.lr_sweep.lr_high` | `0.001` | handcalc | `facts/handcalc.toml` | `—` |
| `exp.lr_sweep.lr_low` | `0.0003` | handcalc | `facts/handcalc.toml` | `—` |
| `exp.lr_sweep.min_lr_ratio` | `0.1` | handcalc | `facts/handcalc.toml` | `—` |
| `sched.lr_mid_exact` | `0.00055` | handcalc | `facts/handcalc.toml` | `—` |
| `sched.lr_step0` | `0.00001` | handcalc | `facts/handcalc.toml` | `—` |
| `sched.lr_step1500` | `0.0005744` | handcalc | `facts/handcalc.toml` | `—` |
| `sched.lr_step3000` | `0.0001` | handcalc | `facts/handcalc.toml` | `—` |
| `sched.lr_step50` | `0.00051` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 11 — 18 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `e4.cross_step` | `70` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.other.after` | `7.9667` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.other.before` | `6.2374` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.params` | `123,712` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.steps` | `100` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.story.step1` | `6.2821` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.story.step100` | `0.0157` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.target` | `0.05` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.10` | `4.1182` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.20` | `2.4062` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.30` | `1.1686` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.40` | `0.4467` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.50` | `0.1662` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.60` | `0.0704` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.70` | `0.0383` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.80` | `0.0255` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.traj.90` | `0.0193` | handcalc | `facts/handcalc.toml` | `—` |
| `e4.uniform_ln512` | `6.2383` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 12 — 1 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `conv.era_b.bpb_per_nat` | `0.5139` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 13 — 4 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `splits.head.rows` | `20,000` | handcalc | `facts/handcalc.toml` | `—` |
| `splits.head.share` | `0.73` | handcalc | `facts/handcalc.toml` | `—` |
| `splits.row.origin` | `0` | handcalc | `facts/handcalc.toml` | `—` |
| `splits.train.share` | `99.27` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 14 — 7 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `bin.test.bytes` | `2,887,058` | handcalc | `facts/handcalc.toml` | `—` |
| `bin.train.bytes` | `1,552,574,834` | handcalc | `facts/handcalc.toml` | `—` |
| `bin.val.bytes` | `5,724,110` | handcalc | `facts/handcalc.toml` | `—` |
| `off.test.bytes` | `40,008` | handcalc | `facts/handcalc.toml` | `—` |
| `off.train.bytes` | `21,701,080` | handcalc | `facts/handcalc.toml` | `—` |
| `off.val.bytes` | `80,008` | handcalc | `facts/handcalc.toml` | `—` |
| `sampler.steps_per_epoch` | `21,192` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 15 — 3 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `gate.smoke.diff` | `0.000000` | handcalc | `facts/handcalc.toml` | `—` |
| `gate.smoke.gb10_delta` | `0.000081` | handcalc | `facts/handcalc.toml` | `—` |
| `gate.tolerance` | `0.000001` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 17 — 7 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `rope.dot_d0` | `4.0` | handcalc | `facts/handcalc.toml` | `—` |
| `rope.dot_d1` | `3.535` | handcalc | `facts/handcalc.toml` | `—` |
| `rope.dot_d2` | `2.564` | handcalc | `facts/handcalc.toml` | `—` |
| `rope.freq0` | `1.0` | handcalc | `facts/handcalc.toml` | `—` |
| `rope.freq1` | `0.1` | handcalc | `facts/handcalc.toml` | `—` |
| `rope.freq2` | `0.01` | handcalc | `facts/handcalc.toml` | `—` |
| `rope.freq3` | `0.001` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 18 — 6 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `a260k.kv.bytes_token_fp32` | `1,280` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.kv.bytes_window_bf16` | `327,680` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.kv.bytes_window_fp32` | `655,360` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.kv.elems_layer` | `64` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.kv.elems_token` | `320` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.kv.elems_window` | `163,840` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 19 — 43 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `a260k.params.kv_half` | `2,048` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.whatif.depth10` | `487,232` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.whatif.vocab32k` | `2,275,264` | handcalc | `facts/handcalc.toml` | `—` |
| `a260k.whatif.width128` | `924,544` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.attn_layer` | `65,536` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.blocks` | `1,132,032` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.emb` | `262,144` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.head_dim` | `32` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.hidden_dim` | `320` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.mlp_layer` | `122,880` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.norm_layer` | `256` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.per_layer` | `188,672` | handcalc | `facts/handcalc.toml` | `—` |
| `b1m.params.total` | `1,394,304` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.attn_layer` | `589,824` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.blocks` | `10,621,440` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.emb` | `786,432` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.head_dim` | `64` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.hidden_dim` | `1,024` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.mlp_layer` | `1,179,648` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.norm_layer` | `768` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.per_layer` | `1,770,240` | handcalc | `facts/handcalc.toml` | `—` |
| `c11m.params.total` | `11,408,256` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.attn_layer` | `1,048,576` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.blocks` | `24,911,872` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.emb` | `1,048,576` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.head_dim` | `64` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.hidden_dim` | `1,344` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.mlp_layer` | `2,064,384` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.norm_layer` | `1,024` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.per_layer` | `3,113,984` | handcalc | `facts/handcalc.toml` | `—` |
| `d26m.params.total` | `25,960,960` | handcalc | `facts/handcalc.toml` | `—` |
| `share.a260k.attn` | `23.6` | handcalc | `facts/handcalc.toml` | `—` |
| `share.a260k.emb` | `12.6` | handcalc | `facts/handcalc.toml` | `—` |
| `share.a260k.mlp` | `63.5` | handcalc | `facts/handcalc.toml` | `—` |
| `share.b1m.attn` | `28.2` | handcalc | `facts/handcalc.toml` | `—` |
| `share.b1m.emb` | `18.8` | handcalc | `facts/handcalc.toml` | `—` |
| `share.b1m.mlp` | `52.9` | handcalc | `facts/handcalc.toml` | `—` |
| `share.c11m.attn` | `31.0` | handcalc | `facts/handcalc.toml` | `—` |
| `share.c11m.emb` | `6.9` | handcalc | `facts/handcalc.toml` | `—` |
| `share.c11m.mlp` | `62.0` | handcalc | `facts/handcalc.toml` | `—` |
| `share.d26m.attn` | `32.3` | handcalc | `facts/handcalc.toml` | `—` |
| `share.d26m.emb` | `4.0` | handcalc | `facts/handcalc.toml` | `—` |
| `share.d26m.mlp` | `63.6` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 20 — 22 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `bpb.delta_d_c` | `0.003561` | handcalc | `facts/handcalc.toml` | `—` |
| `bpb.delta_d_c_pct` | `0.8` | handcalc | `facts/handcalc.toml` | `—` |
| `bpb.gap_c_d26m_1b` | `0.027292` | handcalc | `facts/handcalc.toml` | `—` |
| `bpb.gap_c_d26m_2b` | `0.050440` | handcalc | `facts/handcalc.toml` | `—` |
| `bpb.ratio_d_c` | `1.008` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.d26m_1b_over_c11m` | `2.28` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.d26m_2b_over_c11m` | `4.55` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.d26m_over_c11m` | `1.14` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.f.a260k_pflops` | `10.2` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.f.c11m_pflops` | `68.4` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.f.d26m_1b_pflops` | `155.7` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.f.d26m_2b_pflops` | `311.4` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.f.d26m_pflops` | `77.8` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.params.d26m_over_c11m` | `2.28` | handcalc | `facts/handcalc.toml` | `—` |
| `compute.tpp.c11m_over_d26m` | `4.55` | handcalc | `facts/handcalc.toml` | `—` |
| `tpp.a260k` | `25,203.1` | handcalc | `facts/handcalc.toml` | `—` |
| `tpp.b1m` | `716.8` | handcalc | `facts/handcalc.toml` | `—` |
| `tpp.c11m` | `87.6` | handcalc | `facts/handcalc.toml` | `—` |
| `tpp.d26m` | `19.25` | handcalc | `facts/handcalc.toml` | `—` |
| `tpp.d26m_1b` | `38.50` | handcalc | `facts/handcalc.toml` | `—` |
| `tpp.d26m_2b` | `76.99` | handcalc | `facts/handcalc.toml` | `—` |
| `tpp.rule` | `20` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 21 — 3 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `dev.2080ti.wall_s` | `6,357` | handcalc | `facts/handcalc.toml` | `—` |
| `dev.a2000.wall_s` | `10,654` | handcalc | `facts/handcalc.toml` | `—` |
| `dev.gb10.wall_s` | `9,465` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 22 — 22 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `compile.a260k.crossover_steps` | `376` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.a260k.hours_compiled` | `1.47` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.a260k.hours_eager` | `2.58` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.a260k.warm_s` | `15.11` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.b1m.crossover_steps` | `239` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.b1m.warm_s` | `12.63` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.c11m.crossover_steps` | `62` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.c11m.hours_compiled` | `0.97` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.c11m.hours_eager` | `2.33` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.c11m.warm_s` | `9.97` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.d26m.crossover_steps` | `44` | handcalc | `facts/handcalc.toml` | `—` |
| `compile.d26m.warm_s` | `12.16` | handcalc | `facts/handcalc.toml` | `—` |
| `flops.a260k.compiled` | `1.937` | handcalc | `facts/handcalc.toml` | `—` |
| `flops.a260k.eager` | `1.100` | handcalc | `facts/handcalc.toml` | `—` |
| `flops.c11m.compiled` | `19.599` | handcalc | `facts/handcalc.toml` | `—` |
| `flops.c11m.eager` | `8.147` | handcalc | `facts/handcalc.toml` | `—` |
| `launch.a260k.us_per_token` | `1.418` | handcalc | `facts/handcalc.toml` | `—` |
| `launch.b1m.us_per_token` | `2.893` | handcalc | `facts/handcalc.toml` | `—` |
| `launch.c11m.us_per_token` | `8.402` | handcalc | `facts/handcalc.toml` | `—` |
| `launch.d26m.us_per_token` | `14.648` | handcalc | `facts/handcalc.toml` | `—` |
| `launch.ratio_params` | `43.9` | handcalc | `facts/handcalc.toml` | `—` |
| `launch.ratio_us` | `5.93` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 23 — 17 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `toy4.temp05_a` | `0.247` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp05_cum2` | `0.932` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp05_once` | `0.007` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp05_time` | `0.062` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp05_topp_a` | `0.265` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp05_topp_upon` | `0.735` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp05_upon` | `0.685` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp20_a` | `0.294` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp20_once` | `0.120` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp20_time` | `0.208` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.temp20_upon` | `0.379` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.top_p_a` | `0.316` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.top_p_cum` | `0.95` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.top_p_time` | `0.158` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.top_p_upon` | `0.526` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.topk2_a` | `0.375` | handcalc | `facts/handcalc.toml` | `—` |
| `toy4.topk2_upon` | `0.625` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 24 — 12 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `probe.a260k.corpus_gb` | `1.89` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.a260k.corpus_ratio` | `3,632` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.a260k.epochs` | `9.39` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.a260k.match_share` | `15.9` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.a260k.mean_recomputed` | `20.33` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.a260k.weight_mb` | `0.52` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.c11m.epochs` | `1.69` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.c11m.match_share` | `22.0` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.c11m.mean_recomputed` | `28.17` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.chance8` | `1 in 6.8 trillion` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.gain_tokens` | `7.84` | handcalc | `facts/handcalc.toml` | `—` |
| `probe.ratio` | `1.39` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 26 — 8 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `chat.bos_id` | `1` | handcalc | `facts/handcalc.toml` | `—` |
| `chat.eos_id` | `2` | handcalc | `facts/handcalc.toml` | `—` |
| `chat.render.tokens` | `21` | handcalc | `facts/handcalc.toml` | `—` |
| `chat.role.pieces` | `5` | handcalc | `facts/handcalc.toml` | `—` |
| `chat.role.share_pct` | `47.6` | handcalc | `facts/handcalc.toml` | `—` |
| `chat.turn1.tokens` | `8` | handcalc | `facts/handcalc.toml` | `—` |
| `chat.turn2.tokens` | `9` | handcalc | `facts/handcalc.toml` | `—` |
| `chat.unk_id` | `0` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 28 — 13 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `e6.all.nats` | `1.524924` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.all.ppl` | `4.594793` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.neglog.1` | `0.693147` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.neglog.2` | `0.693147` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.neglog.3` | `1.386294` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.neglog.4` | `2.079442` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.neglog.5` | `2.772589` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.ratio` | `1.363636` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.resp.nats` | `2.079442` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.resp.ppl` | `8.000000` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.targets.all` | `5` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.targets.prompt` | `2` | handcalc | `facts/handcalc.toml` | `—` |
| `e6.targets.resp` | `3` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 30 — 21 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `lora.all.params` | `350,208` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.all.share` | `3.07` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.c11m.opt_mb` | `1.13` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.c11m.params` | `147,456` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.c11m.per_layer` | `24,576` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.c11m.per_matrix` | `6,144` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.c11m.rank` | `8` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.c11m.share` | `1.29` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.c11m.total_mb` | `1.69` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.c11m.w_mb` | `0.56` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.ckpt_ratio` | `232.9` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.full.opt_mb` | `87.04` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.full.total_mb` | `130.56` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.full.w_mb` | `43.52` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.r16.params` | `294,912` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.r16.share` | `2.59` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.r32.params` | `589,824` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.r32.share` | `5.17` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.r4.params` | `73,728` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.r4.share` | `0.65` | handcalc | `facts/handcalc.toml` | `—` |
| `lora.ratio` | `77.37` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 31 — 4 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `eval.checklist.format` | `4` | handcalc | `facts/handcalc.toml` | `—` |
| `eval.checklist.instruction` | `4` | handcalc | `facts/handcalc.toml` | `—` |
| `eval.checklist.off_distribution` | `4` | handcalc | `facts/handcalc.toml` | `—` |
| `eval.checklist.prompts` | `12` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 32 — 26 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `rm.head.params` | `385` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.head.share` | `0.0034` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.holdout.accuracy` | `0.75` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.holdout.correct` | `3` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.holdout.pairs` | `4` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.margin2.loss` | `0.126928` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.mean.loss` | `0.917192` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.chosen` | `1.20` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.denom` | `1.449329` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.exp` | `0.449329` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.grad` | `-0.310026` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.loss` | `0.371101` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.margin` | `0.80` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.push` | `0.310026` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.rejected` | `0.40` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair1.sigma` | `0.689974` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.chosen` | `0.50` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.denom` | `4.320117` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.exp` | `3.320117` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.grad` | `-0.768525` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.loss` | `1.463282` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.margin` | `-1.20` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.push` | `0.768525` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.rejected` | `1.70` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.pair2.sigma` | `0.231475` | handcalc | `facts/handcalc.toml` | `—` |
| `rm.tie.loss` | `0.693147` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 33 — 51 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `ppo.beta` | `0.1` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.clip.high` | `1.2` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.clip.low` | `0.8` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.copy.bytes` | `45,633,024` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.copy.mib` | `43.519` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.eps` | `0.2` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.four.bytes` | `182,532,096` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.four.mib` | `174.076` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.p1` | `0.50` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.p2` | `0.30` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.p3` | `0.20` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.penalty` | `0.002527` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.q1` | `0.40` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.q2` | `0.40` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.q3` | `0.20` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.reverse` | `0.025815` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.term1` | `0.111572` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.term2` | `-0.086305` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.term3` | `0` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl.total` | `0.025267` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.net` | `0.981621` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.p1` | `0.70` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.p2` | `0.20` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.p3` | `0.10` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.penalty` | `0.018379` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.term1` | `0.391731` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.term2` | `-0.138629` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.term3` | `-0.069315` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.kl2.total` | `0.183787` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.logratio1` | `0.223144` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.logratio2` | `-0.287682` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.net` | `0.997473` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.reward` | `1.0` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.adv_neg` | `-1.0` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.adv_pos` | `1.0` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.grad_neg` | `-1.0` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.low.neg.clipA` | `-0.8` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.low.neg.min` | `-0.8` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.low.neg.rA` | `-0.7` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.low.pos.clipA` | `0.8` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.low.pos.min` | `0.7` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.low.pos.rA` | `0.7` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.low.ratio` | `0.7` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.neg.clipA` | `-1.2` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.neg.min` | `-1.3` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.neg.rA` | `-1.3` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.pos.clipA` | `1.2` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.pos.min` | `1.2` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.pos.rA` | `1.3` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.ratio` | `1.3` | handcalc | `facts/handcalc.toml` | `—` |
| `ppo.toy.ratio.clipped` | `1.2` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 34 — 64 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `dpo.beta` | `0.5` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.beta.high` | `1.0` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.beta.low` | `0.1` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.beta.mid` | `0.25` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.holdout.accuracy` | `0.875` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.holdout.correct` | `7` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.holdout.pairs` | `8` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.holdout.step` | `0.125` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.const` | `0.203611` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.lnz` | `0.407221` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.lr1` | `0.392779` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.lr2` | `-0.407221` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.lr3` | `-1.207221` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.lrdiff` | `1.60` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.margin` | `0.80` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.opt1` | `0.740545` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.opt2` | `0.199649` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.opt3` | `0.059805` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.pref1` | `0.50` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.pref2` | `0.30` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.pref3` | `0.20` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.r1` | `0.40` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.r2` | `0.00` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.r3` | `-0.40` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.rdiff` | `0.80` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.w1` | `1.112770` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.w2` | `0.30` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.w3` | `0.089866` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.id.z` | `1.502636` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.init.delta` | `0.00` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.init.grad` | `-0.250000` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.init.loss` | `0.693147` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.init.lrl` | `0.00` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.init.lrw` | `0.00` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.init.margin` | `0.00` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.init.push` | `0.250000` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.init.sigma` | `0.500000` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.mid.delta` | `1.00` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.mid.grad` | `-0.188770` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.mid.loss` | `0.474077` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.mid.lrl` | `-0.60` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.mid.lrw` | `0.40` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.mid.margin` | `0.50` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.mid.push` | `0.188770` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.mid.sigma` | `0.622459` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.moved.delta` | `1.60` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.moved.grad` | `-0.155013` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.moved.loss` | `0.371101` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.moved.lrl` | `-1.207221` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.moved.lrw` | `0.392779` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.moved.margin` | `0.80` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.moved.push` | `0.155013` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.moved.sigma` | `0.689974` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b01.loss` | `0.616344` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b01.margin` | `0.16` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b01.sigma` | `0.539915` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b025.loss` | `0.513015` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b025.margin` | `0.40` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b025.sigma` | `0.598688` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b10.loss` | `0.183901` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b10.margin` | `1.60` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.sweep.b10.sigma` | `0.832018` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.two.bytes` | `91,266,048` | handcalc | `facts/handcalc.toml` | `—` |
| `dpo.two.mib` | `87.038` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 35 — 32 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `grpo.adv.pop1` | `1.732051` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.adv.pop2` | `-0.57735` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.adv.ratio` | `1.154701` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.adv.sum` | `0.0` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.adv1` | `1.5` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.adv2` | `-0.5` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.dev1` | `0.75` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.dev2` | `-0.25` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.flat.adv` | `0.0` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.flat.mean` | `1.0` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.flat.std` | `0.0` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.mean` | `0.25` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.r1` | `1` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.r2` | `0` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.r3` | `0` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.r4` | `0` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.std.pop` | `0.433013` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.std.sample` | `0.5` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.low.neg.clipA` | `-0.4` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.low.neg.min` | `-0.4` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.low.neg.rA` | `-0.35` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.low.pos.clipA` | `1.2` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.low.pos.min` | `1.05` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.low.pos.rA` | `1.05` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.neg.clipA` | `-0.6` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.neg.min` | `-0.65` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.neg.rA` | `-0.65` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.pos.clipA` | `1.8` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.pos.min` | `1.8` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.step.pos.rA` | `1.95` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.three.bytes` | `136,899,072` | handcalc | `facts/handcalc.toml` | `—` |
| `grpo.three.mib` | `130.557` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 37 — 2 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `fm.e4.drop` | `6.2664` | handcalc | `facts/handcalc.toml` | `—` |
| `fm.e4.rise` | `1.7293` | handcalc | `facts/handcalc.toml` | `—` |

#### Chapter 38 — 7 rows

| Key | Value | Kind | Source | sha256 |
|---|---|---|---|---|
| `sft.bar.target` | `0.997513` | handcalc | `facts/handcalc.toml` | `—` |
| `sft.decomp.d1_gain` | `0.0115` | handcalc | `facts/handcalc.toml` | `—` |
| `sft.decomp.format_gain` | `0.1057` | handcalc | `facts/handcalc.toml` | `—` |
| `sft.decomp.format_share_pct` | `8.5` | handcalc | `facts/handcalc.toml` | `—` |
| `sft.decomp.r0_gap` | `0.0662` | handcalc | `facts/handcalc.toml` | `—` |
| `sft.decomp.story_gain` | `0.0774` | handcalc | `facts/handcalc.toml` | `—` |
| `sft.s2.own_reduction` | `15.3` | handcalc | `facts/handcalc.toml` | `—` |

<!-- END GENERATED: provenance -->

Read the tables as four sections. **Report numbers** are the largest group: they carry a digest
prefix in the last column. **Experiment numbers** point at a page under `facts/experiments/`
rather than a TinyLLM report, so the source column shows that repository-relative path.
**Literature numbers** carry a citation string in the source column and no digest. **Hand
calculations** all share the source `facts/handcalc.toml`; their value is an intermediate number
of a worked page in Appendix B. Within a section, chapters run in numeric order and rows inside a
chapter are sorted by key, so two generations from the same facts files are identical byte for
byte.

## Common misreadings

**"The table is a copy of the numbers, so editing a cell is just editing the page."** The table is
build output, not prose. It sits between explicit markers and `scripts/verify.sh` regenerates it
and compares bytes; a hand edit fails the next verification even if the new value is arithmetically
right. The right move is to change the facts record and run the generator. That order matters
because the chapter markers, the figure check (G8) and the source check all read the facts file,
not this page; fixing only the display would leave the real ledger stale.

**"A digest prefix proves the number is true."** A digest proves that the source file still has
the same bytes it had when the record was written. It does not prove the experiment was correct,
that the comparison was fair, or that the result holds on another machine. Report numbers also
depend on the report being honest about what it measured — which is why the chapters quote the
protocol alongside the loss, and why a literature or hand-calc row has no digest at all. Provenance
answers "where did this string come from?", not "should I believe the claim it supports?".

**"Everything in the ledger is a TinyLLM measurement."** The kind column tells you otherwise.
Report rows come from files in the measured project; experiment rows come from this book's own
scripts; literature rows are quoted from papers and dataset cards, where `2305.11206` is a
bibliographic identifier rather than a decimal quantity; handcalc rows are arithmetic on paper.
An integer such as a vocabulary size can appear as a report value, a hand-calc input or a
literature quote in different contexts. Reading the kind before the number is what keeps the four
classes from blurring into one another.

### Self-check

1. What are the five fields of a provenance row, and which one is shortened for display?
2. A report record's key is `era_a.a260k.val_loss`. Which file is its source, and what happens
   when that file changes but the record is not updated?
3. Why do experiment rows show `facts/experiments/…` while `facts/numbers.toml` stores only the
   file name, and why do literature rows have no digest?
4. Which command writes the generated block for one edition, and where does the block start and
   end on the page?
5. Why does `python3 scripts/gen_appendix_d.py --check` still succeed in a clone without the
   sibling `../TinyLLM`, while `scripts/check-numbers.py` needs a flag there?

## Evidence used in this appendix

| Quantity | Value | Source |
|---|---|---|
| total provenance rows | 747 | generated from `facts/numbers.toml` and `facts/handcalc.toml` |
| report / experiment / literature / handcalc rows | 233 / 32 / 6 / 476 | `scripts/gen_appendix_d.py --stats` |
| chapters with at least one row | 36 | same; chapters 29 and 36 have none |
| distinct sources | 23 report / 4 experiment / 6 literature | same |
| A-260K baseline validation loss | {{num:era_a.a260k.val_loss}} | `facts/numbers.toml` (`era_a.a260k.val_loss`); `reports/2024-05-25-a260k-baseline.md` |
| toy-table loss before one step | {{num:toy4.loss_before}} | `facts/handcalc.toml` (`toy4.loss_before`); chapter 3 |
