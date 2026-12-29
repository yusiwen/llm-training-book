<!--
status: draft
kind: demo
evidence: scripts/verify.sh; experiments/E1_loss_decomposition.py; experiments/E2_gradient_step.py; experiments/E6_mask_loss.py
-->

# Appendix C · Command index

## The question

Which commands does this book actually use — and what does each one read, print and assume?

Every lab in chapters 0–40 ends in either a command or a pencil calculation. The pencil pages are
Appendix B. The commands come from two repositories that sit side by side: the book repository,
which owns the gate, the figures and the experiments, and the TinyLLM repository, which owns the
model, the corpus pipeline and the training loop. This appendix is the index to those commands,
organised by task, with the exact command line, what it reads, what it prints or writes, and the
chapter that explains it. One fact belongs at the top because the chapter titles can mislead: the
TinyLLM package has no installed `tinyllm` executable and no console-script entry point. Its
`pyproject.toml` declares no project scripts, so "a tinyllm command" in this book always means
`python -m tinyllm.<module>`. The four modules that carry a command-line interface are `train`,
`evaluate`, `sample` and `data`. Everything else is a script under `scripts/` or `experiments/`.

## Intuition first

Picture a shared workshop with two benches and one rules board. The book bench holds the measuring
tools: a gate that checks the text, a renderer that rebuilds the pictures, a number checker and a
small rack of experiments. The TinyLLM bench holds the manufacturing tools: a corpus pipeline, a
tokenizer trainer, and the three commands that train, evaluate and sample a model. The rules board
is this page. Each tool hangs on its own hook with four labels: where it runs, what it reads, what
it leaves behind, and whether running it is free, expensive, or needs a GPU.

The tools fall into three families. **Checks** read the repositories and print a verdict without
changing anything important: `scripts/gate.py`, `scripts/check-numbers.py`,
`scripts/expand-numbers.py --check` and `scripts/figures/build.py --check`; TinyLLM's
`scripts/verify.sh` and `python -m tinyllm.data check` belong here too. **Builders** write files a
later step consumes: `scripts/figures/build.py` renders figures, `scripts/build.sh` builds both
editions of the book, `scripts/prep_corpus.py` and `scripts/make_tokenizer.py` produce the data and
tokenizer artifacts, and `python -m tinyllm.train` writes a checkpoint, a log and a config copy.
**Experiments** live in the book's `experiments/` directory and replay a small arithmetic or a
recorded model run: E1, E2, E6 and E8–E11 use only the standard library; E3, E4, E5 and E7 need the TinyLLM
virtual environment because they import PyTorch or sentencepiece.

Read the safety label before you type a command. A full training run is not a quick check: chapter
0 records the A-260K baseline as about three hours on a 12 GB card, and every training command
needs its device, data directory and output directory stated in the same breath. The twenty-step
gate smoke is different: it uses synthetic tokens on CPU and finishes in seconds. Data preparation
is between the two: it downloads or converts files and writes them under `data/`. A command's
existence is not a promise that its inputs are on your disk; the index says what it reads so a
missing file is a plain answer rather than a mystery.

## The formula

Every command in the index has one of two shapes:

```
python -m tinyllm.<module> [flags]
python3 scripts/<script>.py [flags]
```

The first shape runs a module from the TinyLLM package and therefore expects the TinyLLM checkout
as the working directory (or on `PYTHONPATH`). The second runs a standalone script from whichever
repository owns it. The flags follow the job. A training command names `--config`, `--out_dir`,
`--device` and usually `--data-dir`; evaluation names `--config`, `--ckpt`, `--split` and
`--data-dir`; sampling names `--config`, `--ckpt` and `--tokenizer`; preparation uses subcommands
of `scripts/prep_corpus.py` (`download`, `prep`, `tokenize`, `manifest`, `check`). The remaining
flags are refinements: `--steps` overrides the iteration count, `--synthetic` replaces data with
random tokens, `--compile` wraps the model in `torch.compile`, `--report` and `--out` write
markdown, and `--max-new-tokens` and `--probe-train-bin` shape sampling.

The book's own gate is a chain rather than a single test. `bash scripts/verify.sh` runs six steps
in order: the gate's self-test, the figure build check, the number-marker check, the number-source
check, the gate itself, and then `scripts/build.sh` for both editions, followed by build
assertions. A step fails by a non-zero exit code; the script keeps going so you see every failure
at once, then exits non-zero with `VERIFY FAILED` unless all of them passed, in which case it
prints `VERIFY OK`. The gate covers rules G2–G8 from `AUTHORING.md`; G6 is the one that reads this
page, and it looks for every `python -m tinyllm.<name>` mention in the chapters and checks that
`<name>.py` exists in the sibling `tinyllm/` package. It checks that the module exists, not that a
particular flag is still accepted — which is why the index below was read from each script's
argument parser and not copied from memory.

## Where to look in TinyLLM

The four executable modules and the four support scripts are the whole TinyLLM command surface:

| Entry point | Role | What carries the meaning |
|---|---|---|
| `tinyllm/train.py` | training loop and checkpoint writer | `main` and its `argparse` block; prints `SDPA_BACKEND`, `CONFIG_HASH`, `FINAL_LOSS` |
| `tinyllm/evaluate.py` | fixed-window validation and test scoring | `main`; `evaluate_tokens` and `add_bpb`; prints a JSON metrics object |
| `tinyllm/sample.py` | prompt pack and memorisation probe | `main`; `generate_samples`, `memorization_probe`; prints JSON |
| `tinyllm/data.py` | manifest hash check | `main`; `verify_manifest`; prints one summary line or `FAIL` lines |
| `scripts/prep_corpus.py` | download, split, tokenize, manifest, check | subcommands in `main`; each writes under `data/` |
| `scripts/make_tokenizer.py` | train one sentencepiece BPE tokenizer | `main`; writes `<name>.model`, `.vocab` and `.checks.json` |
| `scripts/verify.sh` | TinyLLM's own gate | shell script; ruff, pytest, then the 20-step CPU smoke twice |
| `scripts/export_bin.py` | optional llama2.c-style fp32 export | `--ckpt` and `--out`; not part of any chapter lab |

The book's tooling mirrors that list on the other side of the fence. `scripts/verify.sh` is the one
entry point for checking the book; `scripts/gate.py` implements G2–G8 and has a `--selftest` that
must keep failing fixture cases; `scripts/check-numbers.py` validates `facts/numbers.toml` and
`facts/handcalc.toml`; `scripts/expand-numbers.py --check` proves the markers still expand to the
same values; `scripts/figures/build.py` renders every master-and-label pair into the two SVG
editions; `scripts/build.sh` calls `scripts/md.sh` to run mdBook over a staging copy with numbers
expanded; and `experiments/E1_loss_decomposition.py` through `E11_pipeline_ledger.py` hold the eleven
experiment pages. `scripts/sync-assets.py` is a maintenance helper for the vendored theme assets,
not a chapter lab. There is no `scripts/bench.py` anywhere in either repository: the throughput
chapters benchmark by running `tinyllm.train` with `--synthetic` and a step budget, which is why
the bench row below is a training command with those two flags.

## The lab

The index follows the order in which a reader meets the tasks. Commands are run from the repository
named in the heading unless the prose says otherwise. Every line below was checked against the
script's argument parser or shell body in the checkout; nothing here is a command the repositories
do not contain.

### Verify the book

```bash
bash scripts/verify.sh
```

From the book repository root. It reads `src/`, `facts/`, `figures/`, `scripts/` and `standards/`,
and writes the built site under `book/` and temporary staging under `book.staging/` and `tmp/`.
It prints a header per step (`== gate selftest ==`, `== figures ==`, `== number markers ==`,
`== number sources ==`, `== gate ==`, `== build ==`), the gate's self-test lines, the build
assertions, and finally `VERIFY OK` or `VERIFY FAILED: …`. Chapters 0 and 15 describe the
TinyLLM gate; this is the book's own gate, and its chain is the first of the checks below.

The individual steps can be run alone; each reads the same tree and prints a single verdict or is
silent on success:

| Command | Reads | Prints / writes | Chapter |
|---|---|---|---|
| `python3 scripts/gate.py --selftest` | fixture trees built in a temp directory | `selftest: 22 failure cases + the clean fixture all behaved` | 15, Appendix A |
| `python3 scripts/figures/build.py --check --quiet` | `figures/masters/`, `scripts/figures/fig_*.py`, `figures/labels/` | silent on success; exits 1 on a byte difference | figure chapters |
| `python3 scripts/expand-numbers.py --check --quiet` | `facts/*.toml` and the chapter texts | silent on success; fails on an unexpandable marker | 15 |
| `python3 scripts/check-numbers.py --quiet` | `facts/numbers.toml`, `facts/handcalc.toml`, `facts/experiments/`, `../TinyLLM` report files | silent on success; prints `[FAIL]` lines on a bad record | 4, 6, 15 |
| `python3 scripts/gate.py --quiet` | `src/`, `figures/`, `facts/`, `standards/glossary.toml`, `../TinyLLM/tinyllm/` | `gate: clean (N en / N zh chapters)` when not quiet | 15 |
| `bash scripts/build.sh` | `src/`, `facts/`, `book.toml`, vendored theme and MathJax | `book/en/` and `book/zh/`, plus the landing page | 0, 15 |

On a clone without the sibling checkout, `check-numbers.py` needs
`--allow-missing-sibling`; `verify.sh` adds that flag automatically when `../TinyLLM` is absent.
The check is weaker there because report sources cannot be re-hashed, which is why the brief says
to run `check-numbers.py` in the worktree as well as in a rehearsal clone.

### Verify TinyLLM

```bash
./scripts/verify.sh
```

From the TinyLLM checkout. It reads `tinyllm/`, `tests/`, configs and, when `data/processed/train.txt`
exists, the data artifacts; it writes a temporary `runs/_smoke/` directory containing a generated
`smoke.yaml` and two run logs. It prints `== 1. ruff ==`, `== 2. pytest ==`, then the smoke header,
a `smoke OK: final losses … / …` line, and `VERIFY OK`. Chapters 0 and 15 explain the three steps
and why the smoke runs twice. Targeted tests are plain pytest commands from the same checkout;
the chapters use them to isolate one invariant, for example `python -m pytest -q tests/test_lr.py`
(chapter 10), `python -m pytest -q tests/test_dataset_shapes.py` (chapter 14),
`python -m pytest -q tests/test_attention.py` (chapter 16), `python -m pytest -q tests/test_rope.py`
(chapter 17), `python -m pytest -q tests/test_norm.py tests/test_cache.py` (chapter 18) and
`python -m pytest -q tests/test_sample.py` (chapter 23). They print pytest's pass/fail summary and
read only code and fixtures.

### Prepare the corpus

```bash
python scripts/prep_corpus.py download --out data/raw
python scripts/prep_corpus.py prep --raw data/raw/tinystories_gpt4_clean.parquet
python scripts/make_tokenizer.py --name tok512 --vocab-size 512
python scripts/make_tokenizer.py --name tok2048 --vocab-size 2048 --byte-fallback
python scripts/prep_corpus.py tokenize --tok data/tok512.model --out data/tokenized/tok512
python scripts/prep_corpus.py tokenize --tok data/tok2048.model --out data/tokenized/tok2048
python scripts/prep_corpus.py manifest
python scripts/prep_corpus.py check
```

These eight lines are the README quickstart, run from the TinyLLM checkout in order. `download`
reads the network and writes the raw parquet under `data/raw/`; `prep` reads that parquet, splits
the fixed rows into `data/processed/{train,val,test}.txt` and writes `prep_stats.json`, printing a
per-split count line and `total_rows=… reserved_skipped=…`. `make_tokenizer.py` reads
`data/processed/train.txt` through a deterministic sample and writes `<name>.model`, `<name>.vocab`
and `<name>.checks.json`; its last line is `wrote …`. `tokenize` reads the processed split text, the
chosen tokenizer and writes `train.bin`, `val.bin`, `test.bin` with `offsets.npy` and `stats.json`,
printing each split's row, token and byte counts plus the hash fields. `manifest` reads the prep
stats, tokenizer checks and tokenizer stats, writes `data/manifest.json` and prints
`wrote data/manifest.json`; `check` reads the manifest and re-hashes every file it names, printing
`manifest OK: N files verified, schema 1` or `FAIL <path>: …`. Chapters 12 and 14 explain the
splits, the reserved rows and the manifest; chapter 27 explains the reserved block.

### Check the data manifest directly

```bash
python -m tinyllm.data check data/manifest.json
```

From the TinyLLM checkout. It reads `data/manifest.json` and every dataset, processed text,
tokenizer, tokenized bin, offset file and listed script it records, and prints either
`manifest OK: N files verified, schema 1` or one `FAIL` line per mismatch. The same check is
available as `python scripts/prep_corpus.py check`; the module form is the one chapter 14 shows.
It touches no model and no GPU.

### Train, evaluate and sample

```bash
python -m tinyllm.train --config configs/c11m.yaml --out_dir runs/c11m --device cuda:0 --data-dir data
python -m tinyllm.evaluate --config configs/c11m.yaml --ckpt runs/c11m/ckpt.pt --split val --data-dir data
python -m tinyllm.sample --config configs/c11m.yaml --ckpt runs/c11m/ckpt.pt --tokenizer data/tok2048.model --device cuda:0
```

These three are the README entry points, run from the TinyLLM checkout. `train` reads the YAML
config, `data/manifest.json`, the tokenizer model matching the config vocabulary and the tokenized
`train.bin`/`val.bin` split with its offsets; it writes `ckpt.pt`, `log.jsonl` and a copy of the
config as `config.yaml` in `--out_dir`. It prints `SDPA_BACKEND …`, `COMPILE on` when `--compile`
is passed, `CONFIG_HASH …`, `FINAL_LOSS …`, optionally `LOSS_EXCL_WARMUP …` and `VAL {…}`. A full
A-260K run takes roughly three hours on a 12 GB card (chapter 0); the 20-step smoke in chapter 9
uses a generated config, `--synthetic`, `--device cpu` and redirects stdout to a file; chapter 20's
D-26M lab adds `--steps 15250` and `--compile`. `evaluate` reads the config, the checkpoint, the
chosen `val` or `test` bin and offsets and the manifest metadata; it prints a JSON metrics object
(loss, perplexity and bits per byte among its fields) and, with `--report <path>`, writes a
markdown report with the header pins. `sample` reads the config, checkpoint and tokenizer, prints
a JSON payload containing the hashes, device, samples and optional memorisation probe, and with
`--out <path>` writes `samples.md`; `--max-new-tokens`, `--seed`, `--probe-train-bin`,
`--probe-n` and `--probe-samples` are its refinements. Chapters 1, 23 and 24 explain sampling and
the probe; chapters 13 and 31 explain why a test split is scored once.

### Benchmark throughput

```bash
python -m tinyllm.train --config configs/a260k.yaml --synthetic --out_dir runs/2025-07-15-throughput --steps 500 --device cuda:0
```

There is no `scripts/bench.py`; throughput is measured with the training command itself on
synthetic tokens, which removes data loading from the comparison. The reports use 500 steps for
the b1m and a260k throughput runs and 200 steps with and without `--compile` for the compile
comparison. The command reads only the config and writes the usual run directory under
`runs/`; its wall time comes from the run's log, not from a separate timer. Chapters 21 and 22
explain what the throughput and compile comparisons can and cannot show.

### Run the book's experiments

```bash
python3 experiments/E1_loss_decomposition.py
python3 experiments/E2_gradient_step.py
python3 experiments/E6_mask_loss.py
../TinyLLM/.venv/bin/python experiments/E3_base_continuation.py
../TinyLLM/.venv/bin/python experiments/E4_single_story_overfit.py
../TinyLLM/.venv/bin/python experiments/E5_template_render.py
../TinyLLM/.venv/bin/python experiments/E7_sft_contract.py
python3 experiments/E8_d26m_ladder.py
python3 experiments/E9_phase3_results.py
python3 experiments/E10_lora_ledger.py
python3 experiments/E11_pipeline_ledger.py
```

All eleven run from the book repository root. E1, E2 and E6 need only the standard library: E1
recombines the three loss bins of both era B reports and checks the sum against the reported
validation loss; E2 replays the four-word gradient step and asserts the hand-calculation values;
E6 replays the masked-loss toy and asserts the same. E3, E4 and E5 need the TinyLLM virtual
environment. E3 loads the archived C-11M checkpoint and prints a continuation per prompt with a
`PASS` or `DIFF` line against the recorded outputs in `facts/experiments/E3.md`; E4 trains a tiny
model on one story for 100 steps on CPU and prints the two losses before and after, reading
`data/processed/train.txt` and `val.txt`; E5 loads `data/tok2048.model` and prints the token ids and
pieces of a two-turn template. Each accepts `--tinyllm` to point at another checkout; E3 adds
`--device` and `--probs`, E4 adds `--trajectory`, and E5 adds `--model`. Chapters 4, 8, 11, 25, 26
and 28 explain them. None of E1, E2, E4, E5 or E6 needs a GPU; E3 defaults to CPU and only uses a
device when you pass one. E7 reads the manifest and the checklist config and checks the template,
the mask and the bar; E8–E11 need only the standard library: E8 recomputes the D-26M scale ladder,
E9 the Phase 3 selected arms, E10 the LoRA ledger and E11 the whole post-training pipeline's data
and products. Chapters 20, 22, 29, 30, 31, 39 and 40 explain them.

### Render the figures

```bash
python3 scripts/figures/build.py
python3 scripts/figures/build.py --check --quiet
```

From the book repository root. `build.py` reads `figures/masters/*.svg` or
`scripts/figures/fig_NN_k.py`, pairs each with `figures/labels/NN-k-slug.toml`, and writes the
committed `figures/<NN-k-slug>.{en,zh}.svg` files; it prints a line per rendered pair unless
`--quiet` is passed. With `--check` it renders in memory and compares bytes, which is the form
`verify.sh` runs. The label tables carry both languages and the gate's G8 check enforces the
glossary terms and the number-on-figure rule. Figure numbers are defined inside their chapters,
so the chapter that discusses a picture is the place to read its caption and argument.

## Common misreadings

**"Every lab is a tinyllm command."** The slogan on the chapter rows is a shorthand, not a literal
statement about the filesystem. Some labs are `python3 -c "…"` arithmetic over a report, some are
`python3 experiments/E*.py` scripts, some are book checks such as `bash scripts/verify.sh`, and the
data pipeline runs through `scripts/prep_corpus.py`. TinyLLM has no `tinyllm` console script; its
commands are `python -m tinyllm.train`, `.evaluate`, `.sample` and `.data`. The other surprise is
the missing benchmark script: there is no `scripts/bench.py`, so a table that says "bench" means a
`tinyllm.train --synthetic --steps …` run.

**"A command in the index is safe to run from anywhere."** Every command has a working directory,
a read set and a cost. The TinyLLM module commands need the TinyLLM checkout as cwd and its
virtual environment (or an equivalent Python with torch, numpy, PyYAML and sentencepiece); the
book scripts need the book repository root and, for `check-numbers.py`, the sibling `../TinyLLM`.
`git` is not a dependency of any command here. Cost separates them sharply: a full training run
writes a checkpoint and can take hours on a GPU, whereas E1, E2 and E6 are pure arithmetic and the
gate smoke is a tiny CPU run. A reader who pastes a training line expecting a quick test has
misread the task. Read the "reads" column before running, and pass `--synthetic` or `--device cpu`
only when you mean the smoke or benchmark case.

**"If the command exists, its output is already proven."** Gate G6 checks only that each
`python -m tinyllm.<name>` names a module that exists in the sibling package; it cannot prove that
the flags in a prose fence still match today's parser, and it does not run the book's experiments.
What pins the output is the second layer: the gate tests the template, the number markers, the
figure check and the build; `verify.sh` runs all of them and prints `VERIFY OK`; the reports and
`facts/experiments/E*.md` hold the recorded results each chapter quotes. The command index tells
you where a claim can be reproduced; the recorded evidence and the gate tell you it was reproduced
in this tree. A command that runs and prints a number is an observation, not by itself a
certificate — the same distinction chapter 15 draws for a config hash.

### Self-check

1. Why is there no command called `tinyllm` in this index, and what are the four `python -m`
   modules that TinyLLM actually exposes?
2. Which command checks that the committed figure files match their masters and label tables
   without rewriting them, and which script calls that command?
3. You want the throughput of a config without touching the dataset. Which command and which two
   flags do you use, and where do the reports get the wall time?
4. What does `python3 scripts/check-numbers.py --quiet` check, and what happens on a clone where
   the sibling `../TinyLLM` is missing?
5. Rank these from cheapest to most expensive and say why: `python3 experiments/E2_gradient_step.py`,
   `python3 experiments/E4_single_story_overfit.py`, a full `tinyllm.train` run on `c11m.yaml`.

## Evidence used in this appendix

| Quantity | Value | Source |
|---|---|---|
| command groups indexed | 8 | this appendix (verify book, verify TinyLLM, prepare corpus, data check, train/evaluate/sample, bench, experiments, figures) |
| TinyLLM executable modules | 4 | `tinyllm/{train,evaluate,sample,data}.py` (`__main__` blocks) |
| book experiment scripts | 6 | `experiments/E1_loss_decomposition.py` … `E6_mask_loss.py` |
| TinyLLM support scripts with a CLI | 4 | `scripts/{prep_corpus,make_tokenizer,export_bin}.py` plus `scripts/verify.sh` |
| gate self-test failure cases | 22 | `python3 scripts/gate.py --selftest` |
| book verify chain steps | 6 | `scripts/verify.sh` |
| full A-260K training time | about three hours on a 12 GB card | chapter 0; `reports/2024-05-25-a260k-baseline.md` |
