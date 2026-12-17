<!--
status: draft
kind: demo
evidence: PLAN.md §13.2 evidence floors; TinyLLM-plan PLAN §6; reports cited per chapter
-->

# Appendix G · ROUTE ledger

## The question

Which chapters of this book have not been run — and what exactly would have to exist in TinyLLM
before each of them could be called a measurement?

This appendix is the ledger behind the book's route chapters. It adds no measurement and runs no
training. It states the gate rule that binds a route chapter (G4), names the nine chapters the
plan calls R, prints for each one the claim it makes today, the evidence floor the plan sets, and
the artifact TinyLLM does not have; and it records, in plain words, why eight of those nine
chapters carry the badge `kind: demo` today while the ninth — chapter 38, written after this page
landed — carries `kind: route`. Every command in the lab
is read-only; both repositories are read where they stand.

## Intuition first

Picture the pegboard a builder hangs at the gate of a house site. The drawing lists a few dozen
rooms. Each finished room has a card with its own measurements on it: the ceiling height as built,
the window width as fitted, the date the plaster was checked. Each room that is not built yet has
a different card — a stub that names the room, names the drawing it comes from, and states the one
test the surveyor will run the day the walls exist. The board is not a wish list and it is not an
apology. It is the most honest object on the site, because it says the same true thing twice: this
room is not built, and this is what would prove that it is.

The book has such a board, and this page is it. Every chapter carries a badge in its front block —
`measured`, `demo` or `route`. A measured chapter has a number from a report or an experiment in
this repository standing behind its claim. A demo chapter's claim is settled by a command you can
run without training a model: a grep that returns zero, a manifest read, a pencil calculation, a
figure built from facts records. A route chapter has nothing run here at all: it is theory and
cited literature, it says so in its header paragraph, it is named on this page, and — this is the
part the gate enforces — it prints no number that a report or an experiment of this repository
measured.

Why a pegboard rather than a footnote? Because an unbuilt room is the easiest place in a book to
be vague. A sentence that cannot point at a measurement slides without warning from "the paper
reports" to "the model does", and the reader has no way to see the slide. The ledger removes it: it
prints the missing artifact by name, so a reader can check today whether the wall exists, and can
check a year from now whether it still does not.

## The formula

Let $c$ be a chapter, $\operatorname{kind}(c)$ the `kind` line of its front block, $K(c)$ the set
of `num:` markers in its text, and $G$ this appendix. The gate's rule G4, in its status
badge half, is one implication:

$$\operatorname{kind}(c) = \text{route} \\;\Longrightarrow\\; (c \in G) \\;\wedge\\; \forall k \in K(c):\\; \operatorname{kind}(k) \in \\{\text{literature}, \text{handcalc}\\}$$

Read the symbols. $\operatorname{kind}(c)$ is one of `measured`, `demo`, `route`; anything else
fails the same check before the implication is reached. $\operatorname{kind}(k)$ is the `kind`
field of the facts record a marker resolves to, and the two values that break the right-hand side
are `report` and `experiment`. So a chapter that declares itself a route chapter is bound twice:
the string test, that its slug appears on this page, and the number test, that no marker in it
resolves to a report or an experiment record. The gate reads each edition separately — `src/en`'s
route chapters must be named in the English appendix, `src/zh`'s in the Chinese one.

The gate's own words, in `scripts/gate.py`, function `g4_status`. The number test reads:

```python
if kind == "route":
    route_slugs[lang].append(slug)
    for key in MARKER_RE.findall(text):
        rec = numbers.get(key) or calcs.get(key)
        if rec is None:
            continue
        rk = str(rec.get("kind", "handcalc"))
        if rk in ("report", "experiment"):
            errs.append(f"G4: {lang}/{slug}: route chapter uses a {rk} number ({key})")
```

and the string test reads:

```python
text = read(appendix)
for slug in slugs:
    if slug not in text and slug.split("-", 1)[1] not in text:
        errs.append(f"G4: {lang}: route chapter {slug} is not in Appendix G")
```

Two details are worth reading out of those lines. First, the string test is loose: the appendix
passes it if it contains the slug, or the slug with its first hyphenated word dropped. A page that
happened to use the words "sft data comes from" would satisfy the gate by accident. That is why
this appendix prints every slug whole, in backticks, and why the ledger, not the gate, is the
thing a reader should trust. Second, the number test looks only at **markers**. A number typed
straight into prose is G3's business, and a number inside a fenced block is nobody's. The gate is
a mechanical reader: it enforces where a number came from, and the pegboard tells you what is
still missing.

The kinds differ in exactly one way:

| kind | what stands behind the chapter's claim | G4 |
|---|---|---|
| `measured` | a number from a dated report in the sibling checkout, or from one of this book's experiments | not checked |
| `demo` | a read-only command, a hand calculation, or a cited literature value; no training run | not checked |
| `route` | nothing run here: literature and theory only | chapter named here; no report or experiment marker |

Work one row of the ledger as an arithmetic example. Chapter 30 is the LoRA chapter. A rank-8
adapter on C-11M is {{num:lora.c11m.params}} parameters, {{num:lora.c11m.share}}% of the base
model's {{num:era_b.c11m.params}}; with AdamW's two moments the trainable state is
{{num:lora.c11m.total_mb}} MB against {{num:lora.full.total_mb}} MB for a full fine-tune. Every one
of those figures is a `handcalc` record in `facts/handcalc.toml`: pencil arithmetic over the
config. Under G4 a route chapter may carry them. What chapter 30 does not have is the number a
measurement would supply — the adapter's score on a held-out checklist beside the full
fine-tune's — because neither run exists. The arithmetic answers "how big is the adapter"; it
cannot answer "is rank 8 enough", and "enough" is the chapter's question.

### Why eight chapters say demo and chapter 38 says route

The plan calls these chapters R, and the plan's gate line says an R chapter must appear here and
must carry no report or experiment number. Both halves point the same way, and today the book
cannot satisfy the second half. Seven of the eight R chapters written before chapter 38 — 27, 29, 30, 31,
33, 36 and 37 — carry at least one marker that resolves to a `report` or `experiment` record: the
reserved row count, C-11M's parameter count and checkpoint size, the one-shot test bpb, the
memorisation probe. Those numbers are not wrong. They belong to Phase 1's measurements, and the
chapters borrow them to size the Phase 2 object — a dimension, not a result. But borrowing a
measured number is exactly what a route badge forbids. Declaring `kind: route` on any of those
seven would fail G4's number test; before this page existed it would have failed the string test
as well, since the gate refuses route chapters when Appendix G is missing, so `demo` was the only
kind available.

So the badge today is `demo` for those seven, and it is honest: they rest on cited literature, on
hand arithmetic, and on Phase 1 numbers used as dimensions. G4 does not bind them yet. One exception
stands out. Chapter 35's markers are hand calculations only, so on G4's number test alone it
could be declared `route` once this page lands; its front block keeps `demo`, and the ledger
records the difference. Chapter 35 is the first flip a later edition can make without waiting for
a run, and it is still a flip to make. Chapter 38, the ninth, was written after this page existed
and was written to the rule: its front block declares `kind: route`, it holds no report or
experiment marker, and its slug is printed below. Nothing else changed — chapters 27 to 37 still
borrow Phase 1 numbers as dimensions, and a borrowed number is still a report number.

### Badges and the first flip

D is `kind: demo`, M is `measured`, R is `route`.

| Chapter | Badge today | Floor would give | First flip available |
|---|---|---|---|
| 27 | D | M | a pair builder and an `sft` block in the manifest |
| 29 | D | M | an SFT report with the four lines |
| 30 | D | M | a LoRA arm scored on the checklist |
| 31 | D | M | a checklist report on the reserved rows |
| 33 | D | M | an RL report: policy, reference, reward model, critic |
| 35 | D | R, or M | `route` is a one-line edit today; M needs a rollout and a verifier |
| 36 | D | M | the last to flip: at least two layers with reports |
| 37 | D | M | a post-trained model to fail, and a probe per failure |
| 38 | R | M | an SFT report, a checklist, and the reserved rows scored |

A later edition flips these chapters on evidence, in one of two directions. A chapter whose floor
is built flips to `measured`: the report exists in `reports/`, its numbers get `kind = report`
records with a source path and a sha256, the `evidence` line names the report, and the prose
swaps its borrowed dimension for the new result. A chapter that is still unrun flips to `route`:
it must already say "not run here", it must hold no report or experiment marker, and it must be
named on this page — which is why the nine slugs are printed here in full. Chapter 38 is the
first chapter to declare `route`, on the day it was written; the flips above it wait for Phase 2,
and what Phase 2 runs is the thing the next section lists.

## Where to look in TinyLLM

The ledger's last column is a list of absences, and an absence is easier to check than a
presence. These are the paths a Phase 2 chapter would name, and what each holds today:

| Path | What it holds today | What the ledger is waiting for |
|---|---|---|
| `tinyllm/` | nine files: `__init__` and eight modules (`config`, `data`, `evaluate`, `lr`, `model`, `sample`, `tokenizer`, `train`) | `sft.py` — no file in the package mentions SFT, a reward, a preference, a verifier or a LoRA adapter |
| `scripts/` | `prep_corpus.py`, `make_tokenizer.py`, `export_bin.py`, `verify.sh` | `build_sft_data.py` |
| `configs/` | `a260k`, `b1m`, `c11m`, `d26m` and `exp/lr3e-4`, `exp/lr1e-3` | `sft-c11m.yaml` |
| `data/manifest.json` | schema 1: `dataset`, `total_rows`, `row_splits`, `reserved_rows_skipped`, `processed`, `tokenizers`, `scripts_sha256` | an `sft` block naming the pair file and its hash |
| `data/processed/` | `val.jsonl` and `test.jsonl` — one story per line, the text a template needs — plus the three text files | a pair file: prompt, response and mask |
| `tinyllm/evaluate.py` | `--split` accepts `val` or `test`; that is the whole of the scoring choice | a checklist mode, or a separate evaluator |
| `runs/archive/c11m-v0.1.pt` | present in the local checkout, untracked, beside its `.sha256` — the Phase 2 init | nothing; the checkpoint is the artifact Phase 2 does have |
| `README.md` | roadmap line: Phase 2 is future work, out of scope for v0.1 | a roadmap line with a report behind it |

Three of those absences deserve a sentence each. The first is `tinyllm/sft.py`: it is not a line
to add to an existing file, it is a trainer with the mask, the loop and the report header that
chapter 28's objective implies. The second is the preference pair: chapters 32 and 34 compute
Bradley–Terry and DPO losses on pairs they invent, and no pair file exists in the repository — not
one, in any format. The third is the template: `E5_template_render.py` in this book's
`experiments/` renders chapter 26's template, and nothing in TinyLLM mentions a chat template at
all, so the pair strings exist only once the builder writes them. Chapter 29's four report lines,
chapter 31's checklist and chapter 37's failure probe all read from those artifacts; none of them
can be half built.

Two things do exist and are worth naming, because together they make Phase 2 additive rather than
a rewrite: `train.py` accepts `--init-from` and loads weights only, with a fresh optimizer, and
`Llama.generate` takes `temperature`, `top_k` and `top_p`. The first is the start of the SFT run
the ledger is waiting for; the second is the sampler a group-relative rollout in chapter 35 would
need. Neither is a measurement, and neither is a reward.

### The ledger — nine R chapters

| Ch | Slug | What the book claims today | Evidence floor (PLAN §13.2; front block) | Missing from TinyLLM |
|---|---|---|---|---|
| 27 | `where-sft-data-comes-from` | Three pair sources — LIMA's {{num:lit.lima.examples}} curated examples, smol-smoltalk's {{num:lit.smoltalk.rows}} rows ({{num:lit.smoltalk.train}} train), template pairs derived from the corpus; licence and contamination filters; a Phase 2 proposal using corpus rows, with the {{num:splits.reserved.stories}} reserved rows held for evaluation | `— (literature)`; `kind: demo` | a pair builder; a pair file; an `sft` manifest block; the template as code |
| 29 | `what-a-real-sft-run-shows` | What an SFT log will show, and the four lines a Phase 2 report must print: SFT loss on pairs, SFT loss on held-out instructions, pretraining val loss before and after, and the mask behind each; forgetting as a reported gap | `— (literature)`; `kind: demo` | `tinyllm/sft.py`; `configs/sft-c11m.yaml`; any SFT report |
| 30 | `when-lora-is-enough` | Rank-8 adapter ledger: {{num:lora.c11m.params}} parameters, {{num:lora.c11m.share}}% of the base, {{num:lora.c11m.total_mb}} MB of trainable state against {{num:lora.full.total_mb}} MB; zero mentions of LoRA in the package; the contract names a full fine-tune | `— (literature)`; `kind: demo` | an adapter implementation, an adapter config, and a second SFT arm to compare |
| 31 | `evaluating-after-sft` | Two axes: the story ruler, and a {{num:eval.checklist.prompts}}-prompt checklist ({{num:eval.checklist.format}} format, {{num:eval.checklist.instruction}} instruction, {{num:eval.checklist.refusal}} refusal); contamination control; why val loss cannot judge instruction following | `— (literature)`; `kind: demo` | a checklist and its scorer; an SFT model to score; the {{num:splits.reserved.stories}} reserved rows materialised as prompts |
| 33 | `ppo-and-the-kl-leash` | Clip and KL toys by hand; four copies of the model in memory ({{num:ppo.four.mib}} MiB); nothing in the package matching PPO, reward, critic or advantage | `— (literature)`; `kind: demo` | policy, frozen reference, reward model and critic; any RL loop; preference pairs |
| 35 | `grpo-and-verifiable-rewards` | Group mean and spread by hand, advantages under two standard-deviation conventions, the flat group, three copies in memory ({{num:grpo.three.mib}} MiB); no verifier in the repository | `— (literature)`; `kind: demo` | a rollout loop, a verifier program, a trainer — the cheapest missing piece here is a `checker`, not a model |
| 36 | `the-post-training-map` | One loss plus one layer term; the mask decides which positions count (E6's ratio {{num:e6.ratio}}); the cost of each layer in copies of the model; distillation enters at layer 1 | `— (literature)`; `kind: demo` | every layer above SFT: no `sft.py`, no reward model, no verifier, no distillation code |
| 37 | `failure-modes-and-safety` | One loss, with no term for truth or obedience, produces the whole failure list; E4's drop {{num:fm.e4.drop}} against its rise {{num:fm.e4.rise}}; nine failure rows, four probeable today; the gap between validation and one-shot test bpb | `— (literature)`; `kind: demo` | a post-trained model to fail; probes for reward hacking, sycophancy, verbosity, over-refusal |
| 38 | `tinyllm-phase-2-route` | The route itself, planned: start from C-11M with `--init-from`, templated pairs from the corpus, a labels mask on the prompt, evaluation on the reserved rows, an `sft` block in the manifest; additive, no Phase 1 edit | `TinyLLM-plan` v1.10 §6; `kind: route` | all three files (`sft.py`, `build_sft_data.py`, `sft-c11m.yaml`) and the run that would make the other eight measurable |

The floors column is copied from the plan's chapter table, where every R chapter's floor is the
single word "literature" until an artifact exists. That is the whole contract of the ledger: an R
chapter is a chapter whose floor cell is empty, and the cell fills the day a report lands.

## The lab

Three read-only commands from the TinyLLM checkout, then one from the book directory. The first
counts the words the post-training chapters are about:

```bash
grep -rnEi '\b(sft|reward|preference|checker|verifier|ppo|dpo|grpo|lora|adapter|critic|advantage)\b' tinyllm/ configs/ tests/ --include='*.py' --include='*.yaml' | wc -l
```

It prints `0`. The second asks for the three files the ledger says are missing:

```bash
for f in tinyllm/sft.py scripts/build_sft_data.py configs/sft-c11m.yaml; do test -e "$f" && echo "present $f" || echo "absent $f"; done
```

It prints three absent lines:

```text
absent tinyllm/sft.py
absent scripts/build_sft_data.py
absent configs/sft-c11m.yaml
```

The third reads the manifest and reports the schema, whether an `sft` block exists, the reserved
range and the skipped count:

```bash
python3 -c "import json; m=json.load(open('data/manifest.json')); print(m['schema'], 'sft' in m, m['row_splits']['reserved'], m['reserved_rows_skipped'])"
```

```text
1 False [5000, 10000] 5000
```

Now the ledger rebuilt from the book itself. This command reads the front block of each of the
nine slugs that exists, and counts the distinct markers in it that resolve to a report or an
experiment record:

```bash
python3 -c "import re,pathlib,tomllib;s='27 29 30 31 33 35 36 37 38'.split();n={r['key']:r for r in tomllib.loads(open('facts/numbers.toml').read())['number']};[print(c, re.search(r'kind: (\w+)',t:=next(pathlib.Path('src/en').glob(c+'-*/index.md')).read_text()).group(1), sum(1 for k in set(re.findall(r'\{\{num:([^}]+)\}\}',t)) if n.get(k,{}).get('kind') in ('report','experiment'))) for c in s if next(pathlib.Path('src/en').glob(c+'-*/index.md'), None)]"
```

```text
27 demo 1
29 demo 3
30 demo 2
31 demo 10
33 demo 1
35 demo 0
36 demo 1
37 demo 13
38 route 0
```

Read the third column against G4. The first eight are `demo`: seven carry at least one report or
experiment marker and chapter 35 carries none. The ninth line is chapter 38, a `route` with a `0`
at the end — the pair G4 requires, and anything else there would be a gate error, not a style
question. The exercise is to take one row — say 31, the
checklist chapter — and write on paper the header of the report that would empty its cell: config
hash, manifest sha256, tokenizer sha256, checkpoint sha256, the split it was scored on, and the
mask. Anything you cannot fill is a fact the ledger is still missing.

## Three common misreadings

**"A route chapter admits it ran nothing, so its numbers need no audit."** The admission is what
makes the numbers worth auditing. A route chapter may print literature values and hand
calculations and nothing else; G4 checks that mechanically, and the ledger names the floor. What
the badge buys is permission to say "not run here" in the first paragraph — not permission to
quote a measurement from another chapter as though it were a result.

**"The ledger lists what the book failed to measure, and a better draft would measure it."**
Nothing on the pegboard can be fixed by writing. The missing column is an artifact in the
sibling checkout — a module, a config, a pair file, a report — and the book cannot manufacture it
by arguing harder. The book's job is to name the artifact, so that on the day it appears a reader
can check the claim instead of taking the chapter's word.

**"`kind` is a label; flipping it is a one-word edit."** Flipping a chapter to `route` means it
already says "not run here" and holds no report or experiment marker — and the lab's third column
shows that seven of the nine hold one. Flipping to `measured` is the opposite edit: the report
must exist, the number records must be `report` records with a sha256, and the `evidence` line
must name the report. A badge is a claim about a record in `facts/`, not a word about the
author's confidence.

### Self-check

1. State G4 in one sentence, and say which of its two halves the slugs on this page satisfy and
   which a chapter's own markers satisfy.
2. Why does chapter 30 carry a report-kind marker when its evidence line says "literature"? Name
   one such marker and the number it prints.
3. Chapter 35 prints no report or experiment marker today. What would stop a later edition from
   declaring it `route`, and what would still be missing from TinyLLM after that edit?
4. A chapter's floor cell in the plan reads `— (literature)`. What has to appear in `reports/`
   before the cell can be replaced, and what goes into the front block on that day?
5. Name the three files the Phase 2 contract adds, and the two mechanisms TinyLLM already has that
   Phase 2 relies on.

## Evidence used in this appendix

| Quantity | Value | Source |
|---|---|---|
| LIMA curated examples | {{num:lit.lima.examples}} | Zhou et al. 2023; chapter 27 |
| smol-smoltalk rows / train rows | {{num:lit.smoltalk.rows}} / {{num:lit.smoltalk.train}} | HuggingFaceTB/smol-smoltalk dataset card; chapter 27 |
| reserved rows held for Phase 2 | {{num:splits.reserved.stories}} | `reports/2026-03-21-splits.md`; chapter 13 |
| C-11M parameters | {{num:era_b.c11m.params}} | `reports/2026-04-25-c11m.md`; chapter 20 |
| LoRA rank-8 adapter / share | {{num:lora.c11m.params}} / {{num:lora.c11m.share}}% | `facts/handcalc.toml`; chapter 30 |
| adapter state / full fine-tune state | {{num:lora.c11m.total_mb}} MB / {{num:lora.full.total_mb}} MB | `facts/handcalc.toml`; chapter 30 |
| checklist prompts (format / instruction / refusal) | {{num:eval.checklist.prompts}} ({{num:eval.checklist.format}} / {{num:eval.checklist.instruction}} / {{num:eval.checklist.refusal}}) | `facts/handcalc.toml`; chapter 31 |
| E6 masked-mean ratio | {{num:e6.ratio}} | `facts/handcalc.toml`; chapter 28 |
| four copies / three copies of C-11M | {{num:ppo.four.mib}} / {{num:grpo.three.mib}} MiB | `facts/handcalc.toml`; chapters 33, 35 |
| E4 drop / rise | {{num:fm.e4.drop}} / {{num:fm.e4.rise}} | `facts/handcalc.toml`; chapter 37 |
| one-shot validation/test gap | {{num:test.c11m.bpb_delta}} | `reports/2026-11-07-test-once.md`; chapter 31 |