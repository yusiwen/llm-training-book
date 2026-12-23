<!--
status: draft
kind: demo
evidence: PLAN.md §13.2 evidence floors; TinyLLM-plan PLAN §6, §13, §14; reports cited per chapter
-->

# Appendix G · ROUTE ledger

## The question

Which chapters of this book still wait on a run or a report — and what exactly had to exist in
TinyLLM before each of them could be called a measurement?

This appendix is the ledger behind the book's nine R chapters. It adds no measurement and runs no
training. It states the gate rule that binds a route chapter (G4), notes that no chapter carries
the `kind: route` badge in this edition anymore, names the nine chapters the plan calls R, prints
for each one its status today and what is still missing, and records why four of them — 27, 29,
31 and 38 — flipped to `kind: measured` when the Phase 2 artifacts and reports landed, while the
five that need preference or RL work still carry `kind: demo`. Every command in the lab is
read-only; both repositories are read where they stand.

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
measured. Chapter 38 wore that badge until the Phase 2 run landed; it now wears `measured`, and
the ledger keeps the row so the change stays legible.

Why a pegboard rather than a footnote? Because an unbuilt room is the easiest place in a book to
be vague. A sentence that cannot point at a measurement slides without warning from "the paper
reports" to "the model does", and the reader has no way to see the slide. The ledger removes it: it
prints the missing artifact by name, so a reader can check today whether the wall exists, and can
check a year from now whether it still does not.

## The formula

Let $c$ be a chapter, $\operatorname{kind}(c)$ the `kind` line of its front block, $K(c)$ the set
of `num:` markers in its text, and $G$ this appendix. The gate's rule G4, in its status badge
half, is one implication:

$$\operatorname{kind}(c) = \text{route} \\;\Longrightarrow\\; (c \in G) \\;\wedge\\; \forall k \in K(c):\\; \operatorname{kind}(k) \in \\{\text{literature}, \text{handcalc}\\}$$

Read the symbols. $\operatorname{kind}(c)$ is one of `measured`, `demo`, `route`; anything else
fails the same check before the implication is reached. $\operatorname{kind}(k)$ is the `kind`
field of the facts record a marker resolves to, and the two values that break the right-hand side
are `report` and `experiment`. So a chapter that declares itself a route chapter is bound twice:
the string test, that its slug appears on this page, and the number test, that no marker in it
resolves to a report or an experiment record. The gate reads each edition separately — `src/en`'s
route chapters must be named in the English appendix, `src/zh`'s in the Chinese one. With zero
route chapters today both lists are empty, so G4's loop passes vacuously; the rule still stands
for any future edition that re-declares a route.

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

### Badges today

D is `kind: demo`, M is `measured`, R is `route`. No chapter is R today.

| Chapter | Badge today | What flipped it, or what it still waits for |
|---|---|---|
| 27 | M | pair builder, pair files, manifest `sft` block, template v1 as code |
| 29 | M | eight SFT reports with the held-out pair loss, val bpb / Δ_forget and the checklist table |
| 30 | D | a LoRA arm scored on the checklist (Phase 2 is a full fine-tune) |
| 31 | M | 12-item checklist scored on every SFT run, plus the held-out pair ruler |
| 33 | D | an RL report: policy, reference, reward model, critic |
| 35 | D | a rollout loop and a verifier program; its markers are hand calculations only, so `route` remains a legal edit if a later edition wants it |
| 36 | D | the last to flip: at least the preference and RL layers with reports |
| 37 | D | a preference/RL-trained model to fail, and a probe per failure |
| 38 | M | the SFT reports, checklist and D-26M ladder behind its numbers |

A chapter whose floor is built flips to `measured`: the report exists in `reports/`, its numbers
get `kind = report` or `kind = experiment` records with a source path and a sha256, the `evidence`
line names the source, and the prose swaps its borrowed dimension for the new result. That is what
happened to 27, 29, 31 and 38: the reserved row count is no longer a borrowed dimension but the
held-out pair count, and chapter 38's route became a measured chapter once the three files and
their runs existed. The remaining five wait for the preference and RL layers; their prose says so
in its header paragraph, and G4 does not bind them.

## Where to look in TinyLLM

The ledger's last column is a list of absences, and an absence is easier to check than a
presence. Phase 2 filled the SFT side; the preference and RL side is still empty:

| Path | What it holds today | What the ledger is still waiting for |
|---|---|---|
| `tinyllm/` | ten files: `__init__` and nine modules (`config`, `data`, `evaluate`, `lr`, `model`, `sample`, `sft`, `tokenizer`, `train`) | reward model, preference loss, verifier, RL loop — a search for `reward`, `preference`, `checker`, `verifier`, `ppo`, `dpo`, `grpo`, `lora`, `adapter`, `critic`, `advantage` returns 0 |
| `scripts/` | `prep_corpus.py`, `make_tokenizer.py`, `export_bin.py`, `build_sft_data.py`, `verify.sh` | a preference-pair builder or verifier script |
| `configs/` | `a260k`, `b1m`, `c11m`, `d26m`, `d26m-2b`, `exp/lr3e-4`, `exp/lr1e-3`, and seven `sft-*.yaml` (including `sft-checklist.yaml`) | preference/RL configs |
| `data/manifest.json` | schema 1: `dataset`, `total_rows`, `row_splits`, `reserved_rows_skipped`, `processed`, `tokenizers`, `scripts_sha256`, and an `sft` block with template version, hashes, pair counts and the `variants["100k"]` build | an `rl` or `preference` block |
| `data/processed/` | `val.jsonl` and `test.jsonl` (one story per line), the three text files, plus `sft_train.jsonl`, `sft_heldout.jsonl`, `sft_train_100k.jsonl`, `sft_dev_100k.jsonl`, `sft_heldout_100k.jsonl` | preference pairs, reward-model data |
| `tinyllm/evaluate.py` | `--split` accepts `val` or `test`; the instruction rulers live in `tinyllm/sft.py` | a scorer for preference outputs |
| `runs/archive/c11m-v0.1.pt` | present in the local checkout, untracked, beside its `.sha256` — the Phase 2 init | nothing; it was the starting point |
| `README.md` | Phase 2 section: pair builder, SFT module, v0.2.0; later v0.3.0 with D-26M 2B meeting the bar | a roadmap line for preference/RL layers |

Two things that already existed made Phase 2 additive rather than a rewrite: `train.py` accepts
`--init-from` and loads weights only, with a fresh optimizer, and `Llama.generate` takes
`temperature`, `top_k` and `top_p`. The first is the start of the SFT runs the ledger was waiting
for; the second is the sampler a group-relative rollout in chapter 35 would need. Neither is a
measured result by itself, and neither is a reward.

### The ledger — nine R chapters

| Ch | Slug | What the book claims today | Evidence floor (PLAN §13.2; front block) | Missing from TinyLLM |
|---|---|---|---|---|
| 27 | `where-sft-data-comes-from` | Three pair sources — LIMA's {{num:lit.lima.examples}} curated examples, smol-smoltalk's {{num:lit.smoltalk.rows}} rows ({{num:lit.smoltalk.train}} train), corpus-derived template pairs; licence and contamination filters; built pairs {{num:sft.data.pairs20k}} / {{num:sft.data.pairs100k}}, held-out {{num:sft.data.heldout_pairs}} from the reserved rows | `reports/2026-12-24-sft-bins.md`, `E7`; `kind: measured` | nothing on the SFT side; preference pairs and RL data still absent |
| 29 | `what-a-real-sft-run-shows` | What real SFT runs show: training loss falls ({{num:sft.r0.first_loss}} → {{num:sft.r0.final_loss}}), held-out pair loss is the verdict ({{num:sft.r0.heldout}} → {{num:sft.s2.heldout}}), val bpb / Δ_forget and the checklist are printed with the mask | eight SFT reports; `kind: measured` | nothing on the SFT side; the base checkpoint's checklist column is still unrun |
| 30 | `when-lora-is-enough` | Rank-8 adapter ledger: {{num:lora.c11m.params}} parameters, {{num:lora.c11m.share}}% of the base, {{num:lora.c11m.total_mb}} MB of trainable state against {{num:lora.full.total_mb}} MB; zero mentions of LoRA in the package; the contract names a full fine-tune | `— (literature)`; `kind: demo` | an adapter implementation, an adapter config, and a second SFT arm to compare |
| 31 | `evaluating-after-sft` | Two axes: the story ruler and the {{num:eval.checklist.prompts}}-item checklist ({{num:eval.checklist.format}} format, {{num:eval.checklist.instruction}} instruction, {{num:eval.checklist.off_distribution}} off-distribution); held-out pair loss; contamination control | `reports/2026-12-24-sft-bins.md`, `configs/sft-checklist.yaml`, `E7`; `kind: measured` | base-model checklist column; the SFT side is built and scored ({{num:sft.checklist.pass_rows}}) |
| 33 | `ppo-and-the-kl-leash` | Clip and KL toys by hand; four copies of the model in memory ({{num:ppo.four.mib}} MiB); nothing in the package matching PPO, reward, critic or advantage | `— (literature)`; `kind: demo` | policy, frozen reference, reward model and critic; any RL loop; preference pairs |
| 35 | `grpo-and-verifiable-rewards` | Group mean and spread by hand, advantages under two standard-deviation conventions, the flat group, three copies in memory ({{num:grpo.three.mib}} MiB); no verifier in the repository | `— (literature)`; `kind: demo` | a rollout loop, a verifier program, a trainer — the cheapest missing piece here is a `checker`, not a model |
| 36 | `the-post-training-map` | One loss plus one layer term; the mask decides which positions count (E6's ratio {{num:e6.ratio}}); the cost of each layer in copies of the model; layer 1 has a module and a report | `— (literature)`; `kind: demo` | every layer above SFT: no reward model, no verifier, no distillation code |
| 37 | `failure-modes-and-safety` | One loss, with no term for truth or obedience, produces the whole failure list; E4's drop {{num:fm.e4.drop}} against its rise {{num:fm.e4.rise}}; nine failure rows, with SFT evidence for overfitting and off-distribution | `— (literature)`; `kind: demo` | a preference/RL-trained model to fail; probes for reward hacking, sycophancy, verbosity |
| 38 | `tinyllm-phase-2-route` | What Phase 2 built and measured: contract files, template v1, mask boundary, first run R0, the D-26M ladder, S1 and S2, the bar {{num:sft.bar.target}} met at {{num:sft.s2.reduction}}% | SFT reports plus `E7`/`E8`; `kind: measured` | nothing for Phase 2; the preference and RL layers remain future chapters |

The floors column is copied from the plan's chapter table; each cell fills the day a report lands.

## The lab

Three read-only commands from the TinyLLM checkout, then one from the book directory. The first
counts the post-training words above SFT (SFT itself exists, so it is excluded):

```bash
grep -rnEi '\b(reward|preference|checker|verifier|ppo|dpo|grpo|lora|adapter|critic|advantage)\b' tinyllm/ configs/ tests/ --include='*.py' --include='*.yaml' | wc -l
```

It prints `0`. The second asks for the three Phase 2 files:

```bash
for f in tinyllm/sft.py scripts/build_sft_data.py configs/sft-c11m.yaml; do test -e "$f" && echo "present $f" || echo "absent $f"; done
```

It prints three present lines:

```text
present tinyllm/sft.py
present scripts/build_sft_data.py
present configs/sft-c11m.yaml
```

The third reads the manifest and reports the schema, whether an `sft` block exists, the reserved
range and the skipped count:

```bash
python3 -c "import json; m=json.load(open('data/manifest.json')); print(m['schema'], 'sft' in m, m['row_splits']['reserved'], m['reserved_rows_skipped'])"
```

```text
1 True [5000, 10000] 5000
```

Now the ledger rebuilt from the book itself. This command reads the front block of each of the
nine slugs and counts the distinct markers in it that resolve to a report or an experiment record:

```bash
python3 -c "import re,pathlib,tomllib;s='27 29 30 31 33 35 36 37 38'.split();n={r['key']:r for r in tomllib.loads(open('facts/numbers.toml').read())['number']};[print(c, re.search(r'kind: (\w+)',t:=next(pathlib.Path('src/en').glob(c+'-*/index.md')).read_text()).group(1), sum(1 for k in set(re.findall(r'\{\{num:([^}]+)\}\}',t)) if n.get(k,{}).get('kind') in ('report','experiment'))) for c in s if next(pathlib.Path('src/en').glob(c+'-*/index.md'), None)]"
```

```text
27 measured 12
29 measured 61
30 demo 2
31 measured 20
33 demo 1
35 demo 0
36 demo 4
37 demo 19
38 measured 67
```

Read the table against the badges. Four chapters — 27, 29, 31 and 38 — are `measured` and carry
report or experiment markers; the five that remain are `demo`: 30, 33, 36 and 37 carry report
markers from Phase 1 dimensions, and chapter 35 carries none. No row is `route`: the route badge
has an empty set this edition, and G4's string test has nothing to look up. The exercise is to
take one row that is still `demo` — say 33, the PPO chapter — and write on paper the header of the
report that would empty its cell: config hash, manifest sha256, tokenizer sha256, checkpoint
sha256, the split it was scored on, and the mask.

## Common misreadings

**"No chapter is a route chapter anymore, so the ledger and G4 can be retired."** The rule is what
kept the badge honest while it existed, and the same mechanism protects the next chapter that has
to say "not run here": if an author tries to wear `route` while quoting a report number, G4 fails
the build, and the ledger is the page that must name the slug. The five `demo` chapters above
still borrow Phase 1 numbers as dimensions; a borrowed number is still a report number.

**"The ledger lists what the book failed to measure, and a better draft would measure it."**
Nothing on the pegboard can be fixed by writing. The missing column is an artifact in the
sibling checkout — a module, a config, a pair file, a report — and the book cannot manufacture it
by arguing harder. Chapter 38 changed its row only because files and runs appeared in `TinyLLM`;
the remaining five rows wait for code that does not exist yet.

**"`kind` is a label; flipping it is a one-word edit."** Flipping a chapter to `measured` means
the report must exist, the number records must be `report` or `experiment` records with a sha256,
the `evidence` line must name the report, and the prose must print the measured result rather
than a borrowed dimension. That is why 27, 29, 31 and 38 moved — four chapters, dozens of new
records, eight reports — and why 30, 33, 35, 36 and 37 did not. A badge is a claim about a record
in `facts/`, not a word about the author's confidence.

### Self-check

1. State G4 in one sentence, and say which of its two halves would apply if a later edition
   re-declared chapter 35 or 37 as `route`.
2. Why does chapter 30 still carry a report-kind marker when its evidence line says
   "literature"? Name one such marker and the number it prints.
3. Chapter 35 prints no report or experiment marker today. What would stop a later edition from
   declaring it `route`, and what would still be missing from TinyLLM after that edit?
4. Four chapters flipped to `measured` in this edition. Name the report or experiment behind each,
   and what had to exist in TinyLLM's manifest for chapters 27 and 31 to flip.
5. Name the three files the Phase 2 contract adds, and the two mechanisms TinyLLM already had
   that Phase 2 relied on.

## Evidence used in this appendix

| Quantity | Value | Source |
|---|---|---|
| LIMA curated examples | {{num:lit.lima.examples}} | Zhou et al. 2023; chapter 27 |
| smol-smoltalk rows / train rows | {{num:lit.smoltalk.rows}} / {{num:lit.smoltalk.train}} | HuggingFaceTB/smol-smoltalk dataset card; chapter 27 |
| reserved rows held for Phase 2 | {{num:splits.reserved.stories}} | `reports/2026-03-21-splits.md`; chapter 13 |
| built pairs / held-out pairs from reserved rows | {{num:sft.data.pairs20k}} / {{num:sft.data.pairs100k}}; {{num:sft.data.heldout_pairs}} | `data/manifest.json`; `experiments/E7_sft_contract.py`; chapter 27 |
| checklist pass rows | {{num:sft.checklist.pass_rows}} | the SFT reports; chapter 31 |
| C-11M parameters | {{num:era_b.c11m.params}} | `reports/2026-04-25-c11m.md`; chapter 20 |
| LoRA rank-8 adapter / share | {{num:lora.c11m.params}} / {{num:lora.c11m.share}}% | `facts/handcalc.toml`; chapter 30 |
| adapter state / full fine-tune state | {{num:lora.c11m.total_mb}} MB / {{num:lora.full.total_mb}} MB | `facts/handcalc.toml`; chapter 30 |
| checklist prompts (format / instruction / off-distribution) | {{num:eval.checklist.prompts}} ({{num:eval.checklist.format}} / {{num:eval.checklist.instruction}} / {{num:eval.checklist.off_distribution}}) | `configs/sft-checklist.yaml`; `facts/handcalc.toml`; chapter 31 |
| E6 masked-mean ratio | {{num:e6.ratio}} | `facts/handcalc.toml`; chapter 28 |
| four copies / three copies of C-11M | {{num:ppo.four.mib}} / {{num:grpo.three.mib}} MiB | `facts/handcalc.toml`; chapters 33, 35 |
| E4 drop / rise | {{num:fm.e4.drop}} / {{num:fm.e4.rise}} | `facts/handcalc.toml`; chapter 37 |
| one-shot validation/test gap | {{num:test.c11m.bpb_delta}} | `reports/2026-11-07-test-once.md`; chapter 31 |
