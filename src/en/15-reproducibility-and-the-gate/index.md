<!--
status: draft
kind: demo
evidence: 2026-11-07 gate report
-->

# 15 · Reproducibility and the gate

## The question

A number in this book was produced from a commit, a config and a data file on somebody else's
machine. What has to be pinned for you to be able to re-run it — and what does the project check
before it believes any new number at all?

## Intuition first

Think of a recipe someone cooked and published. To cook the same dish you need four things pinned:
the ingredient list (how much of what), the bag the flour came in, the knife (a coarse chop and a
fine one are different recipes), and the order things go into the pan. Change any one of those and
you have cooked something else, even if every instruction looked identical.

A training run is pinned the same way. The **config** says how big the model is and how it learns:
width, depth, vocabulary, batch, learning rate, number of steps. The **data manifest** says which
bytes of text were read and records a sha256 for every file written from them. The **tokenizer**
decides where one token ends and the next begins, so a different tokenizer is a different recipe on
the same text. And the **seed** is the order things go into the pan: the initial weights, the
dropout masks, the document shuffle and the random crop inside a story all come from it. Pin those
four and a run is an experiment; leave any of them out and it is an anecdote.

Before anything is served, a kitchen runs a checklist, and in this project the checklist is one
script. `scripts/verify.sh` is the gate. It does three things in order — a style check, the test
suite, and a tiny training run done twice — and it stops at the first link that fails. Figure 15-1
is the chain, with the failure each link catches written under it.

<figure>
{{#include ../../../figures/15-1-the-gate.en.svg}}
</figure>

Figure 15-1 · the gate as a chain — lint, the test suite ({{num:gate.v0_1.tests_passed}} passed,
{{num:gate.v0_1.tests_skipped}} skipped), the determinism smoke (final loss
{{num:gate.v0_1.smoke_loss}} in {{num:gate.v0_1.wall_seconds}} s), the run's config hash, and the
report; under each link, what a failure looks like

The numbers on that figure are the v0.1 gate's, from `reports/gate-v0.1.md`: on a fresh clone the
gate ran in {{num:gate.v0_1.wall_seconds}} seconds of CPU wall time, `pytest` reported
{{num:gate.v0_1.tests_passed}} passed and {{num:gate.v0_1.tests_skipped}} skipped, and the two
smoke runs finished on the same loss, {{num:gate.v0_1.smoke_loss}}, before printing `VERIFY OK`.
One row of the gate report's checklist is that sentence; the rest of this chapter unpacks it.

**The four pins, one at a time.** The config hash is the shortest to state. `Config.config_hash` is
the SHA-256 of the config serialised as JSON with sorted keys and no spaces, so two configs that
differ in a single field cannot share it. `tinyllm/train.py` prints a `CONFIG_HASH` line at the end
of a run, and the reports quote that hash in their headers. It is not a claim that the run was
good; it is a claim that the run was *this* shape.

The manifest sha256 works the other way round: a report names the manifest, the manifest names
every artifact and its own sha256, and `verify_manifest` re-hashes each file before a run. A
truncated `val.bin` or a re-tokenised stream therefore cannot masquerade as the frozen one — the
chain of hashes stops at the first file that changed. The tokenizer sha256 is the same idea applied
to the vocabulary: the manifest's `tokenizers` block records a hash for `tok512.model` and
`tok2048.model`, and the training command can take a tokenizer hash explicitly (`--tokenizer-sha`)
or compute it from the file it loads. A checkpoint carries the tokenizer hash it was trained with,
and loading it as a base for another run refuses a mismatch instead of silently pairing two
vocabularies.

The seed is the pin a reader is most likely to skip, because it is one integer in a config file.
`TrainConfig.seed` defaults to {{num:era_a.a260k.seed}} and every checked-in config sets it;
`seed_everything` seeds Python's `random`, NumPy and PyTorch (and the CUDA generators when present)
before the model is built. One level down, `DocumentSampler` takes the same number as its
`base_seed` and derives `base_seed + epoch` for each epoch's shuffle, which is why chapter 14's
windows are reproducible too. Because the seed is a field of the config, it is already inside the
config hash; the 2026 reports also print it on their config line (`seed 1234`), and the smoke the
gate writes carries `seed: 0` in its own yaml. A reader who wants the same batches, the same
dropout masks and the same initial weights needs the same integer.

**The gate as a chain.** Step one of `scripts/verify.sh` is `ruff check tinyllm tests` — a linter,
not a formatter. What it catches is the failure that looks like nothing: an unused import, a name
that is not defined until the branch nobody runs, a syntax slip in a test file. It fails in under a
second and the script stops, so no later step runs on a tree whose Python does not parse. Step two
is `pytest -q tests`. What it catches is a broken invariant: a parameter count that no longer
matches the closed-form ledger (chapter 7), a config hash that stops moving when a field changes
(chapter 19), the four row ranges of the split, the bpb arithmetic of chapter 6. Step three is the
part that is easy to mistake for a leftover: a twenty-step run of a tiny model on synthetic tokens
with seed 0, executed **twice**, whose two `FINAL_LOSS` lines must be finite and agree to within
{{num:gate.tolerance}}. What it catches is the change that leaves every unit test green and still
moves the arithmetic: a different reduction order in the loss, an optimizer step taken in the wrong
place, a masking bug that only shows once two steps interact.

The gate's arithmetic is quoted in the formula section; its history is worth one paragraph. The
same three steps ran in the era A gate report of 2024-06-22: {{num:era_a.gate.tests}} tests in
{{num:era_a.gate.wall_seconds}} s, with the smoke at {{num:era_a.gate.smoke_loss}}. Two years and
many commits later, the v0.1 clean-clone gate reports {{num:gate.v0_1.tests_passed}} tests in
{{num:gate.v0_1.wall_seconds}} s with the smoke at {{num:gate.v0_1.smoke_loss}} — the same digits to
the sixth decimal place. The test count grew because the project did; the timing moved because it
is a different CPU. The loss did not move, and that is the point: a tiny model, a fixed seed and a
fixed stack of arithmetic are the instrument the project keeps steady while everything else changes
around them. The number is by itself evidence that the training path still computes what it
computed before.

**What the gate does not cover.** The gate pins the machine and the code; it says nothing about the
ruler. Chapter 13's discipline is the other half: the test rows were scored once, in the report of
2026-11-07 — A-260K at {{num:test.a260k.bpb}} bpb and C-11M at {{num:test.c11m.bpb}} — and rows
5,000–9,999, the {{num:splits.reserved.stories}} reserved rows, were counted and skipped so that a
later phase still has a block of stories nobody has read. A gate that proves the code is
reproducible cannot prove the exam was fair; an exam that is fair cannot prove the code still
computes the same loss. You need both, and they are separate habits: one is a script, the other is
a rule about what you allow yourself to look at.

## The formula

The gate is a conjunction: it passes only when every earlier step passed and the last step's two
numbers agree. Writing $r$ for the style check's exit code, $p$ for `pytest`'s exit code, and
$L_1, L_2$ for the two smoke runs' final losses in nats per token, the condition that prints
`VERIFY OK` is

$$ \text{VERIFY OK} \iff (r = 0) \wedge (p = 0) \wedge (|L_1 - L_2| < 10^{-6}) $$

with one more condition in the script itself: both $L_1$ and $L_2$ must be finite, because two
`nan`s would otherwise satisfy nothing or everything depending on how the comparison was written.
Work the v0.1 numbers: both runs printed {{num:gate.v0_1.smoke_loss}}, so $|L_1 - L_2| =$
{{num:gate.smoke.diff}}, which is less than the tolerance {{num:gate.tolerance}}. The script's own
line is the assertion `assert abs(a - b) < 1e-6`; note that it is strict. A difference of exactly
{{num:gate.tolerance}} — one unit in the sixth decimal place of the printed loss — would fail,
and that unit is the whole width of the allowance: the two runs must print the same six digits.

The other half of the gate is not a tolerance but an identity, and it needs no unit: the config
hash is the SHA-256 of the config's dictionary serialised as JSON with sorted keys and compact
separators, so it has no magnitude — the only question it answers is "same or different". The
hash comparison is exact because bytes are bytes; the smoke's comparison carries a tolerance
because floating-point addition is not associative. That difference is why the chain needs both a
literal check and a tolerance check, and the five lines that compute the hash are quoted in the
next section.

## Where to look in TinyLLM

The hash is a five-line property of `Config` in `tinyllm/config.py`:

```python
@property
def config_hash(self) -> str:
    blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
```

`to_dict()` is `asdict(self)`, so every field that has a dataclass default is in the hashed
dictionary too. That is a detail with a visible consequence: the 2024 reports print
`e5f43981…` for `configs/a260k.yaml`, and the 2026-04-18 report prints `b625f24b…` for the same
file, because `tinyllm/config.py` gained a field since — `grad_accum`, added with gradient
accumulation. Delete that one key from today's serialisation and the hash returns to `e5f43981…`.
The hash therefore pins a *resolved* config, schema included, which is the honest meaning of a
config hash and the reason a report's hash is only comparable to runs made with the same code.

`tinyllm/train.py` is where the pins are taken. `seed_everything(cfg.train.seed)` runs before the
model is built; `seed_everything` seeds `random`, `np.random`, `torch.manual_seed` and, when a CUDA
device is available, `torch.cuda.manual_seed_all`. Near the end of `main`, the run prints
`CONFIG_HASH` and `FINAL_LOSS`, and `save_checkpoint` stores `config_hash`, `manifest_sha256` and
`tokenizer_sha256` beside the weights. When the run is not synthetic, it hashes `data/manifest.json`
itself and the tokenizer file it loads; `--manifest-sha` and `--tokenizer-sha` let a caller pass
values checked elsewhere. `init_from_checkpoint` compares a checkpoint's saved tokenizer hash with
the expected one and raises `ValueError("init_from checkpoint tokenizer_sha256 mismatch")` — a
refusal, not a warning.

`scripts/verify.sh` is short enough to read in one sitting. The branch that matters on a fresh clone
is step two, because it decides what "all tests passed" means when the data files are not there:

```bash
if [ -f data/processed/train.txt ]; then
  "$PY" -m pytest -q tests
else
  echo "(data split not downloaded; skipping data-artifact hash test)"
  "$PY" -m pytest -q tests -k "not test_manifest_hashes_verify"
fi
```

The script writes its own `smoke.yaml` (width 64, two layers, vocabulary 128, batch 4, block 64,
twenty iterations, seed 0) and runs `tinyllm.train` on synthetic tokens on CPU twice, then compares
the two `FINAL_LOSS` lines. `tests/test_determinism.py` is the same experiment as a test — its
docstring says "20-step CPU smoke with seed 0, run twice: same final loss to 1e-6, finite,
decreased" — and adds two assertions the script does not: the loss decreased from the first step's,
and the token count is $20 \times 4 \times 64$. `tests/test_config.py` holds the hash's three
properties (deterministic, equal to the re-hashed canonical JSON, and changed by one field), and
`tests/test_dataset.py`'s `test_manifest_hashes_verify` is the data-artifact check that skips when
the manifest is not materialised.

## The lab

The gate is one command. It is quoted here from the clean-clone report of 2026-10-17 rather than
re-run in this chapter, because it imports PyTorch and runs a twenty-step training loop:

```
bash scripts/verify.sh
```

That report's result: `ruff` clean, `pytest` **{{num:gate.v0_1.tests_passed}} passed,
{{num:gate.v0_1.tests_skipped}} skipped**, the smoke printing final losses
`{{num:gate.v0_1.smoke_loss}} / {{num:gate.v0_1.smoke_loss}}`, and `VERIFY OK` in
{{num:gate.v0_1.wall_seconds}} s. The four skips are the tests that need artifacts a clone does not
carry: the data-artifact hash check, the optional HuggingFace parity test, the export integration
test that needs a checkpoint, and the five-thousand-story tokenizer test. On a full local checkout
the hash test runs normally and re-hashes all {{num:gate.clean_clone.manifest_files}} files the
manifest names; the v0.1 gate report records both variants — clean clone and full local — as
`PASS`, with the smoke "identical" in both.

Two CPU-only checks need no PyTorch, and they are the ones to run yourself. First read the pin out
of the config file: its seed and the first twelve hex digits of its hash.

```
python3 -c "from tinyllm.config import load_config; c=load_config('configs/a260k.yaml'); print(c.train.seed, c.config_hash[:12])"
```

It prints `1234 b625f24b91a3`. The seed is the one on the config's last line, and the hash is
recomputed from the resolved fields on every call. Second, read the tokenizer pins out of the
manifest:

```
python3 -c "import json; m=json.load(open('data/manifest.json')); print(m['tokenizers']['tok512']['sha256'][:12], m['tokenizers']['tok2048']['sha256'][:12])"
```

It prints `bfb02e0d607b 4ad6d9b88409`. Those two strings are what a report's `tokenizer sha256`
must match; if a tokenizer were retrained and the manifest updated, both the manifest and every
checkpoint trained with the old one would disagree. Neither check trains anything, and neither needs
a GPU — they are the "same inputs" half of reproducibility, while `verify.sh` is the "same output"
half.

## Three common misreadings

**Misreading 1 — "reproducible means the same digits on any machine."** The smoke's equality is an
equality *within one stack*: same machine, same PyTorch build, same kernels. Move the same tiny run
to another device and the last digits move, because floating-point addition is not associative: the
GB10 smoke of 2025-10-18 printed {{num:dev.gb10.smoke_loss}} against the CPU gate smoke's
{{num:era_a.gate.smoke_loss}}, a gap of {{num:gate.smoke.gb10_delta}} that the report itself calls
"matches … to 8e-5". Across three GPUs on a real run the agreement is at the thousandth of a bpb
(chapter 21). That is why a report names its device, dtype and PyTorch version next to its hashes:
the hashes pin the inputs, and the stack is named because the outputs can move in the last digits
with it.

**Misreading 2 — "the test count is the gate; skipped tests are passes and the smoke is a leftover."**
A skipped test proves nothing: it is a test whose subject was not there. On a clean clone four tests
skip, and the honest reading is "{{num:gate.v0_1.tests_passed}} tested, {{num:gate.v0_1.tests_skipped}}
not exercised here", not "{{num:gate.v0_1.tests_passed}} plus {{num:gate.v0_1.tests_skipped}} tests
passing". And the smoke is not a leftover: it is the only link that exercises the training loop end
to end. The tests are unit-scale; a change that leaves every one of them green and still moves the
loss after twenty steps would pass step two and fail step three. The evidence that step three is
doing work is not that it ever failed — it is that its number has stayed at
{{num:gate.v0_1.smoke_loss}} while the suite grew from {{num:era_a.gate.tests}} tests to
{{num:gate.v0_1.tests_passed}}.

**Misreading 3 — "a hash in a report is a certificate that the run was right."** A hash is an
identity, not a verdict. It says the config, the manifest, the tokenizer and the checkpoint are what
the report claims they are; a badly chosen learning rate, a leaky split or a broken metric formula
can all be hashed just as faithfully. It is also narrower than "the config file was the same": the
a260k example above shows the hash moving when the config *schema* gained a field, and chapter 20
shows it moving when `--steps` overrode a value for one run. So a matching hash means two runs were
configured identically; it does not mean either result is trustworthy. Trust comes from the rest of
the book's habits: the split discipline of chapter 13, the protocol in `standards/metrics.md`, and
the report that prints the number together with the hash that produced it.

### Self-check

1. In `scripts/verify.sh`, what two conditions must the two `FINAL_LOSS` values satisfy before the
   script prints `smoke OK`? Which one fails if the second run prints {{num:gate.tolerance}} more
   than the first?
2. On a clone without `data/processed/train.txt`, how does `verify.sh` change its `pytest`
   invocation, and what does it print to explain the change? Which test is excluded, and what does
   that test do on a full checkout?
3. The era A gate reports {{num:era_a.gate.tests}} tests in {{num:era_a.gate.wall_seconds}} s and
   the v0.1 gate reports {{num:gate.v0_1.tests_passed}} tests in {{num:gate.v0_1.wall_seconds}} s,
   with the same smoke loss. Which pair of numbers is evidence of a stable training path, and which
   pair is not comparable across machines — and why?
4. `configs/a260k.yaml` hashes to `b625f24b…` today, while the 2024 reports print `e5f43981…` for
   the same file. What changed, and what does that say about comparing hashes across a change to
   `tinyllm/config.py`?
5. The gate checks that the code reproduces its arithmetic; chapter 13's rule is that the test rows
   were scored once and the reserved rows were never read. State in one sentence what each protects,
   and name the failure each one would not catch.

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| v0.1 clean-clone gate: passed, skipped, smoke, wall | {{num:gate.v0_1.tests_passed}} / {{num:gate.v0_1.tests_skipped}} / {{num:gate.v0_1.smoke_loss}} / {{num:gate.v0_1.wall_seconds}} s | `reports/gate-v0.1.md` |
| era A gate for comparison: tests, wall, smoke | {{num:era_a.gate.tests}} / {{num:era_a.gate.wall_seconds}} s / {{num:era_a.gate.smoke_loss}} | `reports/2024-06-22-gate.md` |
| GB10 smoke loss | {{num:dev.gb10.smoke_loss}} | `reports/2025-10-18-gb10-smoke.md` |
| manifest files re-hashed on a full checkout | {{num:gate.clean_clone.manifest_files}} | `reports/2026-10-17-gate.md` |
| the smoke's comparison and tolerance | {{num:gate.smoke.diff}} / {{num:gate.tolerance}} | this chapter's hand count from `scripts/verify.sh` |
| GB10-to-CPU smoke gap | {{num:gate.smoke.gb10_delta}} | hand count from the two smoke reports |
| test rows scored once: A-260K / C-11M | {{num:test.a260k.bpb}} / {{num:test.c11m.bpb}} | `reports/2026-11-07-test-once.md` |
| reserved rows never materialised | {{num:splits.reserved.stories}} | `reports/2026-03-21-splits.md` |
| seed of the checked-in configs | {{num:era_a.a260k.seed}} | `configs/a260k.yaml` |
| hash, seed and check | `config_hash`, `seed_everything`, `CONFIG_HASH`, `FINAL_LOSS`, `save_checkpoint` | `tinyllm/config.py`; `tinyllm/train.py` |
| gate steps | `ruff check tinyllm tests`, `pytest -q tests`, `-k "not test_manifest_hashes_verify"` | `scripts/verify.sh` |
| tests | `test_determinism_smoke`, `test_config_hash_deterministic_and_canonical`, `test_manifest_hashes_verify` | `tests/test_determinism.py`; `tests/test_config.py`; `tests/test_dataset.py` |
