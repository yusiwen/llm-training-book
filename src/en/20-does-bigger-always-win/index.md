<!--
status: draft
kind: measured
evidence: reports/2026-06-20-d26m.md; reports/2026-12-24-d26m-1b.md; reports/2026-12-24-d26m-2b.md; reports/2026-05-06-compare.md; configs/d26m.yaml; configs/d26m-2b.yaml; experiments/E8_d26m_ladder.py
-->

# 20 · Does bigger always win?

## The question

You have one data set and one validation split. You make the model bigger. Does the validation
number always improve?

## Intuition first

Two things make a model good: how many parameters it has, and how many tokens it was trained
on. Those two are usually tied together in the marketing — "the 26M model" — but in a fixed
budget of steps they trade against each other, and the trade is measurable: **tokens per
parameter**.

The field has a rule of thumb for it, from the compute-optimal scaling work (Chinchilla,
Hoffmann et al. 2022): for a given compute budget, spend it so that the model sees about
{{num:lit.chinchilla.tpp}} training tokens per parameter. Figure 20-1 draws that line and puts
the book's three evaluated configs on it. The x axis is training tokens per parameter on a log
scale; the y axis is the validation bpb on the same gpt4-clean bytes.

<figure>
{{#include ../../../figures/20-1-bigger-does-not-always-win.en.svg}}
</figure>

Figure 20-1 · bigger does not always win: validation bpb against training tokens per parameter
for the three configs with a val run, with the twenty-tokens-per-parameter rule of thumb

Read the two dots on the left: C-11M at {{num:tpp.c11m}} tokens per parameter scores
{{num:era_b.c11m.val_bpb}}, D-26M at {{num:tpp.d26m}} scores {{num:d26m.val_bpb}}. D-26M has
{{num:compute.params.d26m_over_c11m}}× the parameters ({{num:d26m.params}} against
{{num:era_b.c11m.params}}) and saw half the tokens ({{num:d26m.tokens}} against 999,424,000) —
four and a half times fewer tokens per parameter ({{num:compute.tpp.c11m_over_d26m}}×). It ends
{{num:bpb.delta_d_c}} bpb **above** the smaller model ({{num:bpb.delta_d_c_pct}}% worse) on the
same val bytes. The bigger model lost.

**The extension was run.** The half schedule was an open question, not a verdict, so D-26M was
trained again from scratch at 1B tokens (the full `configs/d26m.yaml` schedule) and at 2B
(`configs/d26m-2b.yaml`, the same schedule with double the steps). At 1B tokens D-26M scores
{{num:d26m_1b.val_bpb}} bpb — {{num:bpb.gap_c_d26m_1b}} below C-11M — and at 2B
{{num:d26m_2b.val_bpb}} bpb, {{num:bpb.gap_c_d26m_2b}} below. Once the tokens are there, the
bigger model wins.

| D-26M run | tokens | tokens/param | PFLOPs (6ND) | val loss | val bpb |
|---|---|---|---|---|---|
| 0.5B (half schedule) | {{num:d26m.tokens}} | {{num:tpp.d26m}} | {{num:compute.f.d26m_pflops}} | {{num:d26m.val_loss}} | {{num:d26m.val_bpb}} |
| 1B (full schedule) | {{num:d26m_1b.tokens}} | {{num:tpp.d26m_1b}} | {{num:compute.f.d26m_1b_pflops}} | {{num:d26m_1b.val_loss}} | {{num:d26m_1b.val_bpb}} |
| 2B | {{num:d26m_2b.tokens}} | {{num:tpp.d26m_2b}} | {{num:compute.f.d26m_2b_pflops}} | {{num:d26m_2b.val_loss}} | {{num:d26m_2b.val_bpb}} |
| C-11M 1B (reference) | 999,424,000 | {{num:tpp.c11m}} | {{num:compute.f.c11m_pflops}} | {{num:era_b.c11m.val_loss}} | {{num:era_b.c11m.val_bpb}} |

Think about the two ways a training run can end badly, because they are the axes of this plane.
A model that is too small for the data it sees runs out of capacity: its loss flattens while it
is still reading new tokens, and more tokens only buy a slower flattening. A model that is too
large for the tokens it can afford is under-trained: its loss is still falling steeply when the
steps run out, and its validation number says more about the budget than about the
architecture. A-260K is the first failure, deliberately: the point of the 2024 baseline was to
see how far capacity-bound the 260K shape is on TinyStories. D-26M's 0.5B point is the second,
also by design: a half-budget ceiling check. Neither is a wasted run — both map the plane: one
says "tokens cannot fix a 260K model here", the other says "a 26M model at 0.5B tokens is not
yet better than an 11M model at 1B". The extension is what separates the two diagnoses: the
260K model never recovers by spending more tokens, while D-26M at 1B and 2B overtakes C-11M.

In this repo "bigger" is a short ladder of four configs: A-260K, B-1M, C-11M, D-26M — each one
a row of widths times depths (chapter 19's ledger). B-1M, at {{num:tpp.b1m}} tokens per
parameter with a 2048-piece vocabulary, was the step that showed the 2048 vocabulary was
learnable and that a 1.4M model fits comfortably in a bench loop; its job was throughput
(chapter 22), so it has no validation number and no dot on the figure. That leaves three
evaluated points — enough to see that the bpb does not fall monotonically with parameter count.

A-260K sits far to the right, at {{num:tpp.a260k}} tokens per parameter: the 2024 baseline was
trained for 6.55 billion tokens with 260 thousand parameters — thousands of times past the
twenty-per-parameter line, and still at {{num:era_b.a260k_clean.val_bpb}} bpb. That is the
counterweight: D-26M is undertrained for its size, A-260K is radically overtrained for its size,
and neither statement is a criticism. A-260K had to overspend tokens because its capacity is
what limits it (chapter 7); D-26M was an "optional ceiling check" run with a deliberately small
budget, to map the corner of the plane rather than to win a leaderboard.

The third evaluated config, B-1M, is not on the figure: it was built for the throughput bench
(chapter 22) and never had a validation run. That is a fact about the repo's history, not a
misplaced point — and a reminder that "bigger" comparisons only exist for configurations that
someone actually evaluated.

One caveat on the compute estimate before using it: $6ND$ counts the matrix multiplications of
the linear layers and ignores the attention scores, whose cost grows with sequence length.
At the 512-token windows of this book that is a small correction; at 32k-token contexts it is
not (chapter 16's quadratic term). For comparing these runs, where $D$ is the same shape and
the sequences are the same, the formula is the right blunt instrument — and it is the same
convention the reports' effective-TFLOPs column uses, which is why the numbers here line up
with the throughput chapter.

## The formula

Two lines of arithmetic carry the argument. Tokens per parameter is the ratio of what the run
consumed to the size of the model:

$$ \text{tokens per parameter} = \frac{\text{steps} \times \text{batch} \times \text{block}}{N} $$

and the compute spent is the usual $6ND$ estimate, with $D$ the tokens seen:

$$ C \approx 6 \\, N \\, D \\;\text{FLOPs} $$

Plug the three runs in. A-260K: $N$ = 260,032, $D$ = 6,553,600,000 → {{num:tpp.a260k}} tokens per
parameter, {{num:compute.f.a260k_pflops}} PFLOPs of training compute. C-11M: 11,408,256 and
999,424,000 → {{num:tpp.c11m}} tokens per parameter, {{num:compute.f.c11m_pflops}} PFLOPs. D-26M:
25,960,960 and 499,712,000 → {{num:tpp.d26m}} tokens per parameter, {{num:compute.f.d26m_pflops}}
PFLOPs. Read the last pair: D-26M spent **more** compute than C-11M
({{num:compute.d26m_over_c11m}}×) and still scored worse. So the loss does not only depend on
FLOPs — with the same budget, *where* you put them (a wider model for fewer tokens, or a narrower
one for more) matters, and at this scale the rule of thumb is a starting point, not a verdict.
At the full schedules the bigger model's bill grows too — {{num:compute.d26m_1b_over_c11m}}× and
{{num:compute.d26m_2b_over_c11m}}× C-11M's — and the ranking flips, which is the same lesson from
the other side: the comparison only means something at the tokens the run actually saw.

Two cautions keep the comparison honest. First, the bpb numbers are comparable only because
both runs used the same val bytes and the same tokenizer (`tok2048`); chapter 6 is the reason.
Second, the 0.5B run is half of the default schedule: `configs/d26m.yaml` says 30,500 steps,
but the run passed `--steps 15250`, and the report's config hash is the hash *with that override*
(and with `--compile`). A bigger model that is still improving at the end of its budget is not a
counter-example to scaling; it is a run to extend. That extension has since been run: the full
30,500-step schedule (1B tokens) and the 61,000-step schedule (2B tokens, `configs/d26m-2b.yaml`),
both from scratch with seed 1234 and `--compile`, took {{num:d26m_1b.wall_h}} h and
{{num:d26m_2b.wall_h}} h of wall time at {{num:d26m_1b.tok_s}} and {{num:d26m_2b.tok_s}} tok/s.

The figure also has a quieter lesson in its x axis. A-260K's point is at twenty-five thousand
tokens per parameter and C-11M's at eighty-eight: on a linear axis the 260K run would be off the
chart, which is why the plot is logarithmic. Plotting the ratio rather than the two raw numbers
is what made the pattern visible at all — and that is a general habit worth keeping: when a
chart spans four orders of magnitude, plot it in log space and label the axis, or the story is
hidden by the scale.

## Where to look in TinyLLM

The config `configs/d26m.yaml` is a plain shape declaration — `d_model: 512`, `n_layer: 8`,
`n_head: 8`, `n_kv_heads: 8`, `vocab_size: 2048`, `lr: 3.0e-4` — and its default `iters: 30500`
is the full schedule. What made the run a half-budget one is the command line, not the file:

```
python -m tinyllm.train --config configs/d26m.yaml --out_dir runs/2026-06-20-d26m --steps 15250 --device cuda:0 --data-dir data --compile
```

`train.py` records what that did to the hash: the report's config hash is computed from the
config *with* the overrides, so a reader can tell a half run from a full one by hash alone. The
same config with no override is the 1B run (`runs/2026-12-23-d26m-1b`); `configs/d26m-2b.yaml`
— the same file with `name: d26m-2b` and `iters: 61000` — is the 2B run
(`runs/2026-12-24-d26m-2b`). Their reports use the same validation protocol and the same bins;
`experiments/E8_d26m_ladder.py` recomputes the three runs' tokens per parameter and 6ND bill.
`--compile` is also on in this run (chapter 22: steady state 206.40 ms/iter on D-26M) and the
report notes both the steady rate and the whole-run average ({{num:d26m.tok_s}} tok/s,
{{num:d26m.ms_iter}} ms/iter) — the gap is the compile warm-up and the 44 seconds of
validation. The checkpoint is {{num:d26m.ckpt_mb}} MB: 25,960,960 parameters at 4 bytes
(fp32), plus optimizer state, plus the config. Peak memory is {{num:d26m.peak_gb}} GB, which
matters mostly for the record: it is the largest config the repo ever trained, and it still fits
comfortably.

The validation numbers come from `tinyllm/evaluate.py` like every other report — the same
`add_bpb`, the same three per-position bins ({{num:d26m.bin1}}, {{num:d26m.bin2}},
{{num:d26m.bin3}} for D-26M), the same scored-target count. That is what makes one number
comparable across four configs and two years of runs.

It is worth reading one number pair from D-26M's report as a profile of under-training: its
per-position bins are {{num:d26m.bin1}}, {{num:d26m.bin2}}, {{num:d26m.bin3}} — a gap of about
0.1 nats between the easy first sixty-four positions and the hard tail, similar in shape to
C-11M's profile ({{num:cmp.c11m.bin1}} / {{num:cmp.c11m.bin2}} / {{num:cmp.c11m.bin3}}). The
larger model is not worse at the tail in some special way; it is slightly worse everywhere,
which is what "half the tokens" looks like on a loss curve.

One practical note on the checkpoint size: {{num:d26m.ckpt_mb}} MB for
{{num:d26m.params}} parameters is about 11 bytes per parameter — four bytes of weights, two
optimizer moments at four bytes each (8 bytes), plus a few MB of config and counters. That is
the arithmetic every checkpoint in this book obeys, and it is why D-26M's file is 298 MB while
C-11M's is 131 MB (chapter 19's ledger times eleven): a checkpoint is not the weights, it is the
weights plus whatever the optimizer carries.

## The lab

Compute the tokens-per-parameter ratio for all four configs, from the numbers in the reports:

```
python3 -c "print(f'{6553600000/260032:,.1f} {30500*32768/1394304:,.1f} {999424000/11408256:,.1f} {499712000/25960960:,.2f}')"
```

It prints the four ratios — A-260K {{num:tpp.a260k}}, B-1M {{num:tpp.b1m}}, C-11M
{{num:tpp.c11m}}, D-26M {{num:tpp.d26m}} — and the last one lands just under the
twenty-per-parameter line. Then compute the compute bill for the two contenders:

```
python3 -c "for n,d in ((11408256,999424000),(25960960,499712000)): print(f'{6*n*d/1e15:.1f} PFLOPs  {d/n:.1f} tok/param')"
```

`68.4 PFLOPs 87.6 tok/param` for C-11M and `77.8 PFLOPs 19.2 tok/param` for D-26M — the two
lines a table would need to explain why the bigger model is behind at half budget. Run
`python3 experiments/E8_d26m_ladder.py` to print the ladder with the two extension runs
({{num:tpp.d26m_1b}} and {{num:tpp.d26m_2b}} tokens per parameter; {{num:compute.d26m_1b_over_c11m}}×
and {{num:compute.d26m_2b_over_c11m}}× C-11M's compute) and to see the ranking turn.

## Common misreadings

**Misreading 1 — "bigger always wins".** Not when the bigger model is starved of tokens. D-26M
has {{num:compute.params.d26m_over_c11m}}× the parameters, saw half the tokens, and ends
{{num:bpb.delta_d_c}} bpb above C-11M. Parameters set capacity; tokens set how much of that
capacity is filled. The comparison that means something is at equal compute or equal tokens —
never at equal slogan. The same bigger model at 1B and 2B tokens does beat C-11M; the parameter
advantage only shows once the tokens are there to fill it.

**Misreading 2 — "the twenty-tokens-per-parameter rule says D-26M should have won".** The rule
is about the compute-optimal *allocation* for a fixed budget: take the budget and split it
between model size and tokens so the ratio is about twenty. D-26M was trained at about that
ratio and then compared against a model that is 4.5× past it — with a *larger* compute bill.
The rule did its job (it tells you the allocation is reasonable); it does not promise the loss
ranking, especially against a model that simply saw more data.

**Misreading 3 — "a model that is still improving at its last step is a failure".** D-26M's
report says it explicitly: the run is an optional ceiling check at {{num:d26m.tokens}} tokens.
Its val loss, {{num:d26m.val_loss}}, was still going down when the budget ran out; its train
final loss {{num:d26m.final_loss}} is close to val, so this is under-training, not overfitting.
A scaling claim needs both models to have finished their curves (or at least be compared at the
same point of them). Giving D-26M its full schedule was that experiment, and it has now been run:
1B tokens reaches a val loss of {{num:d26m_1b.val_loss}} (bpb {{num:d26m_1b.val_bpb}}), 2B
reaches {{num:d26m_2b.val_loss}} (bpb {{num:d26m_2b.val_bpb}}). The half-budget point was
under-training, and the prediction was right.

### Self-check

1. D-26M has {{num:d26m.params}} parameters and saw {{num:d26m.tokens}} tokens. Compute its
   tokens per parameter and check it against {{num:tpp.d26m}}.
2. C-11M and D-26M were evaluated on 8,034,331 val bytes. D-26M's bpb is {{num:d26m.val_bpb}} and
   C-11M's {{num:era_b.c11m.val_bpb}}: which is lower, and by how much?
3. Compute the training compute for both (formula above). Which run spent more FLOPs?
4. Why is B-1M absent from Figure 20-1, and what would you have to run to add it?
5. A friend has ten hours of GPU and a 26M config with a 0.5B-token schedule. They ask whether
   to double the model or double the tokens. What do Figure 20-1 and the D-26M ladder table
   suggest, and what does neither settle?
6. D-26M at 2B tokens spends {{num:compute.d26m_2b_over_c11m}}× the compute of C-11M and scores
   {{num:d26m_2b.val_bpb}} bpb against {{num:era_b.c11m.val_bpb}}. Is that a counter-example to
   the twenty-tokens-per-parameter rule? Explain with the allocation reading.

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| D-26M: params, tokens, steps | {{num:d26m.params}} / {{num:d26m.tokens}} / {{num:d26m.steps}} | `reports/2026-06-20-d26m.md` |
| D-26M: val loss, ppl, bpb | {{num:d26m.val_loss}} / {{num:d26m.val_ppl}} / {{num:d26m.val_bpb}} | same report |
| D-26M: throughput, ms/iter, TFLOPs, peak | {{num:d26m.tok_s}} tok/s; {{num:d26m.ms_iter}} ms; {{num:d26m.tflops}}; {{num:d26m.peak_gb}} GB | same report |
| D-26M: in-loop wall, checkpoint | {{num:d26m.wall_inloop_s}} s; {{num:d26m.ckpt_mb}} MB | same report |
| C-11M val bpb (same val bytes) | {{num:era_b.c11m.val_bpb}} | `reports/2026-05-06-compare.md` |
| A-260K val bpb (same val bytes) | {{num:era_b.a260k_clean.val_bpb}} | same report |
| tokens per parameter (A / B / C / D) | {{num:tpp.a260k}} / {{num:tpp.b1m}} / {{num:tpp.c11m}} / {{num:tpp.d26m}} | hand calculation (`facts/handcalc.toml`) |
| D-26M minus C-11M | {{num:bpb.delta_d_c}} bpb ({{num:bpb.delta_d_c_pct}}%) | hand calculation |
| training compute (A / C / D) | {{num:compute.f.a260k_pflops}} / {{num:compute.f.c11m_pflops}} / {{num:compute.f.d26m_pflops}} PFLOPs | hand calculation |
| rule of thumb | {{num:lit.chinchilla.tpp}} tokens per parameter | Hoffmann et al. 2022 (Chinchilla) |
| D-26M 1B: tokens, steps, val loss, ppl, bpb | {{num:d26m_1b.tokens}} / {{num:d26m_1b.steps}} / {{num:d26m_1b.val_loss}} / {{num:d26m_1b.val_ppl}} / {{num:d26m_1b.val_bpb}} | `reports/2026-12-24-d26m-1b.md` |
| D-26M 1B: wall, throughput | {{num:d26m_1b.wall_s}} s ({{num:d26m_1b.wall_h}} h); {{num:d26m_1b.tok_s}} tok/s | same report |
| D-26M 2B: tokens, steps, val loss, ppl, bpb | {{num:d26m_2b.tokens}} / {{num:d26m_2b.steps}} / {{num:d26m_2b.val_loss}} / {{num:d26m_2b.val_ppl}} / {{num:d26m_2b.val_bpb}} | `reports/2026-12-24-d26m-2b.md` |
| D-26M 2B: wall, throughput | {{num:d26m_2b.wall_s}} s ({{num:d26m_2b.wall_h}} h); {{num:d26m_2b.tok_s}} tok/s | same report |
| D-26M 1B/2B tokens per parameter and compute | {{num:tpp.d26m_1b}} / {{num:tpp.d26m_2b}}; {{num:compute.f.d26m_1b_pflops}} / {{num:compute.f.d26m_2b_pflops}} PFLOPs; {{num:compute.d26m_1b_over_c11m}}× / {{num:compute.d26m_2b_over_c11m}}× C-11M | hand calculation (`experiments/E8_d26m_ladder.py`) |
| bpb gap C-11M minus D-26M (1B / 2B) | {{num:bpb.gap_c_d26m_1b}} / {{num:bpb.gap_c_d26m_2b}} | hand calculation |
| base held-out pair loss (Phase 2, 0.5B / 1B / 2B) | {{num:d26m_0p5b.base_heldout}} / {{num:d26m_1b.base_heldout}} / {{num:d26m_2b.base_heldout}} | `reports/2026-12-23-sft-d26m-100k-probe.md`; `reports/2026-12-24-d26m-1b.md`; `reports/2026-12-24-d26m-2b.md` |
