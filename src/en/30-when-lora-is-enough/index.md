<!--
status: draft
kind: measured
evidence: reports/2026-12-27-sft-c11m-100k-lora.md; experiments/E10_lora_ledger.py; TinyLLM-plan PLAN §16.1
-->

# 30 · When LoRA is enough

## The question

The fine-tune of chapter 29 moved every weight in the model. Does it have to? What is the
smallest change that still counts as a fine-tune — and when does that small change stop being
enough?

This chapter now rests on a measured run. LoRA (low-rank adaptation; Hu et al., 2021) is still
the literature method, and the arithmetic below is still worked by hand on TinyLLM's C-11M
config; but TinyLLM v0.17.0 added `tinyllm/lora.py` and a pre-registered rank-8 attention adapter
run on C-11M (PLAN §16.1). The run cleared its pre-registered bar, and the numbers are in
`reports/2026-12-27-sft-c11m-100k-lora.md`; E10 recomputes the ledger. Figure 30-1 remains a
hand calculation from `configs/c11m.yaml`.

## Intuition first

Fine-tuning a model is like correcting a textbook. Full fine-tuning reprints every page: every
weight receives a gradient and the optimizer keeps two extra numbers for each one. LoRA leaves
the textbook untouched and slips a thin sheet of notes between each page and its reader: the
page still says what it said, and a small correction matrix adds to its output. Only the notes
are written; the book is not.

For a weight matrix $W$ that maps $d_{\text{in}}$ inputs to $d_{\text{out}}$ outputs, the
correction is a product of two thin matrices: $B$ of shape $d_{\text{out}} \times r$ and $A$ of
shape $r \times d_{\text{in}}$, with rank $r$ much smaller than either dimension. The layer
computes $h = W x + \frac{\alpha}{r} B A x$, where $\alpha / r$ only rescales the adapter (a
scalar, no extra parameters). $W$ is frozen — no gradient, no optimizer state. As in the paper,
$A$ starts as small random numbers and $B$ starts at zero, so $B A$ is zero at step 0 and the
fine-tune begins exactly at the base model. Figure 30-1 draws the bill of the two routes on the
same scale.

<figure>
{{#include ../../../figures/30-1-when-lora-is-enough.en.svg}}
</figure>

Figure 30-1 · Full fine-tune vs LoRA on C-11M, in MB: trainable weights plus AdamW state are
{{num:lora.full.total_mb}} MB for the full fine-tune and {{num:lora.c11m.total_mb}} MB for a
rank-8 adapter on the four attention projections — a factor of {{num:lora.ratio}}; paper
arithmetic from `configs/c11m.yaml`, not a measured run

*The adapter's size is set by its rank, not by the matrix it corrects.* C-11M has six blocks
and, in each, four attention projections: `wq`, `wk`, `wv` and `wo` (its six query heads and
six KV heads make all four 384 × 384). At rank 8 one matrix's adapter is $8 \times (384 + 384)
= {{num:lora.c11m.per_matrix}}$ parameters against 147,456 in the matrix itself; four matrices
per block is {{num:lora.c11m.per_layer}}, and six blocks is {{num:lora.c11m.params}} — about
{{num:lora.c11m.share}}% of the {{num:era_b.c11m.params}} parameters of the base model. The
same rank on more matrices costs proportionally more: adding the three MLP projections (`gate`,
`up`, `down`) raises the adapter to {{num:lora.all.params}} parameters ({{num:lora.all.share}}%).

Figure 30-2 draws the two thin matrices beside the frozen one: $B$ of shape $d \times r$ and $A$ of
shape $r \times d$, whose product is the correction added to $W$.

<figure>
{{#include ../../../figures/30-2-lora-is-two-thin-matrices.en.svg}}
</figure>

Figure 30-2 · A LoRA adapter is two thin matrices — W stays frozen; B and A of rank {{num:lora.c11m.rank}} touch each attention projection ({{num:lora.c11m.per_matrix}} parameters per matrix, {{num:lora.c11m.params}} in all)

*Why the memory falls.* The bill has three parts per trainable parameter. Weights are four
bytes each in fp32 (half of that in bf16, but the optimizer states are the bulk). AdamW
keeps two moments per trainable parameter, four bytes each: {{num:lora.full.opt_mb}} MB for a
full fine-tune, {{num:lora.c11m.opt_mb}} MB for this LoRA adapter. Gradients are a further
copy of the trainable weights. For the full fine-tune: {{num:lora.full.w_mb}} MB of weights
and {{num:lora.full.opt_mb}} MB of optimizer state is {{num:lora.full.total_mb}} MB, and the
measured C-11M checkpoint is {{num:era_b.c11m.ckpt_mb}} MB (chapters 19 and 20) — the ledger
and the file agree. For the adapter: {{num:lora.c11m.w_mb}} MB of weights and
{{num:lora.c11m.opt_mb}} MB of optimizer state, {{num:lora.c11m.total_mb}} MB in total, a
factor of {{num:lora.ratio}} below the full-fine-tune ledger.

*Cheap checkpoints.* A full-fine-tune checkpoint carries both the weights and the optimizer
state because the run must be resumable (chapter 20), which is the {{num:era_b.c11m.ckpt_mb}}
MB file. An adapter checkpoint is the adapter alone: {{num:lora.c11m.w_mb}} MB, about
{{num:lora.ckpt_ratio}} times smaller than the measured checkpoint. That is also why one
frozen base can serve many adapters: you keep one {{num:era_b.c11m.ckpt_mb}} MB base and one
small file per task instead of one large file per task. The saving is on the *trainable* side
only — the base weights still sit in memory, the forward pass still runs every weight, and
activation memory does not care how many parameters are trainable. On a 12 GB card the
{{num:lora.full.opt_mb}} MB of full optimizer state is not what is stopping you (chapter 21);
at larger model sizes, and with many tasks, it is.

*Merging the adapter back.* At inference time the two matrices can be folded into one:
$W' = W + \frac{\alpha}{r} B A$. That leaves the model with the same shapes and the same
number of parameters as before, so there is no extra latency and no adapter code on the
serving path. The honest consequence is the other side of the same fact: $W'$ is still a
weight matrix of the same size, and the change it encodes is constrained to the rank-$r$
*update*, not to a new layer or new knowledge. If the base model did not contain a fact, a
low-rank correction to its attention weights cannot fetch it from nowhere — the same limit
chapter 25 drew for pretraining data.

*When it is enough.* The fine-tune this part of the book is heading towards mainly changes
*behaviour and format*: role markers, turn ends, a response distribution (chapters 25–27). The
base model already speaks the language; the pairs show it what a dialogue looks like and where
to stop. That is a small directed shift, and a low-rank correction is a plausible shape for it.
Hu et al. (2021) report that their adapters match full fine-tuning quality on their benchmarks
while training far fewer parameters; LIMA (Zhou et al., 2023) is the complementary data-side
statement that a small, well-chosen set of pairs can be enough to unlock the format. Neither
result is a promise about your model: both are evaluated on a held-out set, which for TinyLLM
would be the evaluation of chapter 31.

*When it is not enough.* Four cases put the adapter on the wrong side of the line. First, a
knowledge shift — facts, vocabulary or a task whose answer is not in the base: the base weights
are frozen and the adapter is a correction to what they already compute. Second, a broad
distribution shift that needs every matrix to move in a direction the low-rank product cannot
express; the rank is the capacity knob (rank 4: {{num:lora.r4.params}} parameters and
{{num:lora.r4.share}}%; rank 8: {{num:lora.c11m.params}} and {{num:lora.c11m.share}}%; rank 16:
{{num:lora.r16.params}} and {{num:lora.r16.share}}%; rank 32: {{num:lora.r32.params}} and
{{num:lora.r32.share}}%), and for these square matrices at $r$ equal to the width the
"saving" disappears because $B A$ is as large as $W$. Third, a task that has to change the
weights everywhere at once: adding the MLP projections helps, but each place you attach an
adapter is another hyperparameter and another way to overfit a small pair set. Fourth, and most practically:
"enough" is a property of an evaluation, not of a parameter count. A LoRA adapter can still
change behaviour enough to forget the base distribution (chapter 29's $\Delta_{\text{forget}}$),
and it can still be trained on the wrong data (chapter 27). The only honest answer to "is LoRA
enough here?" is: run both, score both on held-out instructions, and compare the two ledgers.

## The formula

The method is one productive line. For a frozen weight matrix $W$:

$$ h = W x + \frac{\alpha}{r} B A x \qquad W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}} \qquad B \in \mathbb{R}^{d_{\text{out}} \times r} \qquad A \in \mathbb{R}^{r \times d_{\text{in}}} $$

The parameter count and the memory ledger follow from the shapes:

$$ N_{\text{LoRA}} = r \cdot (d_{\text{in}} + d_{\text{out}}) \qquad M_{\text{weights}} = 4 \cdot N_{\text{trainable}} \text{ bytes} \qquad M_{\text{AdamW}} = 8 \cdot N_{\text{trainable}} \text{ bytes} $$

Work one matrix of C-11M's attention: $d_{\text{in}} = d_{\text{out}} = 384$, $r = 8$. Then
$N_{\text{LoRA}} = 8 \times (384 + 384) = {{num:lora.c11m.per_matrix}}$ where the original
matrix held 147,456 numbers. Four projections in each of six blocks give
{{num:lora.c11m.params}} trainable parameters — {{num:lora.c11m.share}}% of
{{num:era_b.c11m.params}}. The bytes follow: $147{,}456 \times 8 =
1{,}179{,}648$ bytes, or {{num:lora.c11m.opt_mb}} MB, against {{num:lora.full.opt_mb}} MB for
a full fine-tune. The ratio is the same {{num:lora.ratio}} as the parameter ratio, because
both sides are multiplied by the same bytes per parameter.

## Where to look in TinyLLM

LoRA now lives in TinyLLM. `tinyllm/lora.py` defines `LoRALinear` (the frozen base linear
plus `scale * B @ A` with `B` zero-initialised), `apply_lora()` (freeze the model, wrap the
matching projections, report trainable and total counts), `load_adapter()`, and
`save_adapter()` (an adapter-only checkpoint carrying the base hash, tokenizer hash and
manifest hash). `tinyllm/sft.py` reads an optional `lora:` block, applies the adapter after
loading the base checkpoint, builds AdamW only over the trainable parameters, saves
`adapter.pt` instead of `ckpt.pt`, and records the rank, alpha, targets, module count and
trainable counts in the report. The measured config is `configs/sft-c11m-100k-lora.yaml`
(rank 8, alpha 16, targets `wq`/`wk`/`wv`/`wo`, lr 1.0e-3, 2 epochs, seed 1234). Its report
is `reports/2026-12-27-sft-c11m-100k-lora.md`, and `experiments/E10_lora_ledger.py` in this
book recomputes the comparison below.

The matrices the adapter wraps are still the ones in `CausalSelfAttention.__init__` in
`tinyllm/model.py`:

```python
self.wq = nn.Linear(cfg.d_model, cfg.n_head * cfg.head_dim, bias=False)
self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
self.wo = nn.Linear(cfg.n_head * cfg.head_dim, cfg.d_model, bias=False)
```

`SwiGLU.__init__` in the same file defines the three MLP matrices (`gate`, `up`, `down`), and
`Llama.__init__` adds the token embedding and — because `tie_embedding` is true for C-11M — no
separate output head. `configs/c11m.yaml` supplies the shapes: `d_model` 384, six layers, six
query and six KV heads, SwiGLU hidden size {{num:c11m.params.hidden_dim}}. `tinyllm/config.py`'s
`count_parameters_formula()` returns {{num:era_b.c11m.params}} for these settings, which is the
number the chapter's ledger starts from.

The Phase 1 → Phase 2 contract in `TinyLLM-plan` PLAN §6 is still the history to read: Phase 2
added `tinyllm/sft.py`, `scripts/build_sft_data.py` and `configs/sft-c11m.yaml`, plus tests,
reports and a v0.2.0 bump, and relied on `train.py --init-from <ckpt>` for a full fine-tune
(weights only, fresh optimizer, step 0; `init_from_checkpoint()` checks the config and the
tokenizer sha). Phase 2 did not name an adapter; the P1 arm is a separate, additive path that
reuses the same checkpoint loading and SFT loop without changing any Phase 2 report. The
adapter checkpoint is written by `save_adapter()`: it stores only the two matrices per wrapped
projection; the measured file size and the full comparison are below.

## The lab

Read the shapes off the repository and run the ledger. No training, no network; run this in
`~/git/TinyLLM`:

```
python3 -c "from tinyllm.config import load_config, count_parameters_formula; c = load_config('configs/c11m.yaml'); print(count_parameters_formula(c), c.model.d_model, c.model.hidden_dim)"
grep -rli --exclude-dir=__pycache__ "lora\|adapter" tinyllm configs tests README.md CHANGELOG.md | wc -l
```

It prints `11408256 384 1024` and then `6` (the package, configs, tests and top-level docs
that now mention LoRA or an adapter). Then run the book's ledger check:

```
python3 experiments/E10_lora_ledger.py
```

It prints:

```
LoRA rank-8 attention ledger checks
trainable 147,456 / base 11,408,256 = 1.29%
base 1.246891 -> full FT 1.0523 (15.6% reduction)
LoRA 1.0561 (15.3% reduction); bar <= 1.1496 -> margin +0.0935 (met)
share of full-FT reduction recovered: 98.0%
checklist 12/12; val bpb 0.438254 <= 0.440544 (met)
adapter file 605,523 bytes = 0.58 MB; wall 1519.7 s vs full 1431.3 s
```

Those are the measured comparison. The full fine-tune (chapter 29, C-11M, 100k pairs, 2
epochs) moved held-out pair loss from {{num:sft.base.heldout}} to {{num:sft.d1.heldout}}
({{num:lora.run.full_reduction}}% reduction) and set val bpb at {{num:sft.d1.val_bpb}}. The
rank-8 attention adapter, with the base frozen and only its {{num:lora.c11m.params}}
trainable parameters ({{num:lora.c11m.share}}% of C-11M), reached
{{num:lora.run.heldout}} — a {{num:lora.run.reduction}}% reduction and
{{num:lora.run.recovered}}% of the full-fine-tune reduction — with checklist
{{num:lora.run.checklist}} and val bpb {{num:lora.run.val_bpb}} (Δ_forget
{{num:lora.run.delta_forget}}). It cleared every pre-registered check: the held-out
loss bar was {{num:lora.run.bar}}, so the margin was {{num:lora.run.margin}}, and the
val-bpb bar was {{num:sft.d1.val_bpb}}. The wall time was {{num:lora.run.wall_s}} s
against {{num:sft.d1.wall_s}} s for the full fine-tune, so the adapter run was about as
fast, not faster; what shrank is the trainable state and the checkpoint
({{num:lora.run.adapter_bytes}} bytes, or about 0.58 MB, against the 43.5 MB base
checkpoint).

Now compute the adapter by hand: one attention matrix at rank 8 is $8 \times (384 + 384)$;
times four projections; times six blocks; times eight bytes for AdamW's two moments; divide
by $2^{20}$ for MB. Compare with the same product for all {{num:era_b.c11m.params}} parameters.
Then answer two questions on paper: (1) at rank 4, 8, 16 and 32, what is the adapter's share of
the base model, and where does it stop being "a small file"? (2) The reading exercise now has a
measured answer: a rank-8 attention adapter on this format shift was enough by the
pre-registered bar, but the bar is about this model, data and seed — not a general promise.

## Common misreadings

**Misreading 1 — "LoRA makes the model smaller in memory."** It makes the *trainable state*
smaller: {{num:lora.c11m.total_mb}} MB against {{num:lora.full.total_mb}} MB here. The frozen
base weights still have to be loaded for every forward pass, the activation memory of a step is
unchanged, and the KV cache (chapter 18) is untouched. LoRA is a way to freeze most of the
model during training and to attach a small delta, not a way to serve a smaller model.

**Misreading 2 — "LoRA is a free lunch: same result, less work."** The result may match on a
benchmark (Hu et al., 2021) and the saving is real, but "same result" is an empirical claim
about a task. A rank-4 adapter can underfit a shift that a rank-32 one learns; a rank-32
adapter can overfit a thousand pairs, and its {{num:lora.r32.params}} parameters are
{{num:lora.r32.share}}% of the base, not a rounding error. The rank and the choice of matrices
are hyperparameters, and the only way to know whether they are enough is the evaluation.

**Misreading 3 — "LoRA cannot change the model, so it cannot cause forgetting."** The merged
weight $W + \frac{\alpha}{r} B A$ is a different matrix, so the function changes, and a
fine-tune that changes the response distribution can still move the pretraining distribution
(chapter 29). The rank bounds the *direction* of the change, not its size. A low-rank adapter
trained hard on a narrow pair set is a small, well-aimed update that can still forget.

**Misreading 4 — "a low-rank adapter cannot match a full fine-tune on a real shift."** In
this measured run, rank 8 on the four attention projections reached
{{num:lora.run.heldout}} against the full fine-tune's {{num:sft.d1.heldout}}, recovering
{{num:lora.run.recovered}}% of the reduction, with the checklist at
{{num:lora.run.checklist}}. That is evidence for *this* format shift at C-11M; it does not
show that rank 8 is enough for a knowledge shift, a larger model or a different rank/matrix
choice.

### Self-check

1. Write the low-rank update for a $d_{\text{out}} \times d_{\text{in}}$ matrix and count its
   parameters in terms of $d_{\text{in}}$, $d_{\text{out}}$ and $r$.
2. For C-11M at rank 8 on the four attention projections, compute the adapter's parameter count,
   its share of the base, and its AdamW state in MB.
3. Why does LoRA not reduce activation memory, and what does it reduce?
4. Name two situations in which a low-rank adapter is likely to be insufficient, and one
   evaluation that would tell you whether it was enough.
5. What share of the full-fine-tune reduction did the rank-8 attention adapter recover, and
   which pre-registered checks decided its bar?
6. Where do the LoRA wrapper, config and adapter-only checkpoint live in TinyLLM now, and
   what does the Phase 1 → Phase 2 contract still say about the original full fine-tune?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| C-11M parameters | {{num:era_b.c11m.params}} | `reports/2026-04-25-c11m.md`; `configs/c11m.yaml`; chapter 19 |
| C-11M measured checkpoint | {{num:era_b.c11m.ckpt_mb}} MB | `reports/2026-04-25-c11m.md`; chapter 19 |
| trainable weights: full fine-tune | {{num:lora.full.w_mb}} MB | this chapter's hand calculation |
| AdamW state: full fine-tune | {{num:lora.full.opt_mb}} MB | this chapter's hand calculation |
| ledger: full fine-tune | {{num:lora.full.total_mb}} MB | this chapter's hand calculation |
| adapter parameters (rank 8, attention) | {{num:lora.c11m.params}} ({{num:lora.c11m.share}}%) | this chapter's hand calculation |
| adapter weights / AdamW state / total | {{num:lora.c11m.w_mb}} / {{num:lora.c11m.opt_mb}} / {{num:lora.c11m.total_mb}} MB | this chapter's hand calculation |
| full-to-adapter ratio | {{num:lora.ratio}} | this chapter's hand calculation |
| rank variants (4 / 16 / 32, attention) | {{num:lora.r4.params}} / {{num:lora.r16.params}} / {{num:lora.r32.params}} | this chapter's hand calculation |
| rank 8 on all seven projections | {{num:lora.all.params}} ({{num:lora.all.share}}%) | this chapter's hand calculation |
| LoRA code in TinyLLM | present: `tinyllm/lora.py`, `configs/sft-c11m-100k-lora.yaml`, `tests/test_lora.py`; measured report | `reports/2026-12-27-sft-c11m-100k-lora.md` |
| Phase 2 additions (built; full fine-tune, no adapter) | `tinyllm/sft.py`, `scripts/build_sft_data.py`, `configs/sft-c11m.yaml`, v0.2.0 | `TinyLLM-plan` PLAN §6; `reports/2026-12-23-sft-c11m.md` |
| base C-11M held-out pair loss | {{num:sft.base.heldout}} | `reports/2026-12-24-sft-bins.md` |
| full fine-tune held-out pair loss / reduction | {{num:sft.d1.heldout}} / {{num:lora.run.full_reduction}}% | `reports/2026-12-23-sft-c11m-100k.md` |
| full fine-tune val bpb / wall | {{num:sft.d1.val_bpb}} / {{num:sft.d1.wall_s}} s | `reports/2026-12-23-sft-c11m-100k.md` |
| LoRA held-out pair loss / reduction / share recovered | {{num:lora.run.heldout}} / {{num:lora.run.reduction}}% / {{num:lora.run.recovered}}% | `reports/2026-12-27-sft-c11m-100k-lora.md`; `experiments/E10_lora_ledger.py` |
| LoRA pre-registered bar / margin | {{num:lora.run.bar}} / {{num:lora.run.margin}} | `TinyLLM-plan` PLAN §16.1 |
| LoRA checklist / val bpb / Δ_forget | {{num:lora.run.checklist}} / {{num:lora.run.val_bpb}} / {{num:lora.run.delta_forget}} | `reports/2026-12-27-sft-c11m-100k-lora.md` |
| LoRA adapter file / wall | {{num:lora.run.adapter_bytes}} bytes / {{num:lora.run.wall_s}} s | `reports/2026-12-27-sft-c11m-100k-lora.md` |
| the init point | `--init-from`, `init_from_checkpoint()`; adapter save/load in `tinyllm/lora.py` | `tinyllm/train.py`, `tinyllm/lora.py` |
| E10 experiment | `experiments/E10_lora_ledger.py` | `facts/experiments/E10.md` |
| literature | LoRA (Hu et al. 2021); LIMA (Zhou et al. 2023); catastrophic forgetting (Kirkpatrick et al. 2017) | cited in the text |
