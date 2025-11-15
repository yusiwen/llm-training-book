<!--
status: draft
kind: demo
evidence: reports/2024-07-20-a260k-2080ti.md; reports/2025-11-08-a260k-gb10.md; tinyllm/train.py
-->

# 21 · The same experiment on three GPUs

## The question

Run one config, one dataset and one seed on three different GPUs. What has to come out the same, what
is allowed to differ — and which differences are noise rather than a finding?

## Intuition first

The experiment is A-260K's 100,000-step run (chapter 0's baseline), repeated on three machines with
the same `configs/a260k.yaml` — the reports print the same config hash `e5f43981…` for all three —
the same Era A `tok512` manifest and tokenizer, the same frozen validation split, the same seed and
the same {{num:dev.tokens_per_iter}} tokens per iteration (128 by 512) for 100,000 steps:
{{num:era_a.a260k.train_tokens}} tokens in all. Figure 21-1 shows both outcomes of the comparison at
once: the validation metric on the left, the speed on the right.

<figure>
{{#include ../../../figures/21-1-the-same-experiment-on-three-gpus.en.svg}}
</figure>

Figure 21-1 · One experiment on three machines: val bpb agrees to the third decimal; throughput is a property of the machine

The three runs differ in exactly the ways a reader would expect and in no others:

- **RTX A2000 12GB**, bf16 autocast, torch 2.3.0+cu121: val loss {{num:era_a.a260k.val_loss}},
  **bpb {{num:era_a.a260k.val_bpb.a2000}}**, {{num:dev.a2000.ms_iter}} ms per iteration,
  {{num:era_a.a260k.tok_per_s}} tokens/s, {{num:dev.a2000.wall_s}} s wall.
- **RTX 2080 Ti 22GB** (Turing, sm_75), fp16 autocast **plus a GradScaler** and fp32 master weights,
  torch 2.3.0+cu121: val loss {{num:dev.2080ti.val_loss}}, **bpb {{num:era_a.a260k.val_bpb.2080ti}}**,
  {{num:dev.2080ti.ms_iter}} ms per iteration, {{num:dev.2080ti.tok_s}} tokens/s,
  {{num:dev.2080ti.wall_s}} s wall.
- **DGX Spark GB10** (sm_121, 128 GB unified memory), bf16, torch 2.9.0+cu130, SDPA pinned to the
  memory-efficient kernel: val loss {{num:dev.gb10.val_loss}}, **bpb {{num:dev.gb10.val_bpb}}**,
  {{num:dev.gb10.ms_iter}} ms per iteration, {{num:dev.gb10.tok_s}} tokens/s,
  {{num:dev.gb10.wall_s}} s wall ({{num:dev.gb10.wall_inloop_s}} s in-loop), peak memory
  {{num:dev.gb10.peak_gb}} GB.

Read the left panel first: three dots that a reader could cover with a fingertip. The A2000 and the
2080 Ti agree to {{num:dev.delta.bpb_2080}} bpb — {{num:dev.rel_2080_pct}} percent relative — and the
GB10 sits {{num:dev.delta.bpb_gb10}} bpb above the A2000, which the report rounds to "{{num:dev.rel_gb10_pct}}%
relative". These are the third decimal of a metric whose third decimal a reader can already see; the
reports are careful to call this a **reproducibility check, not a gate pass**: A-260K's bpb is far
above the {{num:era_a.gate.bpb_target}} gate target, for capacity reasons that have nothing to do with
any card. What the three runs do demonstrate is that the handful of differences between them — bf16
versus fp16, a scaler versus none, torch 2.3 versus 2.9, CUDA 12.1 versus 13.0, one SDPA kernel
versus another — move the number by about a thousandth, not more.

"Consistent with" is the phrase the GB10 report uses for the source of its gap: reduction order, and
the memory-efficient SDPA kernel on sm_121. That is the right size of claim — the gap is small enough
to be within what a different arithmetic order would explain, and the report does not pretend to have
isolated which of those two caused it. Had the gap been ten times larger, the useful move would be to
run the same machine twice with two SDPA kernels and see the difference directly.

Read the left panel for the model and the right panel for the machine. Read the right panel second, and read the units: {{num:dev.2080ti.tok_s}} tokens/s on the 2080 Ti
against {{num:era_a.a260k.tok_per_s}} on the A2000, a factor of {{num:dev.factor.2080_vs_a2000}}; the
GB10 is {{num:dev.factor.gb10_vs_a2000}}× faster than the A2000 and still {{num:dev.factor.gb10_vs_2080ti}}×
slower than the 2080 Ti in this loop. That last line is worth sitting with: a current unified-memory
machine is not automatically faster than a six-year-old gaming card on a 260K-parameter model, because
this model is **kernel-bound** — each iteration is a long series of tiny matrix multiplies whose cost
is dominated by launch overhead, not by arithmetic or bandwidth. Throughput on such a model measures
the host and the framework as much as the chip. That is why the standard (chapter 10's `std` row)
says throughput never moves from one machine to another: it is a property of the pairing of a number
with its machine, its dtype and its config.

Before either 100k-step run, there was a smoke: the GB10 smoke of 2025-10-18 ran twenty steps of a
tiny config and printed a final loss of {{num:dev.gb10.smoke_loss}}, which matches the CPU gate
smoke's {{num:era_a.gate.smoke_loss}} to eight parts in a hundred thousand. That is the shape of a
sane port: prove the kernel path on a toy run whose answer you already know to five decimals, then
spend the GPU-hours. The smoke report says so itself — "real throughput numbers come from the A-260K
benchmark" — and points at the 2025-11-08 cross-device report.

One more thing the three runs share is worth naming: the same **validation protocol**. Every report
evaluates on the frozen split with {{num:era_a.val.windows}} windows and {{num:era_a.val.targets}} scored targets —
the same numbers in three files written a year and a half apart. If one report had changed the protocol
(overlapping windows, pads counted as targets), its bpb would be off by far more than the third
decimal and the comparison would be between two different rulers. That is what `standards/metrics.md`
means by "do not mix protocols": the number only compares when the ruler is the same.

## The formula

Two lines from the standard, applied to three rows. Bits per byte:

$$ \text{bpb} = \frac{\text{val loss}}{\ln 2} \cdot \frac{T}{B} $$

with $T = {{num:era_a.val.tokens}}$ tokens and $B = {{num:era_a.val.bytes}}$ bytes — the same
{{num:era_a.tok512.tokens_per_byte}} tokens per byte in every run, so the three bpb values are a
constant times three validation losses. Throughput:

$$ \text{tokens/s} = \frac{\text{steps} \times \text{batch} \times \text{block}}{\text{wall seconds}} = \frac{100{,}000 \times {{num:dev.tokens_per_iter}}}{{num:dev.a2000.wall_s}} \approx {{num:era_a.a260k.tok_per_s}} $$

— which is exactly how the A2000's number comes back from its wall time. One caution with the
arithmetic: the reports compute tokens/s from the *in-loop* timer (for the GB10, {{num:dev.gb10.wall_inloop_s}} s)
while the wall column includes startup; the two differ by seconds, which is why a reader recomputing
{{num:dev.gb10.tok_s}} from the wall time gets a number close but not equal. When a table gives both,
read the footnote before "correcting" the table.

A practical note on reading speed tables: the three wall times here are for one fixed shape (batch
128, block 512). Change the block size or the batch and the ranking can change again, because the
balance between kernel-launch overhead and arithmetic shifts. So a throughput row is not a property of
a card — it is a property of a card, a dtype, a config and a torch version together, which is why the
reports print all four next to the number.

## Where to look in TinyLLM

The path a run takes through the hardware is decided by one small function in `tinyllm/train.py`:

```python
def autocast_for_capability(major: int, minor: int) -> tuple[str | None, bool]:
    """Autocast dtype name and GradScaler flag for a CUDA compute capability.

    sm_80+ (Ampere, Hopper, Blackwell / GB10) -> bf16, no scaler;
    sm_75 and older (Turing 2080 Ti) -> fp16 + GradScaler (no bf16 support).
    """
    if major >= 8:
        return "bfloat16", False
    return "float16", True
```

`tests/test_amp.py` pins the table — sm_75 and sm_70 map to fp16 with a scaler, sm_86, sm_80 and
sm_121 to bf16 without one, and CPU to no autocast at all. This is the device-specific difference in
Figure 21-1's middle row made explicit: the 2080 Ti has no bf16, so it runs fp16 and needs the
scaler's loss-scaling dance to keep gradients from underflowing — and in exchange it reproduces the
bf16 baseline's bpb to the sixth decimal place.

The same file holds the other GB10-specific decision:

```python
def configure_device_fallbacks(device: torch.device) -> str:
    """sm_121 (GB10) fallbacks: force the mem-efficient SDPA kernel; torch.compile stays off."""
```

On sm_121 the flash and cuDNN SDPA kernels are not usable, so every other SDPA backend is switched
off and the memory-efficient one is pinned; on every other device the function returns and leaves
the defaults alone. A reader weighing the GB10's gap now knows where to look: this function is the
only place where GB10's arithmetic path is deliberately different.

The three reports are the evidence for all of this, and they follow the checklist of standards'
`metrics.md`: config hash, manifest and tokenizer hashes, dtype, device, torch/CUDA version, wall
time, ms per iteration, tokens/s, checkpoint hash, and the frozen validation protocol
({{num:era_a.val.windows}} windows, {{num:era_a.val.targets}} targets, {{num:era_a.val.tokens}} tokens,
{{num:era_a.val.bytes}} bytes). The GB10 report adds a
cross-device table that is the source of Figure 21-1's numbers; the 2024-07-20 report has the same
table for the 2080 Ti against the A2000. Neither report mixes machines inside a single timing row.

## The lab

From the TinyLLM checkout, rebuild the A2000's throughput from its wall time and the token count:

```
python -c "tok=128*512*100000; print(tok, round(tok/10654), round(tok/9463.52))"
```

It prints the total token count {{num:era_a.a260k.train_tokens}}, then roughly the A2000's
{{num:era_a.a260k.tok_per_s}} and the GB10's {{num:dev.gb10.tok_s}} for its in-loop time — the latter matching the report
exactly because the GB10 report prints both timers. Swap in the 2080 Ti's {{num:dev.2080ti.wall_s}} s
and the number lands on {{num:dev.2080ti.tok_s}}. Then read the two reports side by side — the three
dtype/device/torch rows and the validation rows — and check that the hashes that must match
(config, manifest, tokenizer) do match across them. If your printout disagrees with a report, first
check which timer you divided by.

## Three common misreadings

**Misreading 1 — "different GPUs give different models".** In this experiment the model is the
same tensors, the same data order and the same seed; only the arithmetic order and the software stack
change. The comparison is designed to isolate exactly that, so the small spread is the measurement of
what a device changes. The three runs are one model to the third
decimal of bpb: differences of {{num:dev.delta.bpb_2080}} and {{num:dev.delta.bpb_gb10}} bpb on a
metric where the distance to the gate target is more than a tenth. The differences that actually move
this metric are data, config and protocol — chapters 12 and 14 — not the card.

**Misreading 2 — "fp16 and bf16 are the same 16 bits".** Both are sixteen-bit floats with different
splits of exponent and mantissa; bf16 trades mantissa for range, which is why it needs no loss
scaling, and why Turing (sm_75) cards, which have no bf16 units, fall back to fp16 with a GradScaler
and fp32 master weights. That the two paths land within a thousandth on bpb is a result the test
program demonstrates, not a property one may assume — and chapter 12's dtype controls (where they
exist) exist to keep the two paths honest.

**Misreading 3 — "the newest card is the fastest".** For this model the six-year-old 2080 Ti is
{{num:dev.factor.2080_vs_a2000}}× faster than the A2000 and {{num:dev.factor.gb10_vs_2080ti}}× faster
in wall time than the GB10. A 260K-parameter model is launch-bound — tiny kernels, long sequences of
them — so throughput measures host overhead as much as silicon. Never carry a tokens/s number from one
machine to another; carry the metric (bpb) and the shapes, and measure speed again where you are; rank cards on your own
config before believing a ranking from someone else's.

The numbers in the two panels also have different lifetimes. A bpb measured on this split, with this
protocol, on this config is a number another machine can check — that is what makes the left panel a
finding. A tokens/s number is true only for the pairing recorded in the right panel's reports: this
dtype, this config, this torch build, this host. Carrying it forward as a hardware verdict, especially
after the dtype or the block size changes, is the most common way a measurement becomes folklore.

### Self-check

1. From the formula, compute the relative bpb gap between the A2000 and the 2080 Ti, and say which
   decimal place it touches.
2. The GB10's bpb is {{num:dev.delta.bpb_gb10}} above the A2000's. What two causes does the report
   name, and why does it say only "consistent with"?
3. Why does the 2080 Ti path need a GradScaler while the A2000 path does not? Point at the function
   and the capability numbers.
4. Recompute the GB10's tokens/s from its wall time and from its in-loop time. Why are the two not
   equal, and which does the report print?
5. A colleague says "the GB10 is slower, so the model must be worse there". Which of the figure's two
   panels refutes the second half of that sentence?

## Evidence used in this chapter

| Number | Value | Source |
|---|---|---|
| val bpb: A2000 / 2080 Ti / GB10 | {{num:era_a.a260k.val_bpb.a2000}} / {{num:era_a.a260k.val_bpb.2080ti}} / {{num:dev.gb10.val_bpb}} | `reports/2024-05-25-a260k-baseline.md`; `reports/2024-07-20-a260k-2080ti.md`; `reports/2025-11-08-a260k-gb10.md` |
| val loss: A2000 / 2080 Ti / GB10 | {{num:era_a.a260k.val_loss}} / {{num:dev.2080ti.val_loss}} / {{num:dev.gb10.val_loss}} | the three reports |
| val ppl: A2000 / 2080 Ti / GB10 | {{num:era_a.a260k.val_ppl}} / {{num:dev.2080ti.val_ppl}} / {{num:dev.gb10.val_ppl}} | the three reports |
| bpb gaps vs A2000 | {{num:dev.delta.bpb_2080}} (2080 Ti) / {{num:dev.delta.bpb_gb10}} (GB10) | the 2080 Ti and GB10 reports |
| relative gaps | {{num:dev.rel_2080_pct}}% / {{num:dev.rel_gb10_pct}}% | the reports |
| ms per iteration | {{num:dev.a2000.ms_iter}} / {{num:dev.2080ti.ms_iter}} / {{num:dev.gb10.ms_iter}} | the reports |
| tokens/s | {{num:era_a.a260k.tok_per_s}} / {{num:dev.2080ti.tok_s}} / {{num:dev.gb10.tok_s}} | the reports |
| wall seconds | {{num:dev.a2000.wall_s}} / {{num:dev.2080ti.wall_s}} / {{num:dev.gb10.wall_s}} (GB10 in-loop {{num:dev.gb10.wall_inloop_s}}) | the reports |
| speed factors | {{num:dev.factor.2080_vs_a2000}}× (2080 Ti over A2000), {{num:dev.factor.gb10_vs_a2000}}× / {{num:dev.factor.gb10_vs_2080ti}}× (GB10) | the reports |
| tokens per iteration, total tokens | {{num:dev.tokens_per_iter}} / {{num:era_a.a260k.train_tokens}} | the reports |
| peak memory, checkpoint | {{num:dev.gb10.peak_gb}} GB / {{num:dev.gb10.ckpt_mb}} MB | `reports/2025-11-08-a260k-gb10.md` |
| GB10 smoke loss vs CPU smoke | {{num:dev.gb10.smoke_loss}} vs {{num:era_a.gate.smoke_loss}} | `reports/2025-10-18-gb10-smoke.md`; `reports/2024-06-22-gate.md` |
| autocast policy and GB10 fallback | `autocast_for_capability`, `configure_device_fallbacks` | `tinyllm/train.py`; `tests/test_amp.py` |
| gate target for bpb | {{num:era_a.gate.bpb_target}} | chapter 0's `std` / gate report |
