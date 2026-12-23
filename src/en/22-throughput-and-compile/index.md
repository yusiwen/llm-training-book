<!--
status: draft
kind: measured
evidence: reports/2026-05-24-compile.md; reports/2025-07-15-throughput-2080ti.md; reports/2026-12-24-d26m-1b.md; reports/2026-12-24-d26m-2b.md; tinyllm/train.py
-->

# 22 · Throughput and compile

## The question

Two runs with the same config, the same data and the same GPU finish hours apart. What are
the numbers that explain the gap — and when does `torch.compile` actually save time?

## Intuition first

Throughput is one sentence of arithmetic: tokens per step divided by seconds per step. One
step on A-260K eats `batch × block` = {{num:dev.tokens_per_iter}} tokens, and the loop reports
how long that took: {{num:compile.a260k.eager_ms}} milliseconds in eager mode, or
{{num:compile.a260k.compiled_ms}} with `--compile` on. Divide the two and you have tokens per
second; the report prints both rows.

Figure 22-1 compares the four configs of the repo on one GB10, eager against compiled. Read the
bar pairs from left to right. The speed-up of compiled over eager is
{{num:compile.a260k.speedup}}×, {{num:compile.b1m.speedup}}×, {{num:compile.c11m.speedup}}× and
{{num:compile.d26m.speedup}}× — real, repeatable, and larger for the bigger models. Read the
heights as well: the smallest model, 44 times smaller than C-11M in parameters
({{num:launch.ratio_params}}×), takes {{num:compile.a260k.eager_ms}} ms per step against
{{num:compile.c11m.eager_ms}} ms — only 2.96× less. Its tokens per step are twice as many, so
per token it is {{num:launch.a260k.us_per_token}} µs against {{num:launch.c11m.us_per_token}} µs:
the per-token cost grew {{num:launch.ratio_us}}× while the parameter count grew 44×.

<figure>
{{#include ../../../figures/22-1-throughput-and-compile.en.svg}}
</figure>

Figure 22-1 · throughput and compile: milliseconds per optimizer step, eager against
`torch.compile`, for the four configs on GB10, with tokens/s and the run protocol on the figure

That mismatch is the whole chapter's first lesson: **a small model on a GPU is launch-bound,
not FLOP-bound.** A transformer step is a few hundred small kernel launches — one per
matmul, per norm, per attention call, each a few microseconds of CPU dispatch and a few
microseconds of GPU work. When the matrices are 64 or 128 wide, the launch time is most of the
step; when they are 384 or 512 wide, the same launches carry much heavier arithmetic and the GPU
is busy. That is why the small configs do not buy speed in proportion to their size, and why a
measurement that does not state the config (`batch × block`, dtype, device, torch version) is
not a throughput measurement at all. A fair comparison names its step size, dtype, device
and torch version before it names a speedup, and the protocol line under the bars is part of
the figure, not a footnote to be dropped.

The second lesson is about the compile column. `torch.compile` traces the Python forward pass
into a graph, fuses element-wise operations and reduces the number of launches, then runs the
compiled graph — after paying a warm-up cost of tracing and compiling the kernels. For 200
synthetic steps the totals tell you whether the warm-up has paid for itself: A-260K eager
{{num:compile.a260k.total_eager_s}} s against compiled {{num:compile.a260k.total_compiled_s}} s
— compiled is **slower** for a short run. C-11M tells the other story:
{{num:compile.c11m.total_eager_s}} s against {{num:compile.c11m.total_compiled_s}} s, so the
grid says nothing until you read the protocol: the steady-state column is over the last fifty of
the two hundred steps (steps 150–199), which excludes warm-up, while the total column includes
it.

A throughput number is meaningless without its protocol, which is why Figure 22-1 prints the
protocol on the figure. Four things have to be named. What the tokens are: synthetic ids (a
random batch drawn from the vocabulary, which measures the loop and nothing about data
loading) or real sampled windows from chapter 14. How big the step is: `batch × block`, and
whether validation runs are inside the timing. Whatever warm-up was excluded — here the steady
state is read from the last two of the periodic log lines, steps 150–199, so tracing time is not
in the rate. And the machine: device, dtype, torch version. The A-260K baseline of 2024 took
{{num:era_a.a260k.wall}} for {{num:era_a.a260k.iters}} steps on the A2000 at
{{num:era_a.a260k.ms_per_iter}} ms/iter — a real run with validation inside — while the same
config's 200 synthetic steps on the GB10 print {{num:compile.a260k.eager_ms}} ms/iter: two
defensible numbers that would be nonsense to compare as "faster". The 2080 Ti report quantifies that gap: its synthetic 500-step rate
({{num:tput2080.tok_s}} tok/s) is about three percent faster than the real end-to-end run
({{num:dev.2080ti.tok_s}} tok/s), which also loads the data and runs the periodic validation
evaluations that print those `VAL` lines.

The same protocol discipline applies to memory, which compile also moves. Fusing a handful of
element-wise operations means their intermediate tensors never exist as separate allocations, so
the peak drops: A-260K from {{num:compile.a260k.peak_eager_gb}} to
{{num:compile.a260k.peak_compiled_gb}} GB, C-11M from {{num:compile.c11m.peak_eager_gb}} to
{{num:compile.c11m.peak_compiled_gb}} GB. That is a side effect, not the goal — but on a unified
memory machine like the GB10, where the GPU and the host share one pool, a lower peak is worth
noting in a report for the same reason a throughput number is: it decides what else fits on the
machine.

And the reason anyone cares about ms/iter at all is the projection to the run you are about to
start: multiply steps by ms/iter. A-260K's 100k steps at the eager rate come to
{{num:compile.a260k.hours_eager}} hours and at the compiled rate
{{num:compile.a260k.hours_compiled}} hours; C-11M's 30,500 steps are
{{num:compile.c11m.hours_eager}} hours eager against {{num:compile.c11m.hours_compiled}}
compiled. That projection is a promise about wall time, and like every promise it is only as
good as the protocol behind the per-step number.

One more piece of vocabulary before the arithmetic. A GPU does not run a step as one
instruction; the framework submits a stream of *kernel launches*, each a small function call the
CPU makes and the GPU executes asynchronously. For a 64-wide hidden state a matmul is a tiny
grid: the GPU finishes it before the CPU has finished queueing the next ones, so the step is
as long as the queue of launches is deep. That is what "launch-bound" means in practice, and
why the cure is either a bigger matrix (a larger config) or fewer launches (fusing them —
which is precisely what `torch.compile` does).

## The formula

Three lines of arithmetic cover the report. Tokens per second:

$$ \text{tok/s} = \frac{\text{batch} \times \text{block}}{t_{\text{step}} / 1000} $$

and the effective TFLOPs the reports also print, with the usual $6ND$ FLOPs per token:

$$ \text{TFLOPs} = \frac{6 \\, N \cdot \text{tok/s}}{10^{12}} $$

For A-260K at {{num:compile.a260k.eager_tok_s}} tok/s that is {{num:flops.a260k.eager}} TFLOPs
(compiled: {{num:compile.a260k.compiled_tok_s}} tok/s, {{num:flops.a260k.compiled}} TFLOPs); for
C-11M, {{num:flops.c11m.eager}} against {{num:flops.c11m.compiled}}. Read those next to each
device's own peak: the same arithmetic on the 2080 Ti's {{num:tput2080.tok_s}} tok/s gives
{{num:tput2080.tflops}} TFLOPs, the figure that report prints — one number per line, never a
"speedup" without a denominator.

And the break-even question, which is a subtraction: the total of a short run includes the
compile warm-up, so the steps at which compiled catches up is

$$ n^{*} = \frac{T_{\text{compiled}} - N \\, t_{\text{compiled}}}{t_{\text{eager}} - t_{\text{compiled}}} $$

with the times in seconds and $N$ = 200 the number of steps in the run. Plug A-260K in:
({{num:compile.a260k.total_compiled_s}} s − 200 × {{num:compile.a260k.compiled_ms}} ms) divided by
the difference of the two step times ({{num:compile.a260k.eager_ms}} −
{{num:compile.a260k.compiled_ms}} ms) ≈ {{num:compile.a260k.crossover_steps}} steps; C-11M:
{{num:compile.c11m.crossover_steps}} steps; D-26M: {{num:compile.d26m.crossover_steps}} steps. The bigger the model, the sooner compile wins —
which is why the report's advice is not "use compile" but "use compile for longer runs and big
configs".

Two full-length D-26M runs later confirmed the steady rate over whole schedules, not only a
200-step bench: 1B tokens ({{num:d26m_1b.steps}} steps) averaged {{num:d26m_1b.tok_s}} tok/s in
{{num:d26m_1b.wall_s}} s, and 2B tokens ({{num:d26m_2b.steps}} steps) averaged {{num:d26m_2b.tok_s}}
tok/s in {{num:d26m_2b.wall_s}} s — both `--compile`, with the warm-up and the validation inside
the same wall clock (`reports/2026-12-24-d26m-1b.md`, `reports/2026-12-24-d26m-2b.md`).

## Where to look in TinyLLM

`tinyllm/train.py` keeps the switch deliberately tiny:

```python
def wrap_model_for_compile(model: torch.nn.Module, enabled: bool) -> torch.nn.Module:
    """Optionally wrap the model with torch.compile; eager execution stays the default."""
    if not enabled:
        return model
    return torch.compile(model)
```

Three details around it are the design. First, the compiled wrapper is never the object that
holds the weights: `base_model = Llama(cfg)`, the optimizer is built on `base_model`, and only the
forward/backward path goes through the wrapper — `model = wrap_model_for_compile(base_model,
args.compile)` — which is why checkpoints and evaluation keep working with the same
`base_model`. Second, `configure_device_fallbacks` pins the SDPA kernel on GB10 to
`mem_efficient` (flash and cuDNN are not usable there) and its docstring says the default stays
eager. Third, the timing comes from the loop itself: `row["tok_per_s"] = tok_total / elapsed`
is written at every log interval, so the report columns are read off the last lines of a log, not
re-timed by hand. `tests/test_compile.py` holds the two assertions that keep the switch honest:
false is the identity function, true calls `torch.compile` on the model it was given.

The throughput columns of a report are the loop's own row fields, written at every log interval:

```python
row["tok_per_s"] = tok_total / elapsed
row["tflops"] = 6.0 * n_params * tok_total / elapsed / 1e12
row["peak_mem_gb"] = ...
row["elapsed_s"] = elapsed
```

So the "steady state" columns of the compile report are literally the last two `STEP` lines of
the log, and the "total" columns are the run's final `elapsed_s` — no separate stopwatch, no
re-typing. `scripts/verify.sh` uses the same loop for its 20-step CPU determinism smoke, which is
why even a machine without a GPU exercises the exact code path that produces these numbers.

Where the numbers came from matters as much as the code. `docs/hardware.md` records the device
order pitfall (torch sees the 2080 Ti as `cuda:0` and the A2000 as `cuda:1` on host45, the reverse
of `nvidia-smi`) and the precision rule (`autocast_for_capability`: bf16 for sm_80 and up, fp16
plus a GradScaler below). The 2025-07-15 report is the same config on the 2080 Ti in fp16:
{{num:tput2080.tok_s}} tok/s and {{num:tput2080.ms_iter}} ms/iter over 500 synthetic steps, with
the real end-to-end run cross-checked at {{num:dev.2080ti.tok_s}} tok/s — about three percent
slower because it loads data and evaluates. The GB10 numbers in chapter 21 come from the same
loop with the same logging, which is why they can be put next to these.

## The lab

Recompute the two headline numbers of the compile report from its own columns: tokens per
step divided by milliseconds per step, and the effective TFLOPs that follows.

```
python3 -c "print(round(65536/0.09294), round(65536/0.05278)); print(round(6*260032*(65536/0.05278)/1e12, 3))"
```

It prints the eager and compiled rates to the nearest token ({{num:compile.a260k.eager_tok_s}}
and {{num:compile.a260k.compiled_tok_s}} in the table, within a rounding of the printed ms/iter)
and the effective TFLOPs of the compiled pass — {{num:flops.a260k.compiled}}.
Then compute the break-even step with the formula:

```
python3 -c "print((25.67-200*0.05278)/(0.09294-0.05278))"
```

{{num:compile.a260k.crossover_steps}} — the same number the chapter computed by hand.

## Common misreadings

**Misreading 1 — "the small model is faster, so it trains faster".** Per *step* yes, per FLOP
no: the small model's step is dominated by fixed per-launch cost, so it neither runs 44 times
faster nor scales down. And a wall-clock for one config says nothing about another: compare
ms/iter only at the same `batch × block`, dtype, device and torch version, and state them on the
figure (this book's rule: the protocol is printed on the figure, see Figure 22-1).

**Misreading 2 — "compile makes everything one-and-a-half times faster".** The gains here are
{{num:compile.a260k.speedup}}× to {{num:compile.c11m.speedup}}× in *steady state*; the total for
a 200-step run is worse than eager for the smallest config
({{num:compile.a260k.total_compiled_s}} s against {{num:compile.a260k.total_eager_s}} s) because
tracing and compiling cost about fifteen seconds of the run. Compile is a trade: you pay a
fixed warm-up to buy a smaller per-step cost; the break-even is at
{{num:compile.a260k.crossover_steps}} steps for A-260K and {{num:compile.c11m.crossover_steps}}
for C-11M.

**Misreading 3 — "the effective TFLOPs number is the GPU's earned performance".** It is
$6ND/t$ — six FLOPs per parameter per token times model size times token rate — which counts the
arithmetic that a forward-plus-backward *would* do, not the arithmetic the hardware is busy
with. On a launch-bound small config most of the wall time is dispatch, so TFLOPs reads
{{num:flops.a260k.eager}} on a chip whose peak is orders of magnitude higher; the number is
useful only for comparing configs and devices measured the same way — a comparison metric,
and never a utilisation figure for the hardware.

### Self-check

1. A step takes {{num:compile.c11m.compiled_ms}} ms on 32,768 tokens. What is its tok/s? Check
   against the report's {{num:compile.c11m.compiled_tok_s}}.
2. Why does A-260K's step cost only about three times less time than C-11M's when it has
   {{num:launch.ratio_params}}× fewer parameters?
3. From the formula, how many steps does B-1.4M need before compile wins? (Warm-up
   {{num:compile.b1m.warm_s}} s, saving {{num:compile.b1m.eager_ms}} minus
   {{num:compile.b1m.compiled_ms}} ms per step.)
4. What exactly is being measured in the "steady state" column, and why is it not the same thing
   as the "total" column?
5. The 2080 Ti's synthetic 500-step run reaches {{num:tput2080.tok_s}} tok/s and the real
   100k-step run {{num:dev.2080ti.tok_s}} tok/s. Where do the three percent go?

## Evidence used in this chapter

| Quantity | Value | Source |
|---|---|---|
| GB10 compile speed-ups (A / B / C / D) | {{num:compile.a260k.speedup}}× / {{num:compile.b1m.speedup}}× / {{num:compile.c11m.speedup}}× / {{num:compile.d26m.speedup}}× | `reports/2026-05-24-compile.md` |
| eager ms/iter (A / B / C / D) | {{num:compile.a260k.eager_ms}} / {{num:compile.b1m.eager_ms}} / {{num:compile.c11m.eager_ms}} / {{num:compile.d26m.eager_ms}} | same report |
| compiled ms/iter (A / B / C / D) | {{num:compile.a260k.compiled_ms}} / {{num:compile.b1m.compiled_ms}} / {{num:compile.c11m.compiled_ms}} / {{num:compile.d26m.compiled_ms}} | same report |
| tokens/s eager / compiled (A-260K) | {{num:compile.a260k.eager_tok_s}} / {{num:compile.a260k.compiled_tok_s}} | same report |
| 200-step totals, A-260K | {{num:compile.a260k.total_eager_s}} s / {{num:compile.a260k.total_compiled_s}} s | same report |
| peak memory eager / compiled (C-11M) | {{num:compile.c11m.peak_eager_gb}} / {{num:compile.c11m.peak_compiled_gb}} GB | same report |
| 2080 Ti A-260K synthetic 500 steps | {{num:tput2080.ms_iter}} ms/iter, {{num:tput2080.tok_s}} tok/s, {{num:tput2080.tflops}} TFLOPs | `reports/2025-07-15-throughput-2080ti.md` |
| 2080 Ti real 100k steps | {{num:dev.2080ti.tok_s}} tok/s | `reports/2024-07-20-a260k-2080ti.md` |
| per-token time | {{num:launch.a260k.us_per_token}} / {{num:launch.c11m.us_per_token}} µs | hand calculation (`facts/handcalc.toml`) |
| break-even steps (A / C / D) | {{num:compile.a260k.crossover_steps}} / {{num:compile.c11m.crossover_steps}} / {{num:compile.d26m.crossover_steps}} | hand calculation; same report |
| the switch | `wrap_model_for_compile`, `--compile` | `tinyllm/train.py`; `tests/test_compile.py` |
| D-26M full-length compiled runs | 1B: {{num:d26m_1b.tok_s}} tok/s, {{num:d26m_1b.wall_s}} s; 2B: {{num:d26m_2b.tok_s}} tok/s, {{num:d26m_2b.wall_s}} s | `reports/2026-12-24-d26m-1b.md`; `reports/2026-12-24-d26m-2b.md` |
