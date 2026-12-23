#!/usr/bin/env python3
"""E8 — the D-26M ladder: 0.5B -> 1B -> 2B tokens, tokens per parameter and 6ND compute.

Chapter 20 printed D-26M at the half schedule (0.5B tokens) as the open question — a bigger
model starved of tokens is not a counter-example to scaling, it is a run to extend. That
extension was run (1B and 2B tokens, same schedule, same seed); this experiment does the
arithmetic that puts the three runs on the same tokens-per-parameter and compute axes.

Measured inputs (reports/2026-06-20-d26m.md, reports/2026-12-24-d26m-1b.md,
reports/2026-12-24-d26m-2b.md, reports/2026-04-25-c11m.md):
  D-26M 0.5B: val bpb 0.439991, val loss 1.121691
  D-26M 1B:   val bpb 0.409138, val loss 1.043035
  D-26M 2B:   val bpb 0.385990, val loss 0.984023
  C-11M 1B:   val bpb 0.436430, val loss 1.112613 (for reference)
  D-26M parameters: 25,960,960; C-11M: 11,408,256

Run with any python3 (standard library only):

    python3 experiments/E8_d26m_ladder.py
"""

from __future__ import annotations

PARAMS_D = 25_960_960
PARAMS_C = 11_408_256
RUNS = (
    ("D-26M 0.5B", 499_712_000, 0.439991, 1.121691),
    ("D-26M 1B", 999_424_000, 0.409138, 1.043035),
    ("D-26M 2B", 1_998_848_000, 0.385990, 0.984023),
)
C_1B = (0.436430, 1.112613)


def main() -> int:
    print(f"D-26M parameters: {PARAMS_D:,}   C-11M: {PARAMS_C:,}")
    print(f"C-11M 1B reference: val bpb {C_1B[0]:.6f}, val loss {C_1B[1]:.6f}")
    print("run          tokens          tokens/param   PFLOPs(6ND)   val bpb    val loss")
    for name, tokens, bpb, loss in RUNS:
        tpp = tokens / PARAMS_D
        pflops = 6 * PARAMS_D * tokens / 1e15
        print(f"{name:<12} {tokens:>13,}   {tpp:>12.2f}   {pflops:>12.1f}   {bpb:.6f}   {loss:.6f}")
    p0 = 6 * PARAMS_D * RUNS[0][1] / 1e15
    p2 = 6 * PARAMS_D * RUNS[2][1] / 1e15
    c_pf = 6 * PARAMS_C * 999_424_000 / 1e15
    c_tokens = 999_424_000
    print(f"compute vs C-11M 1B ({c_pf:.1f} PFLOPs): 1B "
          f"{(PARAMS_D * RUNS[1][1]) / (PARAMS_C * c_tokens):.2f}x, 2B "
          f"{(PARAMS_D * RUNS[2][1]) / (PARAMS_C * c_tokens):.2f}x")
    print(f"bpb delta vs C-11M 0.436430: 0.5B {RUNS[0][2]-C_1B[0]:+.6f},"
          f" 1B {RUNS[1][2]-C_1B[0]:+.6f}, 2B {RUNS[2][2]-C_1B[0]:+.6f}")
    print(f"PFLOPs check: 0.5B {p0:.1f}, 1B {RUNS[1][1] * 6 * PARAMS_D / 1e15:.1f},"
          f" 2B {p2:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
