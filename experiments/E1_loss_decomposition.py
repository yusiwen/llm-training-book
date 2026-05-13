#!/usr/bin/env python3
"""E1 — the loss decomposes: sum(-log p) over scored targets / N == the report's val loss.

`evaluate_tokens` accumulates `ce * valid` into `total_loss` and `valid.sum()` into `n_targets`
and divides at the end; the three per-position bins in the report are the same sums split into
three groups of positions. So the published bin table must recombine into the published val
loss:

    sum_b loss_b * targets_b / sum_b targets_b  ==  val loss

This script does that recombination for both gpt4-clean reports (A-260K, C-11M) using only the
numbers printed in the reports. It does not re-run a checkpoint and touches no GPU: it checks
an arithmetic identity the report's own table has to satisfy, and prints what each bin group
carries. The residual is the rounding of the printed six-decimal bin losses.

    python3 experiments/E1_loss_decomposition.py

Standard library only: it runs anywhere, including the gate's CPU-only environment.
"""

from __future__ import annotations

# (loss, scored targets) per position bin, copied from the reports' per-position tables.
RUNS = {
    "A-260K": {
        "source": "reports/2026-04-18-a260k-gpt4clean.md",
        "val_loss": 1.574107,
        "bins": [(1.417893, 673772), (1.588661, 1742103), (1.757544, 435570)],
    },
    "C-11M": {
        "source": "reports/2026-04-25-c11m.md",
        "val_loss": 1.112613,
        "bins": [(1.077903, 653279), (1.122389, 1344477), (1.166630, 176451)],
    },
}
TOL = 1e-6  # six-decimal rounding of the printed bin losses


def main() -> int:
    for name, run in RUNS.items():
        bins = run["bins"]
        n_total = sum(n for _, n in bins)
        nll = [loss * n for loss, n in bins]
        total_nll = sum(nll)
        mean = total_nll / n_total
        diff = mean - run["val_loss"]
        print(f"{name} ({run['source']})")
        print(f"  scored targets: {n_total:,}   total -log p: {total_nll:,.2f} nats")
        for i, ((loss, n), s) in enumerate(zip(bins, nll), start=1):
            print(f"  bin {i}: loss {loss:.6f}  targets {n:,} ({100 * n / n_total:4.1f}%)"
                  f"  nll {s:,.2f} ({100 * s / total_nll:4.1f}% of the loss)")
        print(f"  reported val loss {run['val_loss']:.6f}   recombined {mean:.6f}"
              f"   diff {diff:+.2e}")
        assert abs(diff) < TOL, (name, diff)
    print("the bins recombine into the reported val loss on both reports; "
          "sum(-log p) / N == val loss")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
