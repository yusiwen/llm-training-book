#!/usr/bin/env python3
"""E6 — response-only loss: the same NLL, a window that starts after the prompt.

A dialogue rendered as tokens is
    prompt tokens | response tokens
and the two objectives differ only in which positions are scored:

  * "all tokens": every non-pad target, the pretraining objective (chapters 4 and 9);
  * "response only": the prompt's positions get label -1, F.cross_entropy's ignore_index, so
    the mean is over the response targets alone.

This script does the arithmetic on a five-target toy with probabilities chosen so every -log p
is a whole multiple of ln 2, so the two losses can be read exactly:

    target      1        2        3       4        5
    prob       1/2      1/2      1/4     1/8      1/16
    role       prompt   prompt   response  response  response

    python3 experiments/E6_mask_loss.py

Standard library only: it runs anywhere, including the gate's CPU-only environment.
"""

from __future__ import annotations

import math

PROBS = [0.5, 0.5, 0.25, 0.125, 0.0625]
PROMPT = 2  # the first two targets belong to the prompt and get label -1


def mean_nll(ps: list[float]) -> float:
    return sum(-math.log(p) for p in ps) / len(ps)


def main() -> int:
    nats = [-math.log(p) for p in PROBS]
    all_mean = mean_nll(PROBS)
    resp_mean = mean_nll(PROBS[PROMPT:])
    print("per-target -log p (nats): " + "  ".join(f"{v:.6f}" for v in nats))
    print(f"all tokens   : {len(PROBS)} targets  mean {all_mean:.6f} nats  ppl {math.exp(all_mean):.6f}")
    print(f"response only: {len(PROBS) - PROMPT} targets  mean {resp_mean:.6f} nats  ppl {math.exp(resp_mean):.6f}")
    print(f"labeled -1   : {PROMPT} prompt targets (excluded from both the sum and the count)")
    print(f"ratio response/all: {resp_mean / all_mean:.6f}")

    # exact values: sums are whole multiples of ln 2
    assert abs(all_mean - 2.2 * math.log(2)) < 1e-12
    assert abs(resp_mean - 3.0 * math.log(2)) < 1e-12
    assert abs(math.exp(resp_mean) - 8.0) < 1e-9
    print("exact: all = (11/5) ln 2, response = 3 ln 2 (ppl 8); matches facts/handcalc.toml e6.*")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
