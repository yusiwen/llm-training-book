#!/usr/bin/env python3
"""E2 — one gradient step on the four-word table of chapter 3 (for chapter 8).

The table has four logits z = (0, ln 10, ln 6, ln 3), so the softmax row is
p = (0.05, 0.50, 0.30, 0.15) over {once, upon, a, time}. The true next token is `a`
(index 2), so the one-hot label is y = (0, 0, 1, 0). For cross-entropy with respect to the
logits the gradient is p - y; one step with learning rate 0.5 is z' = z - 0.5 * (p - y).

The script recomputes the numbers already recorded in facts/handcalc.toml (toy4.*) and
asserts them -- it defines no new numbers, so the hand calculation and this run have to
agree.

  python3 experiments/E2_gradient_step.py

Standard library only: it runs anywhere, including the gate's CPU-only environment.
"""

import math

WORDS = ["once", "upon", "a", "time"]
LOGITS = [0.0, math.log(10.0), math.log(6.0), math.log(3.0)]
TRUE = 2  # the true next token is `a`
LR = 0.5


def softmax(z: list[float]) -> list[float]:
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def main() -> int:
    p = softmax(LOGITS)
    y = [1.0 if i == TRUE else 0.0 for i in range(len(WORDS))]
    grad = [pi - yi for pi, yi in zip(p, y)]
    z2 = [z - LR * g for z, g in zip(LOGITS, grad)]
    p2 = softmax(z2)
    loss0 = -math.log(p[TRUE])
    loss1 = -math.log(p2[TRUE])

    print("table:  " + "  ".join(f"{w} {pi:.2f}" for w, pi in zip(WORDS, p)))
    print("gradient p - y:  " + "  ".join(f"{g:+.3f}" for g in grad))
    print(f"after step (lr {LR}):  p(a) {p[TRUE]:.3f} -> {p2[TRUE]:.3f}")
    print(f"loss {loss0:.3f} -> {loss1:.3f}")

    assert abs(p[TRUE] - 0.30) < 1e-9, p[TRUE]
    assert abs(p2[TRUE] - 0.424) < 5e-4, p2[TRUE]
    assert abs(loss0 - 1.204) < 5e-4 and abs(loss1 - 0.857) < 5e-4, (loss0, loss1)
    assert abs(sum(p) - 1.0) < 1e-12 and abs(sum(p2) - 1.0) < 1e-12
    print("matches facts/handcalc.toml: p_true 0.30, p_true_after 0.424, loss 1.204 -> 0.857")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
