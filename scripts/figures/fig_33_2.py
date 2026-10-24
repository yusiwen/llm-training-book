"""Chapter 33, figure 2 (G-type; the plan lists it as an S-type) — reward up, KL up.

A schematic, not a measurement: the reward model's score and a gold judge's score against the
distance from the reference, with three leash strengths stopping at three points. Past the gold
peak the reward-model score keeps rising while the gold score falls — where reward hacking
starts. No numeric labels: the figure is stamped *schematic — not measured*. The curves are
made-up shapes chosen to carry the argument, not fitted to any run.
"""

from __future__ import annotations

import math

BASE = "33-2-reward-up-kl-up"

X0, Y0, X1, Y1 = 96.0, 84.0, 700.0, 352.0


def _s(name: str) -> str:
    return "{{" + name + "}}"


def _x(t: float) -> float:
    return X0 + t * (X1 - X0)


def _y(v: float) -> float:
    return Y1 - v * (Y1 - Y0)


def _proxy(t: float) -> float:
    """Reward-model score: rises fast, then saturates."""
    return 0.92 * (1.0 - math.exp(-3.2 * t)) / (1.0 - math.exp(-3.2))


def _gold(t: float) -> float:
    """Gold score: rises to a peak, then falls — the over-optimisation shape."""
    return 0.66 * math.exp(-(((t - 0.35) / 0.26) ** 2)) + 0.04


def _path(fn) -> str:
    pts = [f"{_x(i / 60):.1f} {_y(fn(i / 60)):.1f}" for i in range(61)]
    return "M" + " L".join(pts)


def master() -> str:
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 500" role="img" '
           f'aria-label="{_s("aria")}">']
    out.append(f'<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{_s("head")}</text>')
    out.append(f'<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{_s("sub")}</text>')

    # axes
    out.append(f'<path d="M{X0:.0f} {Y0:.0f} V{Y1:.0f} H{X1:.0f}" fill="none" stroke="currentColor" '
               'stroke-width="1.1" opacity="0.7"/>')
    out.append(f'<text x="{(X0 + X1) / 2:.0f}" y="{Y1 + 26:.0f}" fill="currentColor" font-size="11" '
               f'text-anchor="middle" opacity="0.85">{_s("xaxis")}</text>')
    out.append(f'<text x="42" y="{(Y0 + Y1) / 2:.0f}" fill="currentColor" font-size="11" '
               f'text-anchor="middle" opacity="0.85" transform="rotate(-90 42 {(Y0 + Y1) / 2:.0f})">'
               f'{_s("yaxis")}</text>')

    # the gold peak: past this line the reward-model score keeps rising, the gold score falls
    tx = _x(0.35)
    out.append(f'<path d="M{tx:.1f} {Y0 + 16:.0f} V{Y1:.0f}" fill="none" stroke="currentColor" '
               'stroke-width="1" stroke-dasharray="5 4" opacity="0.55"/>')
    out.append(f'<circle cx="{tx:.1f}" cy="{_y(_gold(0.35)):.1f}" r="4" fill="currentColor" opacity="0.85"/>')
    out.append(f'<text x="480" y="100" fill="currentColor" font-size="11" text-anchor="middle" '
               f'opacity="0.85">{_s("peak")}</text>')

    # the two curves
    out.append(f'<path d="{_path(_gold)}" fill="none" stroke="currentColor" stroke-width="1.4" '
               'stroke-dasharray="6 4" opacity="0.85"/>')
    out.append(f'<path d="{_path(_proxy)}" fill="none" stroke="currentColor" stroke-width="1.8"/>')

    # legend (inside the plot, top left)
    out.append(f'<path d="M112 100 H144" fill="none" stroke="currentColor" stroke-width="1.8"/>')
    out.append(f'<text x="152" y="104" fill="currentColor" font-size="11" opacity="0.85">{_s("proxy")}</text>')
    out.append(f'<path d="M112 124 H144" fill="none" stroke="currentColor" stroke-width="1.4" '
               'stroke-dasharray="6 4" opacity="0.85"/>')
    out.append(f'<text x="152" y="128" fill="currentColor" font-size="11" opacity="0.85">{_s("gold")}</text>')

    # three leash strengths: where each beta stops (p'(t) = beta on the reward-model curve)
    for beta, slot, dx, dy, anchor in ((1.2, "stop_hi", 10, 16, "start"),
                                       (0.5, "stop_mid", 10, 16, "start"),
                                       (0.18, "stop_lo", 10, -8, "start")):
        t = -math.log(beta / 3.069) / 3.2
        out.append(f'<circle cx="{_x(t):.1f}" cy="{_y(_proxy(t)):.1f}" r="5" fill="currentColor"/>')
        out.append(f'<text x="{_x(t) + dx:.1f}" y="{_y(_proxy(t)) + dy:.1f}" fill="currentColor" '
                   f'font-size="11" text-anchor="{anchor}" opacity="0.9">{_s(slot)}</text>')

    out.append(f'<text x="318" y="300" fill="currentColor" font-size="11" opacity="0.9">{_s("hack")}</text>')

    # stamp and foot note
    out.append('<rect x="247" y="396" width="266" height="30" rx="4" fill="none" stroke="currentColor" '
               'stroke-width="1" stroke-dasharray="4 3" opacity="0.8"/>')
    out.append(f'<text x="380" y="416" fill="currentColor" font-size="12" text-anchor="middle" '
               f'opacity="0.9">{_s("stamp")}</text>')
    out.append(f'<text x="24" y="456" fill="currentColor" font-size="11" opacity="0.7">{_s("foot_note")}</text>')
    out.append(f'<text x="24" y="478" fill="currentColor" font-size="11" opacity="0.6">{_s("foot_note2")}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
