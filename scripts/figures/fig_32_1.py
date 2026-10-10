"""Chapter 32, figure 1 (G-type; the plan lists it as an S-type) — Bradley–Terry, one pair.

The pair loss -ln sigma(margin) against the margin delta = r(chosen) - r(rejected), with the
chapter's two hand-calculated toy pairs marked on the curve: the right-way pair (0.80 -> 0.371101)
and the reversed pair (-1.20 -> 1.463282), plus the tie line at ln 2. The curve is exact
(ln(1 + exp(-margin))); the marked numbers are the hand calculation in facts/handcalc.toml.
"""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "32-1-bradley-terry-one-pair"


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 420" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    x0, x1, y0, y1 = 110.0, 680.0, 100.0, 330.0
    dmin, dmax = -2.4, 3.0
    lmax = 2.4

    def X(d: float) -> float:
        return x0 + (d - dmin) / (dmax - dmin) * (x1 - x0)

    def Y(loss: float) -> float:
        return y1 - loss / lmax * (y1 - y0)

    def loss_at(m: float) -> float:
        return math.log(1.0 + math.exp(-m))

    # axes
    out.append(f'<path d="M{x0:.0f} {y0:.0f} V{y1:.0f} H{x1:.0f}" fill="none" stroke="currentColor" stroke-width="1.1" opacity="0.7"/>')
    out.append('<text x="386" y="358" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.85">{{xaxis}}</text>')
    out.append('<text x="42" y="215" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.85" transform="rotate(-90 42 215)">{{yaxis}}</text>')

    # the tie line: margin 0, loss ln 2
    tie_x = X(0.0)
    tie_y = Y(float(f["rm.tie.loss"]))
    out.append(f'<path d="M{tie_x:.1f} {y0:.0f} V{y1:.0f}" fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="5 4" opacity="0.55"/>')
    out.append(f'<path d="M{x0:.0f} {tie_y:.1f} H{tie_x:.1f}" fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="5 4" opacity="0.4"/>')
    out.append(f'<circle cx="{tie_x:.1f}" cy="{tie_y:.1f}" r="3.5" fill="currentColor" opacity="0.55"/>')

    # the curve: loss = ln(1 + exp(-margin))
    pts = []
    steps = 80
    for i in range(steps + 1):
        m = dmin + (dmax - dmin) * i / steps
        pts.append(f"{X(m):.1f} {Y(loss_at(m)):.1f}")
    out.append(f'<path d="M{" L".join(pts)}" fill="none" stroke="currentColor" stroke-width="1.8"/>')

    # the hand-calculated pair (right way round)
    gx = X(float(f["rm.pair1.margin"]))
    gy = Y(float(f["rm.pair1.loss"]))
    out.append(f'<path d="M{gx:.1f} {gy:.1f} V{y1:.0f}" fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="3 3" opacity="0.45"/>')
    out.append(f'<circle cx="{gx:.1f}" cy="{gy:.1f}" r="5" fill="currentColor"/>')

    # the reversed pair (the RM ranks the rejected response higher)
    bx = X(float(f["rm.pair2.margin"]))
    by = Y(float(f["rm.pair2.loss"]))
    out.append(f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="5" fill="currentColor" opacity="0.85"/>')

    out.append(f'<circle cx="524" cy="80" r="4" fill="currentColor"/>')
    out.append('<text x="536" y="84" fill="currentColor" font-size="11">{{pt_good}}</text>')
    out.append(f'<circle cx="524" cy="104" r="4" fill="currentColor" opacity="0.85"/>')
    out.append('<text x="536" y="108" fill="currentColor" font-size="11" opacity="0.9">{{pt_bad}}</text>')
    out.append(f'<circle cx="524" cy="128" r="3.5" fill="currentColor" opacity="0.55"/>')
    out.append('<text x="536" y="132" fill="currentColor" font-size="11" opacity="0.75">{{tie}}</text>')
    out.append('<text x="24" y="392" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append('<text x="24" y="410" fill="currentColor" font-size="11" opacity="0.6">{{foot_note2}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
