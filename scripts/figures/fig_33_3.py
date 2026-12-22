"""Chapter 33, figure 3 (G-type) — what the clip does.

The clipped surrogate min(rA, clip(r)A) for a positive and a negative advantage as a
function of the probability ratio r, with the two kinks at 1 - eps and 1 + eps. The toy
levels and the clip bounds all come from facts/handcalc.toml (ppo.*): clip range 0.8/1.2,
positive-advantage flat 1.2, negative-advantage flat -0.8. The curves are exact piecewise
linear functions; nothing here is a measurement.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "33-3-what-the-clip-does"


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    lo, hi = float(f["ppo.clip.low"]), float(f["ppo.clip.high"])
    pos_flat = float(f["ppo.toy.pos.clipA"])       # 1.2: positive advantage, after the clip
    neg_flat = float(f["ppo.toy.low.neg.clipA"])   # -0.8: negative advantage, before the clip

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 450" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    x0, x1, y0, y1 = 110.0, 700.0, 90.0, 350.0
    rmin, rmax = 0.6, 1.4
    vmax = 1.6

    def X(r: float) -> float:
        return x0 + (r - rmin) / (rmax - rmin) * (x1 - x0)

    def Y(v: float) -> float:
        return (y0 + y1) / 2 - v / vmax * (y1 - y0) / 2

    # the trust region [1 - eps, 1 + eps]
    out.append(f'<rect x="{X(lo):.1f}" y="{y0:.0f}" width="{X(hi) - X(lo):.1f}" height="{y1 - y0:.0f}" '
               f'fill="currentColor" opacity="0.07"/>')
    out.append(f'<text x="{(X(lo) + X(hi)) / 2:.0f}" y="{y0 + 16:.0f}" fill="currentColor" font-size="11" '
               f'text-anchor="middle" opacity="0.75">{{{{band}}}}</text>')

    # axes: y at x0, the zero line across
    out.append(f'<path d="M{x0:.0f} {y0:.0f} V{y1:.0f} H{x1:.0f}" fill="none" stroke="currentColor" '
               f'stroke-width="1.1" opacity="0.7"/>')
    out.append(f'<path d="M{x0:.0f} {Y(0):.0f} H{x1:.0f}" fill="none" stroke="currentColor" '
               f'stroke-width="1" stroke-dasharray="5 4" opacity="0.45"/>')
    out.append('<text x="34" y="220" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.85" '
               'transform="rotate(-90 34 220)">{{yaxis}}</text>')
    out.append('<text x="405" y="414" fill="currentColor" font-size="11" text-anchor="middle" '
               'opacity="0.85">{{xaxis}}</text>')

    # the two kinks
    for r, slot in ((lo, "lo_lab"), (hi, "hi_lab")):
        out.append(f'<path d="M{X(r):.1f} {y0:.0f} V{y1:.0f}" fill="none" stroke="currentColor" '
                   f'stroke-width="1" stroke-dasharray="5 4" opacity="0.45"/>')
        out.append(f'<text x="{X(r):.1f}" y="{y1 + 20:.0f}" fill="currentColor" font-size="11" '
                   f'text-anchor="middle" opacity="0.85">{{{{{slot}}}}}</text>')
    out.append(f'<text x="{X(lo):.1f}" y="{y1 + 38:.0f}" fill="currentColor" font-size="12" '
               f'text-anchor="middle">{f["ppo.clip.low"]}</text>')
    out.append(f'<text x="{X(hi):.1f}" y="{y1 + 38:.0f}" fill="currentColor" font-size="12" '
               f'text-anchor="middle">{f["ppo.clip.high"]}</text>')

    # y ticks: the positive flat level, zero, the negative flat level
    for v, label in ((pos_flat, f["ppo.clip.high"]), (0.0, "0"), (neg_flat, f["ppo.toy.low.neg.clipA"])):
        out.append(f'<text x="{x0 - 12:.0f}" y="{Y(v) + 4:.1f}" fill="currentColor" font-size="11" '
                   f'text-anchor="end" opacity="0.8">{label}</text>')

    # positive advantage: rises with r to 1.2, then flat
    pos = [(rmin, rmin), (hi, pos_flat), (rmax, pos_flat)]
    out.append('<path d="M' + " L".join(f"{X(r):.1f} {Y(v):.1f}" for r, v in pos) +
               '" fill="none" stroke="currentColor" stroke-width="2"/>')

    # negative advantage: flat at -0.8 up to 0.8, then falls as -r
    neg = [(rmin, neg_flat), (lo, neg_flat), (rmax, -rmax)]
    out.append('<path d="M' + " L".join(f"{X(r):.1f} {Y(v):.1f}" for r, v in neg) +
               '" fill="none" stroke="currentColor" stroke-width="2" opacity="0.75"/>')

    # the two kink points
    for r, v in ((hi, pos_flat), (lo, neg_flat)):
        out.append(f'<circle cx="{X(r):.1f}" cy="{Y(v):.1f}" r="4.5" fill="currentColor"/>')

    out.append(f'<text x="{(X(hi) + x1) / 2:.0f}" y="{Y(pos_flat) - 10:.1f}" fill="currentColor" '
               f'font-size="11" text-anchor="middle">{{{{pos_adv}}}}</text>')
    out.append(f'<text x="{(x0 + X(lo)) / 2 + 4:.0f}" y="{Y(neg_flat) - 16:.1f}" fill="currentColor" '
               f'font-size="11" text-anchor="middle">{{{{neg_adv}}}}</text>')

    out.append('<text x="24" y="438" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
