"""Chapter 38, figure 2 (G-type) — the bar campaign: held-out pair loss reduction by run.

Five horizontal bars, each the reduction (1 - L_after / L_base) against the run's own base,
with a dashed vertical line at the pre-registered 20 % bar (0.8 x base). Values come from
facts/numbers.toml (report records); the bar position is computed, not typed.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "38-2-the-bar-campaign"

RUNS = [
    ("r1", "sft.r0.reduction"),
    ("r2", "sft.d1.reduction"),
    ("r3", "sft.probe.reduction"),
    ("r4", "sft.s1.reduction"),
    ("r5", "sft.s2.reduction"),
]
PCT_MAX = 25.0
X0, W = 200, 480
Y0, BAR_H, GAP = 104, 26, 24


def _facts() -> dict[str, str]:
    data = tomllib.loads((ROOT / "facts" / "numbers.toml").read_text(encoding="utf-8"))
    return {row["key"]: str(row["value"]) for row in data["number"]}


def master() -> str:
    f = _facts()
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 430" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    # axis ticks
    for tick in (0, 5, 10, 15, 20, 25):
        x = X0 + W * tick / PCT_MAX
        out.append(f'<line x1="{x:.1f}" y1="86" x2="{x:.1f}" y2="348" stroke="currentColor" stroke-width="0.6" opacity="0.18"/>')

    # the 20 % bar line
    xb = X0 + W * 20.0 / PCT_MAX
    out.append(f'<line x1="{xb:.1f}" y1="82" x2="{xb:.1f}" y2="352" stroke="currentColor" stroke-width="1.4" stroke-dasharray="5 4" opacity="0.8"/>')
    out.append(f'<text x="{xb:.1f}" y="76" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.85">{{{{bar_line}}}}</text>')

    for i, (slot, key) in enumerate(RUNS):
        pct = float(f[key])
        y = Y0 + i * (BAR_H + GAP)
        w = W * pct / PCT_MAX
        out.append(f'<text x="{X0 - 12}" y="{y + 18}" fill="currentColor" font-size="11" text-anchor="end" opacity="0.85">{{{{{slot}}}}}</text>')
        out.append(f'<rect x="{X0}" y="{y}" width="{w:.1f}" height="{BAR_H}" rx="3" fill="currentColor" opacity="0.22"/>')
        out.append(f'<rect x="{X0}" y="{y}" width="{w:.1f}" height="{BAR_H}" rx="3" fill="none" stroke="currentColor" stroke-width="1" opacity="0.7"/>')
        val = f"{pct:.1f}%"
        tag = "{{met}}" if pct >= 20.0 else ""
        tail = f"   {tag}" if tag else ""
        out.append(f'<text x="{X0 + w + 8:.1f}" y="{y + 18}" fill="currentColor" font-size="11" opacity="0.9">{val}{tail}</text>')

    out.append('<text x="24" y="396" fill="currentColor" font-size="11" opacity="0.7">{{foot1}}</text>')
    out.append('<text x="24" y="416" fill="currentColor" font-size="11" opacity="0.6">{{foot2}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
