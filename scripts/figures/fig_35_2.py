"""Chapter 35, figure 2 (G-type) — the group in numbers.

Four answers with rewards 1, 0, 0, 0; their group mean 0.25 drawn as a dashed line; the
deviations 0.75 / -0.25; the sample std 0.5; the advantages 1.5 / -0.5 (three failing
answers share -0.5), which sum to 0.0. Every number is read from facts/handcalc.toml
(grpo.*); the geometry is literal.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "35-2-the-group-in-numbers"


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 600" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    scale = 80.0

    def row(y0: float, keys: tuple[str, ...]) -> None:
        for i, key in enumerate(keys):
            x = 200 + i * 100
            v = float(f[key])
            h = abs(v) * scale
            if v >= 0:
                top = y0 - max(h, 2.0)
                out.append(f'<rect x="{x}" y="{top:.1f}" width="86" height="{max(h, 2.0):.1f}" rx="2" '
                           f'fill="currentColor" opacity="0.34"/>')
                out.append(f'<text x="{x + 43}" y="{top - 6:.1f}" fill="currentColor" font-size="11" '
                           f'text-anchor="middle" opacity="0.9">{f[key]}</text>')
            else:
                out.append(f'<rect x="{x}" y="{y0:.1f}" width="86" height="{max(h, 2.0):.1f}" rx="2" '
                           f'fill="currentColor" opacity="0.34"/>')
                out.append(f'<text x="{x + 43}" y="{y0 + max(h, 2.0) + 14:.1f}" fill="currentColor" '
                           f'font-size="11" text-anchor="middle" opacity="0.9">{f[key]}</text>')

    def baseline(y: float) -> None:
        out.append(f'<path d="M180 {y:.0f} H600" fill="none" stroke="currentColor" stroke-width="1" '
                   f'opacity="0.55"/>')

    # row 1: the four rewards, and the group mean as a dashed line
    baseline(150)
    row(150, ("grpo.r1", "grpo.r2", "grpo.r3", "grpo.r4"))
    mean_y = 150 - float(f["grpo.mean"]) * scale
    out.append(f'<path d="M180 {mean_y:.1f} H600" fill="none" stroke="currentColor" stroke-width="1.2" '
               f'stroke-dasharray="6 4" opacity="0.85"/>')
    out.append(f'<text x="610" y="{mean_y + 4:.1f}" fill="currentColor" font-size="11" opacity="0.9">'
               f'{{{{mean}}}} {f["grpo.mean"]}</text>')
    out.append('<text x="24" y="142" fill="currentColor" font-size="12" opacity="0.9">{{row_reward}}</text>')

    # row 2: the deviations from the mean
    baseline(290)
    row(290, ("grpo.dev1", "grpo.dev2", "grpo.dev2", "grpo.dev2"))
    out.append('<text x="24" y="282" fill="currentColor" font-size="12" opacity="0.9">{{row_dev}}</text>')

    # row 3: the advantages after dividing by the sample std
    baseline(500)
    row(500, ("grpo.adv1", "grpo.adv2", "grpo.adv2", "grpo.adv2"))
    out.append('<text x="24" y="492" fill="currentColor" font-size="12" opacity="0.9">{{row_adv}}</text>')
    out.append(f'<text x="610" y="384" fill="currentColor" font-size="11" opacity="0.9">'
               f'{{{{div_std}}}} {f["grpo.std.sample"]}</text>')
    out.append(f'<text x="610" y="558" fill="currentColor" font-size="11" opacity="0.9">'
               f'{{{{sum_lab}}}} {f["grpo.adv.sum"]}</text>')

    out.append('<text x="24" y="582" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
