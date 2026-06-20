"""Chapter 24, figure 1 (G-type): memorisation, measured.

Dot plots of the six per-sample longest verbatim matches against the training stream, for
C-11M (2026-06-13 probe) and A-260K (2024-06-08 probe), with the 8-token match threshold and
each probe's mean. Numbers come from facts/numbers.toml.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "24-1-memorisation-measured"


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 296" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="24" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="44" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')
    x0, x1, vmax = 110.0, 700.0, 40.0
    def X(v: float) -> float:
        return x0 + v / vmax * (x1 - x0)
    # threshold line at n = 8
    th = X(float(f["probe.c11m.n"]))
    out.append(f'<path d="M{th:.1f} 56 V236" fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="5 4" opacity="0.6"/>')
    out.append(f'<text x="{th + 6:.1f}" y="70" fill="currentColor" font-size="11" opacity="0.8">{{{{threshold}}}}</text>')
    # axis
    out.append(f'<path d="M{x0:.0f} 236 H{x1:.0f}" fill="none" stroke="currentColor" stroke-width="1.1"/>')
    for v in (0, 10, 20, 30, 40):
        out.append(f'<path d="M{X(v):.1f} 236 V242" fill="none" stroke="currentColor" stroke-width="1" opacity="0.7"/>')
    out.append(f'<text x="{X(0):.1f}" y="254" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.8">0</text>')
    rows = [("c11m", 120.0, "r_c11m", 0.72), ("a260k", 190.0, "r_a260k", 0.38)]
    for cfg, y, slot, op in rows:
        vals = [float(f[f"probe.{cfg}.p{i}"]) for i in range(1, 7)]
        out.append(f'<text x="24" y="{y + 4:.0f}" fill="currentColor" font-size="12">{{{{{slot}}}}}</text>')
        seen: dict[float, int] = {}
        for v in vals:
            k = seen.get(v, 0)
            seen[v] = k + 1
            cy = y - k * 13
            out.append(f'<circle cx="{X(v):.1f}" cy="{cy:.1f}" r="5" fill="currentColor" opacity="{op}"/>')
        mean = float(f[f"probe.{cfg}.mean"])
        mx = X(mean)
        out.append(f'<path d="M{mx:.1f} {y - 26:.0f} V{y + 16:.0f}" fill="none" stroke="currentColor" stroke-width="1.4"/>')
        out.append(f'<text x="{mx:.1f}" y="{y + 32:.0f}" fill="currentColor" font-size="11" text-anchor="middle">{f[f"probe.{cfg}.mean"]}</text>')
    out.append('<text x="560" y="44" fill="currentColor" font-size="11" opacity="0.8">{{row_note}}</text>')
    out.append('<text x="24" y="288" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append(f'<text x="{(x0 + x1) / 2:.0f}" y="272" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.85">{{{{xaxis}}}}</text>')
    out.append('</svg>')
    return "\n".join(out) + "\n"
