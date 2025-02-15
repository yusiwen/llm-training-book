"""Chapter 10, figure 1 (G-type): the sweep is an experiment.

Bars read their values from facts/numbers.toml, so the figure cannot drift from the report.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "10-1-the-sweep-is-an-experiment"


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    bpb_lo = float(f["exp.lr_sweep.bpb_3e4"])
    bpb_hi = float(f["exp.lr_sweep.bpb_1e3"])
    base = float(f["era_a.a260k.val_bpb.a2000"])
    vmax = 1.5
    y0, ytop = 236.0, 56.0
    scale = (y0 - ytop) / vmax
    bars = [
        (150, 90, bpb_lo, f["exp.lr_sweep.bpb_3e4"], f["exp.lr_sweep.lr_low"]),
        (420, 90, bpb_hi, f["exp.lr_sweep.bpb_1e3"], f["exp.lr_sweep.lr_high"]),
    ]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 300" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="30" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append(f'<path d="M60 {y0:.0f} H726" fill="none" stroke="currentColor" stroke-width="1.2"/>')
    for x, w, v, label, xt in bars:
        h = v * scale
        out.append(f'<rect x="{x}" y="{y0 - h:.1f}" width="{w}" height="{h:.1f}" rx="3" fill="currentColor" opacity="0.42"/>')
        out.append(f'<text x="{x + w / 2:.0f}" y="{y0 - h - 8:.1f}" fill="currentColor" font-size="12" text-anchor="middle">{label}</text>')
        out.append(f'<text x="{x + w / 2:.0f}" y="{y0 + 20:.0f}" fill="currentColor" font-size="12" text-anchor="middle">{xt}</text>')
    by = y0 - base * scale
    out.append(f'<path d="M60 {by:.1f} H726" fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="6 4" opacity="0.7"/>')
    out.append('<text x="24" y="62" fill="currentColor" font-size="11" opacity="0.85">{{yaxis}}</text>')
    out.append('<text x="464" y="30" fill="currentColor" font-size="11" text-anchor="end" opacity="0.85">{{head_lr}}</text>')
    out.append('<text x="420" y="270" fill="currentColor" font-size="11" opacity="0.85">{{xaxis}}</text>')
    out.append(f'<text x="726" y="{by - 8:.1f}" fill="currentColor" font-size="11" text-anchor="end" opacity="0.85">{{{{baseline}}}}</text>')
    out.append('</svg>')
    return "\n".join(out) + "\n"
