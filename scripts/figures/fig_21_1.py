"""Chapter 21, figure 1 (G-type): the same experiment on three GPUs.

Left: val bpb of the three 100k-step runs. Right: end-to-end tokens/s of the same loop.
Values are read from facts/numbers.toml.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "21-1-the-same-experiment-on-three-gpus"


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    bpb = [("n1", f["era_a.a260k.val_bpb.a2000"]), ("n2", f["era_a.a260k.val_bpb.2080ti"]),
           ("n3", f["dev.gb10.val_bpb"])]
    tok = [("n1", f["era_a.a260k.tok_per_s"]), ("n2", f["dev.2080ti.tok_s"]),
           ("n3", f["dev.gb10.tok_s"])]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 300" role="img" aria-label="{{aria}}">']
    # ---- left panel: dots ----
    out.append('<text x="40" y="28" fill="currentColor" font-size="12" opacity="0.85">{{t1}}</text>')
    lo, hi = 0.8973, 0.8992
    ytop, ybot = 70.0, 230.0
    xs = [100, 180, 260]
    for x, (slot, v) in zip(xs, bpb):
        y = ybot - (float(v) - lo) / (hi - lo) * (ybot - ytop)
        out.append(f'<circle cx="{x}" cy="{y:.1f}" r="5" fill="currentColor" opacity="0.75"/>')
        out.append(f'<text x="{x}" y="{y - 12:.1f}" fill="currentColor" font-size="11" text-anchor="middle">{v}</text>')
        out.append(f'<text x="{x}" y="254" fill="currentColor" font-size="11" text-anchor="middle">{{{{{slot}}}}}</text>')
    out.append('<path d="M60 230 H320" fill="none" stroke="currentColor" stroke-width="1"/>')
    out.append('<text x="40" y="278" fill="currentColor" font-size="11" opacity="0.8">{{foot_note}}</text>')
    # ---- right panel: bars ----
    out.append('<text x="400" y="28" fill="currentColor" font-size="12" opacity="0.85">{{t2}}</text>')
    y0 = 230.0
    vmax = 1030938.0
    hmax = 160.0
    for x, (slot, v) in zip([410, 510, 610], tok):
        h = float(v.replace(",", "")) / vmax * hmax
        out.append(f'<rect x="{x}" y="{y0 - h:.1f}" width="70" height="{h:.1f}" rx="3" fill="currentColor" opacity="0.42"/>')
        out.append(f'<text x="{x + 35}" y="{y0 - h - 8:.1f}" fill="currentColor" font-size="11" text-anchor="middle">{v}</text>')
        out.append(f'<text x="{x + 35}" y="254" fill="currentColor" font-size="11" text-anchor="middle">{{{{{slot}}}}}</text>')
    out.append('<path d="M400 230 H700" fill="none" stroke="currentColor" stroke-width="1"/>')
    out.append('</svg>')
    return "\n".join(out) + "\n"
