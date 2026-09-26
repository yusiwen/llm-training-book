"""Chapter 30, figure 1 (G-type; the plan lists it as an S-type) — full fine-tune vs LoRA.

The paper arithmetic of the chapter on C-11M: trainable weights (fp32, 4 bytes per parameter)
and AdamW state (two moments, 8 bytes per trainable parameter), in MB (2^20 bytes), for a
full fine-tune and for a rank-8 LoRA adapter on the four attention projections. Every number
comes from facts/handcalc.toml (lora.*); nothing here is a measurement of a run.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "30-1-when-lora-is-enough"


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    x0, max_mb, max_px = 250.0, 87.04, 420.0
    px_per_mb = max_px / max_mb

    def bar(y: float, mb: float, opacity: str) -> str:
        w = max(2.8, mb * px_per_mb)
        return (f'<rect x="{x0:.0f}" y="{y:.0f}" width="{w:.1f}" height="24" rx="3" '
                f'fill="currentColor" opacity="{opacity}"/>')

    def row_label(y: float, slot: str) -> str:
        return (f'<text x="24" y="{y + 16:.0f}" fill="currentColor" font-size="11" '
                f'opacity="0.85">{{{{{slot}}}}}</text>')

    def row_value(y: float, key: str) -> str:
        return (f'<text x="736" y="{y + 16:.0f}" fill="currentColor" font-size="11" '
                f'text-anchor="end">{f[key]} {{{{unit}}}}</text>')

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 400" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    out.append('<text x="24" y="76" fill="currentColor" font-size="12" opacity="0.85">{{full_head}}</text>')
    out.append(f'<path d="M{x0:.0f} 82 V258" fill="none" stroke="currentColor" stroke-width="1" opacity="0.25"/>')
    out.append(bar(88, float(f["lora.full.w_mb"]), "0.42"))
    out.append(row_label(88, "w_label"))
    out.append(row_value(88, "lora.full.w_mb"))
    out.append(bar(126, float(f["lora.full.opt_mb"]), "0.22"))
    out.append(row_label(126, "opt_label"))
    out.append(row_value(126, "lora.full.opt_mb"))

    out.append('<text x="24" y="184" fill="currentColor" font-size="12" opacity="0.85">{{lora_head}}</text>')
    out.append(bar(194, float(f["lora.c11m.w_mb"]), "0.42"))
    out.append(row_label(194, "w_label"))
    out.append(row_value(194, "lora.c11m.w_mb"))
    out.append(bar(232, float(f["lora.c11m.opt_mb"]), "0.22"))
    out.append(row_label(232, "opt_label"))
    out.append(row_value(232, "lora.c11m.opt_mb"))

    # the two totals
    for x, head_slot, key in ((24, "box_full", "lora.full.total_mb"),
                              (388, "box_lora", "lora.c11m.total_mb")):
        out.append(f'<rect x="{x}" y="284" width="348" height="64" rx="6" fill="none" '
                   f'stroke="currentColor" stroke-width="1" opacity="0.35"/>')
        out.append(f'<text x="{x + 16}" y="308" fill="currentColor" font-size="11" opacity="0.8">{{{{{head_slot}}}}}</text>')
        out.append(f'<text x="{x + 16}" y="334" fill="currentColor" font-size="14">{f[key]} {{{{unit}}}}</text>')

    out.append('<text x="24" y="380" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
