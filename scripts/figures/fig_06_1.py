"""Chapter 6, figure 1 (G-type): three rulers, two tokenizers.

Two bars of the one comparable number (val bpb) on the same 8,034,331 val bytes, with the
0.70 gate drawn; beneath each bar its tokens/byte, so the reader sees that the per-token
losses differ but the per-byte quantity is the fair comparison. Values come from
facts/numbers.toml and facts/handcalc.toml.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "06-1-three-rulers-two-tokenizers"


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    bpb = f["era_b.a260k_clean.val_bpb"], f["era_b.c11m.val_bpb"]
    tpb = f["splits.val.tpb"], f["era_b.c11m.tokens_per_byte"]
    loss = f["cmp.a260k.val_loss"], f["era_b.c11m.val_loss"]
    gate = float(f["era_a.gate.bpb_target"])
    vmax = 1.0
    y0, ytop = 230.0, 60.0
    scale = (y0 - ytop) / vmax
    bars = [(190, 130, bpb[0], tpb[0], loss[0], "r_a260k"), (440, 130, bpb[1], tpb[1], loss[1], "r_c11m")]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 312" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')
    out.append(f'<path d="M60 {y0:.0f} H726" fill="none" stroke="currentColor" stroke-width="1.2"/>')
    out.append('<text x="24" y="62" fill="currentColor" font-size="11" opacity="0.85">{{yaxis}}</text>')
    for x, w, v, tp, lo, slot in bars:
        h = float(v) * scale
        out.append(f'<rect x="{x}" y="{y0 - h:.1f}" width="{w}" height="{h:.1f}" rx="3" fill="currentColor" opacity="0.42"/>')
        out.append(f'<text x="{x + w / 2:.0f}" y="{y0 - h - 10:.1f}" fill="currentColor" font-size="13" text-anchor="middle">{v}</text>')
        out.append(f'<text x="{x + w / 2:.0f}" y="{y0 + 20:.0f}" fill="currentColor" font-size="12" text-anchor="middle">{{{{{slot}}}}}</text>')
        out.append(f'<text x="{x + w / 2:.0f}" y="{y0 + 38:.0f}" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.8">{tp} {{{{tok_per_byte}}}}</text>')
        out.append(f'<text x="{x + w / 2:.0f}" y="{y0 + 55:.0f}" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.8">{lo} {{{{nat_loss}}}}</text>')
    gy = y0 - gate * scale
    out.append(f'<path d="M60 {gy:.1f} H726" fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="6 4" opacity="0.7"/>')
    out.append(f'<text x="726" y="{gy - 8:.1f}" fill="currentColor" font-size="11" text-anchor="end" opacity="0.85">{{{{gate}}}}</text>')
    out.append('<text x="24" y="302" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append('</svg>')
    return "\n".join(out) + "\n"
