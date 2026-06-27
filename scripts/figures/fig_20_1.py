"""Chapter 20, figure 1 (G-type): bigger does not always win.

Val bpb against training tokens per parameter (log x axis) for the three configs that have a
gpt4-clean validation run, with the twenty-tokens-per-parameter rule of thumb drawn. D-26M sits
almost on that line and ends slightly above C-11M, which saw four and a half times more tokens
per parameter. Values come from facts/numbers.toml.
"""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "20-1-bigger-does-not-always-win"
POINTS = (("d26m", "d26m.val_bpb", "tpp.d26m", "r_d26m"),
          ("c11m", "era_b.c11m.val_bpb", "tpp.c11m", "r_c11m"),
          ("a260k", "era_b.a260k_clean.val_bpb", "tpp.a260k", "r_a260k"))


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    x0, x1 = 110.0, 700.0
    lx0, lx1 = 1.0, 5.0          # log10(tokens per parameter)
    y0, y1 = 252.0, 96.0
    lo, hi = 0.40, 0.85
    def X(v: float) -> float:
        return x0 + (math.log10(v) - lx0) / (lx1 - lx0) * (x1 - x0)
    def Y(v: float) -> float:
        return y0 - (v - lo) / (hi - lo) * (y0 - y1)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 320" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="24" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="44" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')
    # legend row (names are slots, values literal from facts)
    lx = 24.0
    for cfg, bk, tk, slot in POINTS:
        out.append(f'<circle cx="{lx + 5:.0f}" cy="66" r="4.5" fill="currentColor" opacity="0.75"/>')
        out.append(f'<text x="{lx + 16:.0f}" y="70" fill="currentColor" font-size="11">{{{{{slot}}}}} {f[bk]}</text>')
        lx += 215
    out.append(f'<path d="M{x0:.0f} {y0:.0f} H{x1:.0f}" fill="none" stroke="currentColor" stroke-width="1.2"/>')
    out.append(f'<path d="M{x0:.0f} {y0:.0f} V{y1:.0f}" fill="none" stroke="currentColor" stroke-width="1.2"/>')
    rule = float(f["tpp.rule"])
    rx = X(rule)
    out.append(f'<path d="M{rx:.1f} {y1:.0f} V{y0:.0f}" fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="5 4" opacity="0.65"/>')
    out.append(f'<text x="{rx + 6:.1f}" y="{y1 - 6:.0f}" fill="currentColor" font-size="11" opacity="0.85">{{{{rule_label}}}}</text>')
    for cfg, bk, tk, slot in POINTS:
        v = float(f[bk])
        out.append(f'<circle cx="{X(float(f[tk].replace(",", ""))):.1f}" cy="{Y(v):.1f}" r="6" fill="currentColor" opacity="0.7"/>')
    out.append(f'<text x="{(x0 + x1) / 2:.0f}" y="292" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.85">{{{{xaxis}}}}</text>')
    out.append(f'<text x="26" y="175" fill="currentColor" font-size="11" opacity="0.85" transform="rotate(-90 26 175)">{{{{yaxis}}}}</text>')
    out.append('<text x="24" y="312" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append('</svg>')
    return "\n".join(out) + "\n"
