"""Chapter 13, figure 2 (G-type; the plan lists it as an S-type) — touched once.

Top: the three reads of the file as a timeline — train read throughout, val read at every
selection, the test block opened once at the end. Bottom: what that opening said, the
validation-to-test bpb pair for A-260K and C-11M with the gap and the 0.70 gate.
Every printed number comes from facts/numbers.toml.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "13-2-touched-once"


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def _box(x: float, title: str, rng: str, note: str, strong: bool) -> list[str]:
    out = []
    w = 1.6 if strong else 1.0
    dash = "" if strong else ' stroke-dasharray="5 4"'
    out.append(f'<rect x="{x:.0f}" y="70" width="216" height="80" rx="6" fill="none" stroke="currentColor" stroke-width="{w}" opacity="0.55"{dash}/>')
    out.append(f'<text x="{x + 14:.0f}" y="94" fill="currentColor" font-size="12" opacity="0.9">{title}</text>')
    out.append(f'<text x="{x + 14:.0f}" y="116" fill="currentColor" font-size="11" opacity="0.85">{rng}</text>')
    out.append(f'<text x="{x + 14:.0f}" y="136" fill="currentColor" font-size="11" opacity="0.7">{note}</text>')
    return out


def _arrow(xa: float, xb: float) -> str:
    y = 110
    return (f'<path d="M{xa:.0f} {y} H{xb:.0f}" fill="none" stroke="currentColor" stroke-width="1" opacity="0.7"/>'
            f'<path d="M{xb - 6:.0f} {y - 4} L{xb:.0f} {y} L{xb - 6:.0f} {y + 4}" fill="none" '
            f'stroke="currentColor" stroke-width="1" opacity="0.7"/>')


def master() -> str:
    f = _facts()
    train_start = f["splits.train.start"]
    val_start = f["splits.val.start"]
    val_end = f["splits.val.end"]
    test_end = f["splits.test.end"]
    origin = f["splits.row.origin"]
    a_val, a_test, a_gap = f["era_b.a260k_clean.val_bpb"], f["test.a260k.bpb"], f["test.a260k.bpb_delta"]
    c_val, c_test, c_gap = f["era_b.c11m.val_bpb"], f["test.c11m.bpb"], f["test.c11m.bpb_delta"]
    gate = f["era_a.gate.bpb_target"]

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 420" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    out += _box(24, "{{train_title}}", f"{train_start}+", "{{train_note}}", False)
    out += _box(272, "{{val_title}}", f"{val_start}–{val_end}", "{{val_note}}", False)
    out += _box(520, "{{test_title}}", f"{origin}–{test_end}", "{{test_note}}", True)
    out.append(_arrow(240, 272))
    out.append(_arrow(488, 520))

    # --- what the opening said ---------------------------------------------
    out.append('<text x="40" y="186" fill="currentColor" font-size="12" opacity="0.9">{{res_head}}</text>')
    out.append('<text x="40" y="206" fill="currentColor" font-size="11" opacity="0.7">{{res_sub}}</text>')

    y0 = 360.0
    scale = 140.0
    gate_y = y0 - float(gate) * scale
    groups = [
        (24, 100, 100, "{{m1}}", float(a_val), a_val, float(a_test), a_test, a_gap),
        (380, 456, 100, "{{m2}}", float(c_val), c_val, float(c_test), c_test, c_gap),
    ]
    # bars first, gate line over them
    for gx, bx, _unused, name, vv, vt_txt, tv, tt_txt, gap in groups:
        out.append(f'<text x="{gx}" y="300" fill="currentColor" font-size="12" opacity="0.9">{name}</text>')
        for ox, val, txt, label in ((0.0, vv, vt_txt, "{{val_name}}"), (68.0, tv, tt_txt, "{{test_name}}")):
            h = val * scale
            x = bx + ox
            out.append(f'<rect x="{x:.0f}" y="{y0 - h:.1f}" width="56" height="{h:.1f}" rx="2" fill="currentColor" opacity="{0.35 if ox == 0 else 0.55:.2f}"/>')
            out.append(f'<text x="{x + 28:.0f}" y="{y0 - h - 8:.1f}" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.9">{txt}</text>')
            out.append(f'<text x="{x + 28:.0f}" y="{y0 + 18:.0f}" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.75">{label}</text>')
        out.append(f'<text x="{bx + 156:.0f}" y="300" fill="currentColor" font-size="11" opacity="0.85">Δ +{gap} {{{{bpb}}}}</text>')
    out.append(f'<path d="M40 {y0:.0f} H720" fill="none" stroke="currentColor" stroke-width="1.2"/>')
    out.append(f'<path d="M40 {gate_y:.1f} H720" fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="6 4" opacity="0.7"/>')
    out.append(f'<text x="720" y="{gate_y - 8:.1f}" fill="currentColor" font-size="11" text-anchor="end" opacity="0.85">{{{{gate_label}}}} {gate}</text>')

    out.append('<text x="24" y="400" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
