"""Chapter 15, figure 1 (G-type; the plan lists it as an S-type) — the gate as a chain.

Five links left to right: ruff, pytest (62 passed, 4 skipped), the determinism smoke (final loss
4.853927 in 9.34 s wall), the config hash the run prints, and the report that quotes all of it.
Under every link: what its failure looks like. The numbers are read from facts/; the failure
notes are words.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "15-1-the-gate"

XS = (24, 170, 316, 462, 608)
W = 128


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def _arrow(xa: float, xb: float) -> list[str]:
    y = 160
    return [
        f'<path d="M{xa + 2:.0f} {y} H{xb - 1:.0f}" fill="none" stroke="currentColor" '
        'stroke-width="1" opacity="0.7"/>',
        f'<path d="M{xb - 7:.0f} {y - 4} L{xb - 1:.0f} {y} L{xb - 7:.0f} {y + 4}" fill="none" '
        'stroke="currentColor" stroke-width="1" opacity="0.7"/>',
    ]


def master() -> str:
    f = _facts()
    passed = f["gate.v0_1.tests_passed"]
    skipped = f["gate.v0_1.tests_skipped"]
    loss = f["gate.v0_1.smoke_loss"]
    wall = f["gate.v0_1.wall_seconds"]

    boxes = [
        ("{{ruff_title}}", "{{ruff_sub}}", "{{ruff_val}}", "{{ruff_sub2}}",
         "{{ruff_f1}}", "{{ruff_f2}}"),
        ("{{pytest_title}}", "{{pytest_sub}}", f"{passed} {{{{passed_word}}}}",
         f"{skipped} {{{{skipped_word}}}}", "{{pytest_f1}}", "{{pytest_f2}}"),
        ("{{smoke_title}}", "{{smoke_sub}}", loss, f"{wall} {{{{wall_word}}}}",
         "{{smoke_f1}}", "{{smoke_f2}}"),
        ("{{hash_title}}", "{{hash_sub}}", "{{hash_val}}", "{{hash_sub2}}",
         "{{hash_f1}}", "{{hash_f2}}"),
        ("{{report_title}}", "{{report_sub}}", "{{report_val}}", "{{report_sub2}}",
         "{{report_f1}}", "{{report_f2}}"),
    ]

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 340" role="img" '
           'aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    for i, (title, sub, val, sub2, f1, f2) in enumerate(boxes):
        x = XS[i]
        out.append(f'<rect x="{x}" y="76" width="{W}" height="180" rx="6" fill="none" '
                   'stroke="currentColor" stroke-width="1.2" opacity="0.55"/>')
        out.append(f'<text x="{x + 12}" y="100" fill="currentColor" font-size="13" '
                   f'opacity="0.95">{title}</text>')
        out.append(f'<text x="{x + 12}" y="120" fill="currentColor" font-size="11" '
                   f'opacity="0.65">{sub}</text>')
        out.append(f'<path d="M{x + 12} 134 H{x + W - 12}" fill="none" stroke="currentColor" '
                   'stroke-width="1" opacity="0.3"/>')
        out.append(f'<text x="{x + 12}" y="162" fill="currentColor" font-size="14" '
                   f'opacity="0.95">{val}</text>')
        out.append(f'<text x="{x + 12}" y="182" fill="currentColor" font-size="11" '
                   f'opacity="0.8">{sub2}</text>')
        out.append(f'<path d="M{x + 12} 198 H{x + W - 12}" fill="none" stroke="currentColor" '
                   'stroke-width="1" stroke-dasharray="3 3" opacity="0.7"/>')
        out.append(f'<text x="{x + 12}" y="220" fill="currentColor" font-size="11" '
                   f'opacity="0.6">{f1}</text>')
        out.append(f'<text x="{x + 12}" y="238" fill="currentColor" font-size="11" '
                   f'opacity="0.6">{f2}</text>')
    for i in range(4):
        out += _arrow(XS[i] + W, XS[i + 1])

    # two groups: the three checks, then the two halves of the receipt
    out.append('<path d="M24 264 H444" fill="none" stroke="currentColor" stroke-width="1" '
               'opacity="0.45"/>')
    out.append('<path d="M462 264 H734" fill="none" stroke="currentColor" stroke-width="1" '
               'opacity="0.45"/>')
    out.append('<text x="24" y="284" fill="currentColor" font-size="11" opacity="0.85">{{gate_label}}</text>')
    out.append('<text x="462" y="284" fill="currentColor" font-size="11" opacity="0.85">{{receipt_label}}</text>')
    out.append('<text x="24" y="320" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
