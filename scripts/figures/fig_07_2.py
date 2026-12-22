"""Chapter 7, figure 2 (G-type): tied vs untied embedding, two bars on one scale.

The A-260K model with tie_embedding true and false. Tied, one table of V*d numbers is read at
the input and at the output head; untied, a second table of the same size appears. Every number
(N, the table, the untied count, the share) comes from facts/handcalc.toml (a260k.params.*).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "07-2-tied-vs-untied-embedding"

X0, XEND = 56.0, 660.0
BAR1_Y, BAR2_Y, BAR_H = 98, 178, 46


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def _n(text: str) -> float:
    return float(text.replace(",", ""))


def master() -> str:
    f = _facts()
    emb = f["a260k.params.emb"]
    total = f["a260k.params.total"]
    untied = f["a260k.params.untied"]
    share = f["a260k.params.share_emb"]

    scale = (XEND - X0) / _n(untied)  # both bars on one scale: the untied total fills the row
    emb_w = _n(emb) * scale
    tied_end = X0 + _n(total) * scale
    gap = 2.0
    rest_w = tied_end - (X0 + emb_w)  # the rest: everything after the shared table

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 348" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    # tied: one table, read at the input and at the output head
    out.append('<text x="56" y="92" fill="currentColor" font-size="12">{{tied}}</text>')
    out.append(f'<rect x="{X0:.0f}" y="{BAR1_Y}" width="{emb_w - gap:.1f}" height="{BAR_H}" '
               'fill="currentColor" opacity="0.45"/>')
    out.append(f'<rect x="{X0 + emb_w:.1f}" y="{BAR1_Y}" width="{rest_w:.1f}" height="{BAR_H}" '
               'fill="currentColor" opacity="0.16"/>')
    out.append(f'<text x="{X0 + (emb_w - gap) / 2:.0f}" y="{BAR1_Y + 22}" fill="currentColor" '
               f'font-size="11" text-anchor="middle">{emb}</text>')
    out.append(f'<text x="{X0 + (emb_w - gap) / 2:.0f}" y="{BAR1_Y + 36}" fill="currentColor" '
               'font-size="11" text-anchor="middle" opacity="0.85">{{emb_word}}</text>')
    out.append(f'<text x="{X0 + emb_w + rest_w / 2:.0f}" y="{BAR1_Y + 29}" fill="currentColor" '
               'font-size="11" text-anchor="middle" opacity="0.85">{{rest}}</text>')
    out.append(f'<text x="{tied_end + 10:.0f}" y="{BAR1_Y + 29}" fill="currentColor" '
               f'font-size="13">{total}</text>')

    # untied: a second table of the same size for the output head
    out.append('<text x="56" y="172" fill="currentColor" font-size="12">{{untied}}</text>')
    out.append(f'<rect x="{X0:.0f}" y="{BAR2_Y}" width="{emb_w - gap:.1f}" height="{BAR_H}" '
               'fill="currentColor" opacity="0.45"/>')
    out.append(f'<rect x="{X0 + emb_w:.1f}" y="{BAR2_Y}" width="{emb_w - gap:.1f}" height="{BAR_H}" '
               'fill="currentColor" opacity="0.30"/>')
    out.append(f'<rect x="{X0 + 2 * emb_w:.1f}" y="{BAR2_Y}" width="{rest_w:.1f}" height="{BAR_H}" '
               'fill="currentColor" opacity="0.16"/>')
    for cx, slot in ((X0 + (emb_w - gap) / 2, "input_word"),
                     (X0 + emb_w + (emb_w - gap) / 2, "output_word")):
        out.append(f'<text x="{cx:.0f}" y="{BAR2_Y + 22}" fill="currentColor" font-size="11" '
                   f'text-anchor="middle">{emb}</text>')
        out.append(f'<text x="{cx:.0f}" y="{BAR2_Y + 36}" fill="currentColor" font-size="11" '
                   f'text-anchor="middle" opacity="0.85">{{{{{slot}}}}}</text>')
    out.append(f'<text x="{X0 + 2 * emb_w + rest_w / 2:.0f}" y="{BAR2_Y + 29}" fill="currentColor" '
               'font-size="11" text-anchor="middle" opacity="0.85">{{rest}}</text>')
    out.append(f'<text x="{XEND + 10:.0f}" y="{BAR2_Y + 29}" fill="currentColor" '
               f'font-size="13">{untied}</text>')

    # the bracket under the second table
    bx1, bx2 = X0 + emb_w, X0 + 2 * emb_w - gap
    out.append(f'<path d="M{bx1:.1f} 232 H{bx2:.1f} M{bx1:.1f} 232 V238 M{bx2:.1f} 232 V238" '
               'fill="none" stroke="currentColor" stroke-width="1" opacity="0.7"/>')
    out.append(f'<text x="{(bx1 + bx2) / 2:.0f}" y="258" fill="currentColor" font-size="11" '
               f'text-anchor="middle" opacity="0.85">{{{{extra}}}} {emb}</text>')

    out.append(f'<text x="24" y="296" fill="currentColor" font-size="12">{{{{share_pre}}}} '
               f'{share}{{{{share_post}}}}</text>')
    out.append('<text x="24" y="322" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append('</svg>')
    return "\n".join(out) + "\n"
