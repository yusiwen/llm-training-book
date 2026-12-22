"""Chapter 6, figure 2 (G-type): loss to ppl to bpb, a conversion triangle.

One model, three rulers: the A-260K pass on gpt4-clean. Each arrow is an operation — exp(loss)
takes the loss to perplexity, ln 2 and the tokenizer's tokens per byte take it to bits per byte.
All four numbers come from facts/numbers.toml.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "06-2-loss-to-ppl-to-bpb"


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    nodes = [
        (25, "n_loss", f["cmp.a260k.val_loss"]),
        (295, "n_ppl", f["cmp.a260k.val_ppl"]),
        (565, "n_bpb", f["era_b.a260k_clean.val_bpb"]),
    ]
    tpb = f["splits.val.tpb"]

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 292" role="img" aria-label="{{aria}}">']
    out.append('<defs><marker id="m062" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
               'markerHeight="7" orient="auto-start-reverse">'
               '<path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker></defs>')
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    # the three nodes: loss, perplexity, bits per byte
    for x, slot, value in nodes:
        out.append(f'<rect x="{x}" y="112" width="170" height="68" rx="6" fill="none" '
                   'stroke="currentColor" stroke-width="1.4" opacity="0.55"/>')
        out.append(f'<text x="{x + 85}" y="138" fill="currentColor" font-size="12" '
                   f'text-anchor="middle" opacity="0.85">{{{{{slot}}}}}</text>')
        out.append(f'<text x="{x + 85}" y="164" fill="currentColor" font-size="14" '
                   f'text-anchor="middle">{value}</text>')

    # loss -> perplexity: exp(loss)
    out.append('<path d="M195 146 L293 146" fill="none" stroke="currentColor" stroke-width="1.2" '
               'marker-end="url(#m062)"/>')
    out.append('<text x="245" y="137" fill="currentColor" font-size="11" text-anchor="middle" '
               'opacity="0.85">{{op_exp}}</text>')

    # perplexity -> bits per byte: ln(p) / ln 2, times tokens per byte
    out.append('<path d="M465 146 L563 146" fill="none" stroke="currentColor" stroke-width="1.2" '
               'marker-end="url(#m062)"/>')
    out.append('<text x="515" y="134" fill="currentColor" font-size="11" text-anchor="middle" '
               'opacity="0.85">{{op_ppb_l1}}</text>')
    out.append('<text x="515" y="166" fill="currentColor" font-size="11" text-anchor="middle" '
               'opacity="0.85">{{op_ppb_l2}}</text>')

    # loss -> bits per byte: / ln 2, times the tokenizer factor
    out.append('<path d="M110 180 V224 H650 V182" fill="none" stroke="currentColor" '
               'stroke-width="1.2" marker-end="url(#m062)"/>')
    out.append(f'<text x="380" y="214" fill="currentColor" font-size="11" text-anchor="middle" '
               f'opacity="0.85">{{{{op_bpb_pre}}}} {tpb} {{{{op_bpb_post}}}}</text>')

    out.append('<text x="24" y="268" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append('</svg>')
    return "\n".join(out) + "\n"
