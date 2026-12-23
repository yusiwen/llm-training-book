"""Chapter 27, figure 1 (G-type; the plan lists it as an S-type) — where SFT data comes from.

The pipeline raw source -> filter -> instruction pairs, and three concrete sources side by side
with their size and licence: LIMA's curated 1,000 examples (human), HuggingFaceTB/smol-smoltalk
(synthetic, 484,570 rows, apache-2.0) and TinyLLM's pair/Held-out side: {heldout_pairs} held-out pairs built from the 5,000 reserved rows (corpus licence CDLA-Sharing-1.0); the pairs are built and the demo is run. Numbers come from facts/numbers.toml.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "27-1-where-sft-data-comes-from"


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 430" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    # the pipeline
    steps = [(24.0, "step1"), (280.0, "step2"), (536.0, "step3")]
    for i, (x, slot) in enumerate(steps):
        out.append(f'<rect x="{x:.0f}" y="66" width="200" height="36" rx="4" fill="currentColor" opacity="0.08"/>')
        out.append(f'<text x="{x + 100:.0f}" y="89" fill="currentColor" font-size="12" text-anchor="middle">{{{{{slot}}}}}</text>')
        if i < 2:
            out.append(f'<path d="M{x + 206:.0f} 84 H{x + 250:.0f}" fill="none" stroke="currentColor" stroke-width="1.2"/>')
            out.append(f'<path d="M{x + 244:.0f} 79 L{x + 252:.0f} 84 L{x + 244:.0f} 89" fill="none" stroke="currentColor" stroke-width="1.2"/>')

    # the three sources
    cards = [
        (24.0, "card_lima", f["lit.lima.examples"], "lic_lima"),
        (264.0, "card_smoltalk", f["lit.smoltalk.rows"], "lic_smoltalk"),
        (504.0, "card_tinyllm", f["sft.data.heldout_pairs"], "lic_tinyllm"),
    ]
    for x, name, count, lic in cards:
        out.append(f'<rect x="{x:.0f}" y="132" width="232" height="176" rx="6" fill="currentColor" opacity="0.06"/>')
        out.append(f'<rect x="{x:.0f}" y="132" width="232" height="176" rx="6" fill="none" stroke="currentColor" stroke-width="1" opacity="0.5"/>')
        out.append(f'<text x="{x + 14:.0f}" y="158" fill="currentColor" font-size="12" opacity="0.9">{{{{{name}}}}}</text>')
        out.append(f'<text x="{x + 14:.0f}" y="196" fill="currentColor" font-size="14">{count}</text>')
        out.append(f'<text x="{x + 14:.0f}" y="218" fill="currentColor" font-size="11" opacity="0.75">{{{{{name}_unit}}}}</text>')
        out.append(f'<path d="M{x + 14:.0f} 232 H{x + 218:.0f}" fill="none" stroke="currentColor" stroke-width="0.8" opacity="0.4"/>')
        out.append(f'<text x="{x + 14:.0f}" y="256" fill="currentColor" font-size="11" opacity="0.75">{{{{licence}}}}</text>')
        out.append(f'<text x="{x + 14:.0f}" y="278" fill="currentColor" font-size="12">{{{{{lic}}}}}</text>')
    out.append('<text x="24" y="332" fill="currentColor" font-size="11" opacity="0.75">{{note1}}</text>')
    out.append('<text x="24" y="352" fill="currentColor" font-size="11" opacity="0.75">{{note2}}</text>')
    out.append('<text x="24" y="372" fill="currentColor" font-size="11" opacity="0.7">{{note3}}</text>')
    out.append('<text x="24" y="404" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
