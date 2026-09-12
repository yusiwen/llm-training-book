"""Chapter 28, figure 1 (G-type): same loss, other window.

E6's five-target toy: two prompt targets labelled -1 and three response targets scored. The
per-target -log p values, the two means (all tokens 1.524924, response only 2.079442), their
perplexities and the ratio 1.363636 all come from facts/handcalc.toml (e6.*).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "28-1-same-loss-other-window"


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 520" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    # five targets
    for i in range(5):
        x = 30.0 + i * 146.0
        prompt = i < 2
        out.append(f'<rect x="{x:.0f}" y="64" width="134" height="92" rx="4" fill="currentColor" opacity="{"0.26" if prompt else "0.08"}"/>')
        out.append(f'<text x="{x + 67:.0f}" y="84" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.85">{{{{{"t_prompt" if prompt else "t_resp"}}}}}</text>')
        out.append(f'<text x="{x + 67:.0f}" y="112" fill="currentColor" font-size="14" text-anchor="middle">{f[f"e6.neglog.{i + 1}"]}</text>')
        out.append(f'<text x="{x + 67:.0f}" y="132" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.7">{{{{{"masked" if prompt else "scored"}}}}}</text>')
        out.append(f'<text x="{x + 67:.0f}" y="148" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.7">{{{{neglog}}}}</text>')

    # the two bars
    y0, scale = 430.0, 90.0
    bars = [(200.0, f["e6.all.nats"], f["e6.all.ppl"], f["e6.targets.all"], "bar_all"),
            (470.0, f["e6.resp.nats"], f["e6.resp.ppl"], f["e6.targets.resp"], "bar_resp")]
    out.append(f'<path d="M120 {y0:.0f} H700" fill="none" stroke="currentColor" stroke-width="1.2"/>')
    out.append('<text x="24" y="190" fill="currentColor" font-size="11" opacity="0.85">{{yaxis}}</text>')
    for x, nats, ppl, n, slot in bars:
        h = float(nats) * scale
        out.append(f'<rect x="{x:.0f}" y="{y0 - h:.1f}" width="150" height="{h:.1f}" rx="3" fill="currentColor" opacity="0.36"/>')
        out.append(f'<text x="{x + 75:.0f}" y="{y0 - h - 22:.1f}" fill="currentColor" font-size="13" text-anchor="middle">{nats}</text>')
        out.append(f'<text x="{x + 75:.0f}" y="{y0 - h - 7:.1f}" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.75">{ppl} {{{{ppl}}}}</text>')
        out.append(f'<text x="{x + 75:.0f}" y="{y0 + 20:.0f}" fill="currentColor" font-size="12" text-anchor="middle">{{{{{slot}}}}}</text>')
        out.append(f'<text x="{x + 75:.0f}" y="{y0 + 38:.0f}" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.75">{n} {{{{targets}}}}</text>')

    out.append(f'<text x="700" y="470" fill="currentColor" font-size="11" text-anchor="end" opacity="0.85">{{{{ratio}}}} {f["e6.ratio"]}</text>')
    out.append('<text x="24" y="502" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
