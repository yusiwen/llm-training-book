"""Chapter 11, figure 1 (G-type): memorise the batch.

The E4 single-story overfit: the loss on the one 128-token story shown to the model falls from
6.2821 to 0.0157 in a hundred steps (trajectory recorded by `E4_single_story_overfit.py
--trajectory`), while the loss on a different story rises from 6.2374 to 7.9667 — above the
uniform-guess line ln 512 = 6.2383. Values come from facts/handcalc.toml (e4.*).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "11-1-memorise-the-batch"

STEPS = (1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def _num(text: str) -> float:
    return float(text.replace(",", ""))


def master() -> str:
    f = _facts()
    x0, x1 = 96.0, 700.0
    y0, ytop, vmax = 288.0, 64.0, 8.0
    scale = (y0 - ytop) / vmax

    def px(step: int) -> float:
        return x0 + (step - 1) / 99.0 * (x1 - x0)

    def py(v: float) -> float:
        return y0 - v * scale

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 340" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')
    out.append(f'<path d="M{x0:.0f} {y0:.0f} H{x1 + 20:.0f}" fill="none" stroke="currentColor" stroke-width="1.2"/>')
    out.append(f'<path d="M{x0:.0f} {ytop:.0f} V{y0:.0f}" fill="none" stroke="currentColor" stroke-width="0.8" opacity="0.5"/>')
    out.append('<text x="24" y="66" fill="currentColor" font-size="11" opacity="0.85">{{yaxis}}</text>')
    out.append(f'<text x="{(x0 + x1) / 2:.0f}" y="{y0 + 24:.0f}" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.85">{{{{xaxis}}}}</text>')

    # uniform-guess line and the target line
    u = _num(f["e4.uniform_ln512"])
    out.append(f'<path d="M{x0:.0f} {py(u):.1f} H{x1:.0f}" fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="6 4" opacity="0.7"/>')
    out.append(f'<text x="{x1:.0f}" y="{py(u) + 14:.1f}" fill="currentColor" font-size="11" text-anchor="end" opacity="0.85">{{{{uniform}}}} {u}</text>')
    tgt = _num(f["e4.target"])
    out.append(f'<path d="M{x0:.0f} {py(tgt):.1f} H{x1:.0f}" fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="2 5" opacity="0.55"/>')
    out.append(f'<text x="{x0 + 4:.0f}" y="{py(tgt) - 8:.1f}" fill="currentColor" font-size="11" opacity="0.8">{{{{target}}}} {f["e4.target"]}</text>')

    # the story's trajectory
    pts = []
    for step in STEPS:
        key = "e4.story.step1" if step == 1 else ("e4.story.step100" if step == 100 else f"e4.traj.{step}")
        pts.append((px(step), py(_num(f[key])), f[key]))
    d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f} {y:.1f}" for i, (x, y, _v) in enumerate(pts))
    out.append(f'<path d="{d}" fill="none" stroke="currentColor" stroke-width="1.8"/>')
    for x, y, _v in pts[:2] + pts[-2:]:
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="currentColor"/>')
    out.append(f'<text x="{px(1):.0f}" y="{py(_num(f["e4.story.step1"])) - 10:.1f}" fill="currentColor" font-size="13">{{{{story}}}}</text>')
    out.append(f'<text x="{px(100):.0f}" y="{py(_num(f["e4.story.step100"])) - 12:.1f}" fill="currentColor" font-size="13" text-anchor="end">{f["e4.story.step100"]}</text>')

    # the other story: before -> after
    ob, oa = _num(f["e4.other.before"]), _num(f["e4.other.after"])
    out.append(f'<path d="M{px(1):.1f} {py(ob):.1f} L{px(100):.1f} {py(oa):.1f}" fill="none" stroke="currentColor" stroke-width="1.4" stroke-dasharray="7 4" opacity="0.85"/>')
    out.append(f'<circle cx="{px(1):.1f}" cy="{py(ob):.1f}" r="2.6" fill="currentColor"/>')
    out.append(f'<circle cx="{px(100):.1f}" cy="{py(oa):.1f}" r="2.6" fill="currentColor"/>')
    out.append(f'<text x="{px(100):.0f}" y="{py(oa) - 10:.1f}" fill="currentColor" font-size="13" text-anchor="end">{{{{other}}}}</text>')

    out.append('<text x="24" y="322" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
