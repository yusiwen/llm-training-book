"""Chapter 37, figure 1 (G-type; the plan lists it as an S-type) — failure modes and safety.

A schematic, not a measurement: nine failure modes of this book's scope in a three-by-three
grid — prompt-format failure, memorisation / leak, overfitting, reward hacking, sycophancy,
verbosity bias, mode collapse, refusal / over-refusal, hallucination — each card carrying a
symptom, a cause, the chapter that teaches the mechanism and the fix's own failure. A strip
under the grid says evaluation is blind to all nine. No numeric labels: the figure is stamped
*schematic — not measured*, like figures 29-1 / 31-1 / 36-1.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "37-1-failure-modes-and-safety"


def _card(x: int, y: int, n: int) -> list[str]:
    out = [f'<rect x="{x}" y="{y}" width="224" height="146" rx="6" fill="none" '
           f'stroke="currentColor" stroke-width="1" opacity="0.35"/>']
    out.append(f'<text x="{x + 14}" y="{y + 22}" fill="currentColor" font-size="12" '
               f'font-weight="bold" opacity="0.95">{{{{f{n}_title}}}}</text>')
    lines = (
        (y + 46, "s", 0.82),
        (y + 66, "c", 0.78),
        (y + 88, "f", 0.70),
        (y + 110, "tag", 0.58),
    )
    for ly, suffix, op in lines:
        out.append(f'<text x="{x + 14}" y="{ly}" fill="currentColor" font-size="11" '
                   f'opacity="{op}">{{{{f{n}_{suffix}}}}}</text>')
    return out


def master() -> str:
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 700" role="img" '
           'aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="14" opacity="0.9">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    rows = (70, 228, 386)
    cols = (24, 268, 512)
    n = 1
    for y in rows:
        for x in cols:
            out += _card(x, y, n)
            n += 1

    # the evaluation strip: what all nine look like from the one ruler the book has
    out.append('<rect x="24" y="548" width="712" height="38" rx="6" fill="none" '
               'stroke="currentColor" stroke-width="1" stroke-dasharray="5 4" opacity="0.6"/>')
    out.append('<text x="380" y="572" fill="currentColor" font-size="11" text-anchor="middle" '
               'opacity="0.85">{{strip}}</text>')

    out.append('<rect x="247" y="602" width="266" height="28" rx="4" fill="none" '
               'stroke="currentColor" stroke-width="1" stroke-dasharray="4 3" opacity="0.8"/>')
    out.append('<text x="380" y="621" fill="currentColor" font-size="12" text-anchor="middle" '
               'opacity="0.9">{{stamp}}</text>')
    out.append('<text x="24" y="656" fill="currentColor" font-size="11" opacity="0.7">{{foot1}}</text>')
    out.append('<text x="24" y="676" fill="currentColor" font-size="11" opacity="0.6">{{foot2}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
