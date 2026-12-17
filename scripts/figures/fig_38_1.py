"""Chapter 38, figure 1 (G-type; the plan lists it as an S-type) — Phase 2: the route.

The flagship schematic of the last chapter. Five waypoints down a single line: the C-11M
checkpoint (--init-from, weights only), the reserved rows, the templated instruction pairs,
SFT with the labels mask, and evaluation. A right-hand column lists the three files the
contract adds beside the two pieces TinyLLM already has, and the stamp box says NOT RUN.
No numeric labels anywhere: the figure is stamped *schematic — not measured*.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "38-1-tinyllm-phase-2-route"

X = 24
W = 500
H = 84
Y0 = 72
STEP = 100


def _card(i: int, y: int, a: str, b: str, c: str) -> list[str]:
    out = [f'<circle cx="12" cy="{y + 42}" r="5" fill="none" stroke="currentColor" '
           f'stroke-width="1.4" opacity="0.85"/>']
    out.append(f'<rect x="{X}" y="{y}" width="{W}" height="{H}" rx="6" fill="none" '
               f'stroke="currentColor" stroke-width="1.4" opacity="0.75"/>')
    out.append(f'<text x="{X + 16}" y="{y + 24}" fill="currentColor" font-size="13" '
               f'font-weight="bold" opacity="0.95">{{{{c{i}t}}}}</text>')
    for j, slot in enumerate((a, b, c)):
        out.append(f'<text x="{X + 16}" y="{y + 44 + 15 * j}" fill="currentColor" '
                   f'font-size="11" opacity="0.8">{{{{{slot}}}}}</text>')
    return out


def master() -> str:
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 612" role="img" '
           'aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="14" opacity="0.9">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    cards = [
        ("c1a", "c1b", "c1c"),
        ("c2a", "c2b", "c2c"),
        ("c3a", "c3b", "c3c"),
        ("c4a", "c4b", "c4c"),
        ("c5a", "c5b", "c5c"),
    ]
    for i, (a, b, c) in enumerate(cards, start=1):
        y = Y0 + STEP * (i - 1)
        out += _card(i, y, a, b, c)
        if i < len(cards):
            # the line between one waypoint and the next
            out.append(f'<path d="M12 {y + 47} V{y + 42 + STEP - 5}" fill="none" '
                       f'stroke="currentColor" stroke-width="1.2" opacity="0.4"/>')

    # right column: what the contract adds, what already exists
    rx = 548
    out.append(f'<text x="{rx}" y="96" fill="currentColor" font-size="12" '
               f'opacity="0.9">{{{{rh1}}}}</text>')
    out.append(f'<text x="{rx + 4}" y="118" fill="currentColor" font-size="11" '
               f'opacity="0.85">{{{{rf1}}}}</text>')
    out.append(f'<text x="{rx + 4}" y="134" fill="currentColor" font-size="11" '
               f'opacity="0.85">{{{{rf2}}}}</text>')
    out.append(f'<text x="{rx + 4}" y="150" fill="currentColor" font-size="11" '
               f'opacity="0.85">{{{{rf3}}}}</text>')
    out.append(f'<text x="{rx}" y="188" fill="currentColor" font-size="12" '
               f'opacity="0.9">{{{{rh2}}}}</text>')
    out.append(f'<text x="{rx + 4}" y="210" fill="currentColor" font-size="11" '
               f'opacity="0.85">{{{{ri1}}}}</text>')
    out.append(f'<text x="{rx + 4}" y="226" fill="currentColor" font-size="11" '
               f'opacity="0.85">{{{{ri2}}}}</text>')
    out.append(f'<text x="{rx + 4}" y="242" fill="currentColor" font-size="11" '
               f'opacity="0.85">{{{{ri3}}}}</text>')

    # the stamp: NOT RUN, schematic — not measured
    out.append(f'<rect x="{rx}" y="270" width="188" height="66" rx="4" fill="none" '
               f'stroke="currentColor" stroke-width="1.2" stroke-dasharray="4 3" opacity="0.8"/>')
    out.append(f'<text x="{rx + 94}" y="298" fill="currentColor" font-size="14" '
               f'font-weight="bold" text-anchor="middle" opacity="0.95">{{{{stamp}}}}</text>')
    out.append(f'<text x="{rx + 94}" y="318" fill="currentColor" font-size="11" '
               f'text-anchor="middle" opacity="0.8">{{{{snote}}}}</text>')
    out.append(f'<text x="{rx}" y="362" fill="currentColor" font-size="11" '
               f'opacity="0.7">{{{{snote2}}}}</text>')
    out.append(f'<text x="{rx}" y="378" fill="currentColor" font-size="11" '
               f'opacity="0.7">{{{{snote3}}}}</text>')

    out.append('<text x="24" y="580" fill="currentColor" font-size="11" opacity="0.7">{{foot1}}</text>')
    out.append('<text x="24" y="598" fill="currentColor" font-size="11" opacity="0.6">{{foot2}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"