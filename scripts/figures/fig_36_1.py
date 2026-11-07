"""Chapter 36, figure 1 (G-type; the plan lists it as an S-type) — the post-training map.

The flagship schematic. Three layers stacked on one base model — SFT (imitate), preference
(score), RLVR (verify) — each card carrying four columns: what the layer needs, what it can
fix, what it cannot fix, and what it costs. A distillation box at the bottom returns to the
SFT layer with an arrow: a stronger teacher's outputs become SFT pairs. No numeric labels
anywhere: the figure is stamped *schematic — not measured*.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "36-1-the-post-training-map"


def _col(x: int, y: int, head: str, lines: tuple[str, ...]) -> list[str]:
    out = [f'<text x="{x}" y="{y + 22}" fill="currentColor" font-size="11" '
           f'opacity="0.6">{{{{{head}}}}}</text>']
    for i, slot in enumerate(lines):
        out.append(f'<text x="{x}" y="{y + 46 + 18 * i}" fill="currentColor" font-size="11" '
                   f'opacity="0.85">{{{{{slot}}}}}</text>')
    return out


def _layer(y: int, name: str, verb: str, cost: tuple[str, str],
           cols: tuple[tuple[str, tuple[str, ...]], ...]) -> list[str]:
    out = [f'<rect x="24" y="{y}" width="680" height="112" rx="6" fill="none" '
           f'stroke="currentColor" stroke-width="1.4" opacity="0.75"/>']
    out.append(f'<path d="M150 {y + 8} V{y + 104}" fill="none" stroke="currentColor" '
               f'stroke-width="1" opacity="0.3"/>')
    out.append(f'<text x="36" y="{y + 28}" fill="currentColor" font-size="13" '
               f'font-weight="bold" opacity="0.95">{{{{{name}}}}}</text>')
    out.append(f'<text x="36" y="{y + 48}" fill="currentColor" font-size="11" '
               f'opacity="0.75">{{{{{verb}}}}}</text>')
    out.append(f'<text x="36" y="{y + 80}" fill="currentColor" font-size="11" '
               f'opacity="0.65">{{{{{cost[0]}}}}}</text>')
    out.append(f'<text x="36" y="{y + 96}" fill="currentColor" font-size="11" '
               f'opacity="0.65">{{{{{cost[1]}}}}}</text>')
    for i, (head, lines) in enumerate(cols):
        out += _col(160 + 184 * i, y, head, lines)
    return out


def master() -> str:
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 652" role="img" '
           'aria-label="{{aria}}">']
    out.append('<defs><marker id="m361" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
               'markerHeight="7" orient="auto-start-reverse">'
               '<path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker></defs>')
    out.append('<text x="24" y="28" fill="currentColor" font-size="14" opacity="0.9">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    out += _layer(64, "t1", "v1", ("c1a", "c1b"), (
        ("n_head", ("n1a", "n1b", "n1c")),
        ("g_head", ("g1a", "g1b", "g1c")),
        ("l_head", ("l1a", "l1b", "l1c")),
    ))
    out += _layer(200, "t2", "v2", ("c2a", "c2b"), (
        ("n_head", ("n2a", "n2b", "n2c")),
        ("g_head", ("g2a", "g2b", "g2c")),
        ("l_head", ("l2a", "l2b", "l2c")),
    ))
    out += _layer(336, "t3", "v3", ("c3a", "c3b"), (
        ("n_head", ("n3a", "n3b", "n3c")),
        ("g_head", ("g3a", "g3b", "g3c")),
        ("l_head", ("l3a", "l3b", "l3c")),
    ))

    # the layers are stacked in order: SFT -> preference -> RLVR
    out.append('<path d="M364 176 V196" fill="none" stroke="currentColor" stroke-width="1.2" '
               'marker-end="url(#m361)"/>')
    out.append('<path d="M364 312 V332" fill="none" stroke="currentColor" stroke-width="1.2" '
               'marker-end="url(#m361)"/>')

    # distillation: a stronger teacher's outputs become SFT pairs in the top layer
    out.append('<rect x="24" y="472" width="680" height="76" rx="6" fill="none" '
               'stroke="currentColor" stroke-width="1.2" stroke-dasharray="5 4" opacity="0.8"/>')
    out.append('<text x="36" y="496" fill="currentColor" font-size="12" opacity="0.9">{{d_head}}</text>')
    out.append('<text x="36" y="518" fill="currentColor" font-size="11" opacity="0.8">{{d_l1}}</text>')
    out.append('<text x="36" y="536" fill="currentColor" font-size="11" opacity="0.8">{{d_l2}}</text>')
    out.append('<path d="M704 510 H724 V120 H708" fill="none" stroke="currentColor" '
               'stroke-width="1.2" stroke-dasharray="5 4" marker-end="url(#m361)"/>')

    out.append('<rect x="247" y="564" width="266" height="30" rx="4" fill="none" '
               'stroke="currentColor" stroke-width="1" stroke-dasharray="4 3" opacity="0.8"/>')
    out.append('<text x="380" y="584" fill="currentColor" font-size="12" text-anchor="middle" '
               'opacity="0.9">{{stamp}}</text>')
    out.append('<text x="24" y="620" fill="currentColor" font-size="11" opacity="0.7">{{foot1}}</text>')
    out.append('<text x="24" y="640" fill="currentColor" font-size="11" opacity="0.6">{{foot2}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
