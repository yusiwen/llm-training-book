"""Chapter 31, figure 1 (G-type; the plan lists it as an S-type) — a checklist, not a loss.

A schematic, not a measurement: the 50-prompt checklist as three buckets (format compliance,
instruction following, refusal rate) beside the one strip that val bpb on stories can see — the
base distribution (forgetting). No numeric labels: the figure is stamped *schematic — not
measured*, like figure 29-1.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "31-1-a-checklist-not-a-loss"


def _card(x: int, title_slot: str, lines: tuple[str, str, str]) -> list[str]:
    out = []
    out.append(f'<rect x="{x}" y="90" width="224" height="172" rx="6" fill="none" '
               f'stroke="currentColor" stroke-width="1" opacity="0.35"/>')
    out.append(f'<text x="{x + 14}" y="116" fill="currentColor" font-size="12" '
               f'opacity="0.9">{{{{{title_slot}}}}}</text>')
    for y, slot in zip((146, 168, 190), lines):
        out.append(f'<text x="{x + 14}" y="{y}" fill="currentColor" font-size="11" '
                   f'opacity="0.75">{{{{{slot}}}}}</text>')
    return out


def master() -> str:
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 500" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')
    out.append('<text x="24" y="76" fill="currentColor" font-size="11" opacity="0.85">{{checklist_title}}</text>')

    out += _card(24, "c1_title", ("c1_l1", "c1_l2", "c1_l3"))
    out += _card(268, "c2_title", ("c2_l1", "c2_l2", "c2_l3"))
    out += _card(512, "c3_title", ("c3_l1", "c3_l2", "c3_l3"))

    # the story ruler: what val bpb sees and what it cannot
    out.append('<rect x="24" y="292" width="348" height="104" rx="6" fill="none" '
               'stroke="currentColor" stroke-width="1" opacity="0.35"/>')
    out.append('<text x="40" y="316" fill="currentColor" font-size="11" opacity="0.9">{{sees_title}}</text>')
    out.append('<text x="40" y="342" fill="currentColor" font-size="11" opacity="0.75">{{sees_l1}}</text>')
    out.append('<text x="40" y="364" fill="currentColor" font-size="11" opacity="0.75">{{sees_l2}}</text>')

    out.append('<rect x="388" y="292" width="348" height="104" rx="6" fill="none" '
               'stroke="currentColor" stroke-width="1" stroke-dasharray="5 4" opacity="0.5"/>')
    out.append('<text x="404" y="316" fill="currentColor" font-size="11" opacity="0.9">{{blind_title}}</text>')
    out.append('<text x="404" y="342" fill="currentColor" font-size="11" opacity="0.75">{{blind_l1}}</text>')
    out.append('<text x="404" y="364" fill="currentColor" font-size="11" opacity="0.75">{{blind_l2}}</text>')

    out.append('<rect x="247" y="416" width="266" height="30" rx="4" fill="none" stroke="currentColor" '
               'stroke-width="1" stroke-dasharray="4 3" opacity="0.8"/>')
    out.append('<text x="380" y="436" fill="currentColor" font-size="12" text-anchor="middle" '
               'opacity="0.9">{{stamp}}</text>')
    out.append('<text x="24" y="474" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
