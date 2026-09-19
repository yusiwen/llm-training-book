"""Chapter 29, figure 1 (G-type; the plan lists it as an S-type) — what a real SFT run looks like.

A schematic, not a measurement: left, the SFT loss on instruction pairs falls fast and flattens
(overfitting the pairs is normal); right, the pretraining validation loss, re-measured on the same
story split after the fine-tune, rises — the forgetting that the SFT loss does not see. No numeric
axis labels: the whole point is the shape, and the figure is stamped *schematic — not measured*.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "29-1-what-a-real-sft-run-looks-like"


def _panel(x0: float, title: str, note: str, xlab: str, curve: str, dashed: bool) -> list[str]:
    out = []
    out.append(f'<rect x="{x0:.0f}" y="74" width="348" height="258" rx="6" fill="none" stroke="currentColor" stroke-width="1" opacity="0.35"/>')
    out.append(f'<text x="{x0 + 16:.0f}" y="94" fill="currentColor" font-size="11" opacity="0.85">{title}</text>')
    ax = x0 + 40
    out.append(f'<path d="M{ax:.0f} 286 V112 H{ax + 288:.0f}" fill="none" stroke="currentColor" stroke-width="1.1" opacity="0.7"/>')
    dash = ' stroke-dasharray="7 4"' if dashed else ""
    out.append(f'<path d="{curve}" fill="none" stroke="currentColor" stroke-width="1.8"{dash}/>')
    out.append(f'<text x="{x0 + 16:.0f}" y="308" fill="currentColor" font-size="11" opacity="0.8">{note}</text>')
    out.append(f'<text x="{x0 + 16:.0f}" y="324" fill="currentColor" font-size="11" opacity="0.6">{xlab}</text>')
    return out


def master() -> str:
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 420" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    left = "M80 130 C150 210 190 272 260 278 L328 280"
    right = "M428 250 C500 242 540 222 610 196 L716 168"
    out += _panel(24, "{{left_title}}", "{{left_note}}", "{{x_left}}", left, False)
    out += _panel(388, "{{right_title}}", "{{right_note}}", "{{x_right}}", right, True)

    out.append(f'<rect x="247" y="352" width="266" height="30" rx="4" fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="4 3" opacity="0.8"/>')
    out.append('<text x="380" y="372" fill="currentColor" font-size="12" text-anchor="middle" opacity="0.9">{{stamp}}</text>')
    out.append('<text x="24" y="406" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
