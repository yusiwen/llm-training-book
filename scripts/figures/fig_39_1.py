"""Chapter 39, figure 1 (G-type schematic) — the four Phase 3 arms and their outcomes.

No numeric labels: the measured numbers live in the chapter and in E9. Each card names the
data, the objective and the recorded outcome so a reader can see the whole post-training
layer on one page.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "39-1-phase-3-arms"


def _card(x: int, y: int, tag: str, title: str, lines: tuple[str, ...]) -> list[str]:
    out = [
        f'<rect x="{x}" y="{y}" width="336" height="128" rx="6" fill="none" '
        f'stroke="currentColor" stroke-width="1.3" opacity="0.8"/>',
        f'<text x="{x + 14}" y="{y + 22}" fill="currentColor" font-size="11" '
        f'opacity="0.6">{{{{{tag}}}}}</text>',
        f'<text x="{x + 14}" y="{y + 44}" fill="currentColor" font-size="14" '
        f'font-weight="bold" opacity="0.95">{{{{{title}}}}}</text>',
    ]
    for i, slot in enumerate(lines):
        out.append(
            f'<text x="{x + 14}" y="{y + 66 + 18 * i}" fill="currentColor" font-size="11" '
            f'opacity="0.82">{{{{{slot}}}}}</text>'
        )
    return out


def master() -> str:
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 360" role="img" '
        'aria-label="{{aria}}">'
    ]
    out.append('<text x="24" y="28" fill="currentColor" font-size="14" opacity="0.9">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')
    out += _card(24, 66, "tag_rm", "t_rm", ("rm1", "rm2", "rm3"))
    out += _card(400, 66, "tag_dpo", "t_dpo", ("dpo1", "dpo2", "dpo3"))
    out += _card(24, 212, "tag_grpo", "t_grpo", ("grpo1", "grpo2", "grpo3"))
    out += _card(400, 212, "tag_ppo", "t_ppo", ("ppo1", "ppo2", "ppo3"))
    out.append('<text x="24" y="346" fill="currentColor" font-size="11" opacity="0.7">{{foot}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
