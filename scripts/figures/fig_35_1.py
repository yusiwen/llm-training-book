"""Chapter 35, figure 1 (G-type; the plan lists it as an S-type) — GRPO: the group is the baseline.

A schematic, not a measurement. Top row: the four models of PPO, with the critic and the learned
reward model drawn dashed and marked gone. Below: one prompt becomes a group of sampled answers
(old policy), a checker scores each, the group mean and standard deviation turn the scores into
advantages, and those enter the clipped surrogate with a KL leash to the frozen reference.
No numeric labels anywhere: the figure is stamped *schematic — not measured*.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "35-1-grpo-the-group-is-the-baseline"


def _card(x: int, y: int, w: int, h: int, title: str, lines: tuple[str, ...],
          dashed: bool = False, opacity: str = "0.35") -> list[str]:
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="none" '
           f'stroke="currentColor" stroke-width="1"{dash} opacity="{opacity}"/>']
    out.append(f'<text x="{x + 12}" y="{y + 24}" fill="currentColor" font-size="12" '
               f'opacity="{opacity if dashed else "0.9"}">{{{{{title}}}}}</text>')
    for i, slot in enumerate(lines):
        out.append(f'<text x="{x + 12}" y="{y + 46 + 20 * i}" fill="currentColor" '
                   f'font-size="11" opacity="{opacity if dashed else "0.75"}">{{{{{slot}}}}}</text>')
    return out


def master() -> str:
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 560" role="img" '
           'aria-label="{{aria}}">']
    out.append('<defs><marker id="m351" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
               'markerHeight="7" orient="auto-start-reverse">'
               '<path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker></defs>')
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    # the four models of PPO: two kept, two gone
    out.append('<text x="24" y="78" fill="currentColor" font-size="11" opacity="0.7">{{models_head}}</text>')
    out += _card(24, 88, 168, 62, "pol_t", ("pol_l",))
    out += _card(200, 88, 168, 62, "ref_t", ("ref_l",))
    out += _card(376, 88, 168, 62, "cr_t", ("cr_l",), dashed=True, opacity="0.45")
    out += _card(552, 88, 168, 62, "rm_t", ("rm_l",), dashed=True, opacity="0.45")

    # the step: prompt -> group of answers -> checker -> group statistics -> objective
    out.append('<text x="24" y="180" fill="currentColor" font-size="11" opacity="0.7">{{step_head}}</text>')
    out += _card(24, 192, 190, 112, "prompt_t", ("prompt_l1", "prompt_l2"))
    out += _card(256, 192, 210, 112, "check_t", ("check_l1", "check_l2"))
    out += _card(506, 192, 230, 112, "stat_t", ("stat_l1", "stat_l2"))

    out.append('<path d="M214 248 H252" fill="none" stroke="currentColor" stroke-width="1.2" '
               'marker-end="url(#m351)"/>')
    out.append('<path d="M466 248 H502" fill="none" stroke="currentColor" stroke-width="1.2" '
               'marker-end="url(#m351)"/>')
    out.append('<path d="M621 304 V332" fill="none" stroke="currentColor" stroke-width="1.2" '
               'marker-end="url(#m351)"/>')

    out.append('<rect x="24" y="338" width="712" height="96" rx="6" fill="none" '
               'stroke="currentColor" stroke-width="1.4" opacity="0.8"/>')
    out.append('<text x="40" y="364" fill="currentColor" font-size="12" opacity="0.9">{{obj_t}}</text>')
    out.append('<text x="40" y="392" fill="currentColor" font-size="13" opacity="0.95">{{obj_l1}}</text>')
    out.append('<text x="40" y="416" fill="currentColor" font-size="11" opacity="0.75">{{obj_l2}}</text>')

    out.append('<rect x="247" y="452" width="266" height="30" rx="4" fill="none" '
               'stroke="currentColor" stroke-width="1" stroke-dasharray="4 3" opacity="0.8"/>')
    out.append('<text x="380" y="472" fill="currentColor" font-size="12" text-anchor="middle" '
               'opacity="0.9">{{stamp}}</text>')
    out.append('<text x="24" y="512" fill="currentColor" font-size="11" opacity="0.7">{{foot1}}</text>')
    out.append('<text x="24" y="534" fill="currentColor" font-size="11" opacity="0.6">{{foot2}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
