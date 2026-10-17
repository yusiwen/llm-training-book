"""Chapter 33, figure 1 (G-type; the plan lists it as an S-type) — the KL leash.

A schematic, not a measurement: four models around one PPO update — the policy (trained),
the frozen SFT reference tied to it by a KL spring, the frozen reward model that scores a
whole response, and the critic that supplies the baseline for the advantage. No numeric
labels: the figure is stamped *schematic — not measured*.
"""

from __future__ import annotations

BASE = "33-1-the-kl-leash"


def _box(x: int, y: int, w: int, h: int, title: str, lines: tuple[str, ...]) -> list[str]:
    out = []
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="none" '
               f'stroke="currentColor" stroke-width="1" opacity="0.35"/>')
    out.append(f'<text x="{x + 14}" y="{y + 26}" fill="currentColor" font-size="12" '
               f'opacity="0.9">{{{{{title}}}}}</text>')
    for i, slot in enumerate(lines):
        out.append(f'<text x="{x + 14}" y="{y + 52 + 22 * i}" fill="currentColor" '
                   f'font-size="11" opacity="0.75">{{{{{slot}}}}}</text>')
    return out


def master() -> str:
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 520" role="img" aria-label="{{aria}}">']
    out.append('<defs><marker id="m331" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
               'markerHeight="7" orient="auto-start-reverse">'
               '<path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker></defs>')
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    # the four models: policy (trained), reward model (frozen), reference (frozen), critic (trained)
    out += _box(40, 86, 230, 96, "pol_title", ("pol_l1", "pol_l2"))
    out += _box(450, 86, 270, 96, "rm_title", ("rm_l1", "rm_l2"))
    out += _box(40, 326, 230, 100, "ref_title", ("ref_l1", "ref_l2"))
    out += _box(450, 336, 270, 96, "crit_title", ("crit_l1", "crit_l2"))

    # the KL leash: a spring between the policy and its frozen SFT reference
    spring = ["M190 182 L190 190"]
    xs = [178, 202]
    for i, y in enumerate(range(198, 318, 8)):
        spring.append(f"L{xs[i % 2]} {y}")
    spring.append("L190 326")
    out.append('<path d="' + " ".join(spring) + '" fill="none" stroke="currentColor" '
               'stroke-width="1.4"/>')
    out.append('<text x="24" y="240" fill="currentColor" font-size="12" opacity="0.9">{{spring_title}}</text>')
    out.append('<text x="24" y="262" fill="currentColor" font-size="11" opacity="0.75">{{spring_formula}}</text>')

    # the advantage / clip box in the middle
    out += _box(340, 214, 250, 88, "adv_title", ("adv_l1", "adv_l2"))

    # arrows: policy -> reward model -> advantage ; critic -> advantage ; advantage -> policy
    out.append('<path d="M270 134 L442 134" fill="none" stroke="currentColor" stroke-width="1.2" '
               'marker-end="url(#m331)"/>')
    out.append('<text x="356" y="124" fill="currentColor" font-size="11" text-anchor="middle" '
               'opacity="0.8">{{arr_responses}}</text>')
    out.append('<path d="M585 182 L585 212" fill="none" stroke="currentColor" stroke-width="1.2" '
               'marker-end="url(#m331)"/>')
    out.append('<text x="596" y="202" fill="currentColor" font-size="11" opacity="0.8">{{arr_score}}</text>')
    out.append('<path d="M520 336 L520 304" fill="none" stroke="currentColor" stroke-width="1.2" '
               'marker-end="url(#m331)"/>')
    out.append('<text x="530" y="324" fill="currentColor" font-size="11" opacity="0.8">{{arr_baseline}}</text>')
    out.append('<path d="M340 258 H250 V184" fill="none" stroke="currentColor" stroke-width="1.2" '
               'marker-end="url(#m331)"/>')
    out.append('<text x="296" y="248" fill="currentColor" font-size="11" text-anchor="middle" '
               'opacity="0.8">{{arr_update}}</text>')

    out.append('<rect x="247" y="444" width="266" height="30" rx="4" fill="none" stroke="currentColor" '
               'stroke-width="1" stroke-dasharray="4 3" opacity="0.8"/>')
    out.append('<text x="380" y="464" fill="currentColor" font-size="12" text-anchor="middle" '
               'opacity="0.9">{{stamp}}</text>')
    out.append('<text x="24" y="498" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
