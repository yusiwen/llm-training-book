"""Chapter 36, figure 2 (G-type) — one, two, three, four copies.

The post-training layers as a ladder of fp32 copies of C-11M in memory: SFT one copy
(43.519 MiB), DPO two (87.038), GRPO with a learned reward model three (130.557), PPO
four (174.076), and GRPO with a checker's reward back at two. Every number is read from
facts/numbers.toml and facts/handcalc.toml (ppo.copy.*, dpo.two.mib, grpo.three.mib,
ppo.four.mib, era_b.c11m.params).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "36-2-one-two-three-four-copies"


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    x0, max_px = 250.0, 330.0
    px_per_mb = max_px / float(f["ppo.four.mib"])

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 370" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append(f'<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{{{sub}}}} = '
               f'{f["era_b.c11m.params"]} × 4 {{{{bytes}}}} = {f["ppo.copy.mib"]} {{{{mib}}}}</text>')

    rows = ((90, "ppo.copy.mib", "r_sft", "", "0.42"),
            (134, "dpo.two.mib", "r_dpo", "", "0.30"),
            (178, "grpo.three.mib", "r_grpo", "in_grpo", "0.30"),
            (222, "ppo.four.mib", "r_ppo", "in_ppo", "0.42"))
    for y, key, rslot, inside, opacity in rows:
        w = float(f[key]) * px_per_mb
        out.append(f'<text x="24" y="{y + 18}" fill="currentColor" font-size="12" '
                   f'opacity="0.9">{{{{{rslot}}}}}</text>')
        out.append(f'<rect x="{x0:.0f}" y="{y}" width="{w:.1f}" height="26" rx="3" '
                   f'fill="currentColor" opacity="{opacity}"/>')
        if inside:
            out.append(f'<text x="{x0 + 12:.0f}" y="{y + 18}" fill="currentColor" font-size="11" '
                       f'opacity="0.95">{{{{{inside}}}}}</text>')
        out.append(f'<text x="596" y="{y + 18}" fill="currentColor" font-size="12">'
                   f'{f[key]} {{{{mib}}}}</text>')

    # GRPO with a checker's reward falls back to two copies
    y, key = 266, "dpo.two.mib"
    w = float(f[key]) * px_per_mb
    out.append(f'<text x="24" y="{y + 18}" fill="currentColor" font-size="12" opacity="0.9">{{{{r_gchk}}}}</text>')
    out.append(f'<rect x="{x0:.0f}" y="{y}" width="{w:.1f}" height="26" rx="3" fill="none" '
               f'stroke="currentColor" stroke-width="1.4" stroke-dasharray="5 4" opacity="0.8"/>')
    out.append(f'<text x="{x0 + 12:.0f}" y="{y + 18}" fill="currentColor" font-size="11" '
               f'opacity="0.8">{{{{in_ghost}}}}</text>')
    out.append(f'<text x="596" y="{y + 18}" fill="currentColor" font-size="12" opacity="0.85">'
               f'{f[key]} {{{{mib}}}}</text>')

    out.append('<text x="24" y="330" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append('<text x="24" y="352" fill="currentColor" font-size="11" opacity="0.7">{{foot_note2}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
