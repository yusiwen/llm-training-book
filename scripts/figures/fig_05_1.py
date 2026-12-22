"""Chapter 5, figure 1 (G-type): every position weighs the same.

The pretraining loss is a mean over positions. Five target cards under two bands — two prompt
positions and three response positions — each carrying one bar of its -log p, with a dashed line
at the mean over all five. The per-target -log p values, the target counts and the mean come
from facts/handcalc.toml (e6.*).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "05-1-every-position-weighs-the-same"

CARD_X0, CARD_STEP, CARD_W = 30, 130, 118
CARD_Y, CARD_H = 94, 262
BASE_Y = 320.0  # the zero line of the -log p bars
SCALE = 52.0  # px per nat


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    values = [f[f"e6.neglog.{i}"] for i in range(1, 6)]
    mean = f["e6.all.nats"]
    n_prompt = int(f["e6.targets.prompt"])
    row_end = CARD_X0 + CARD_STEP * 4 + CARD_W
    prompt_end = CARD_X0 + CARD_STEP * (n_prompt - 1) + CARD_W
    resp_start = CARD_X0 + CARD_STEP * n_prompt

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 440" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    # the two bands: prompt positions, response positions
    out.append(f'<rect x="{CARD_X0}" y="62" width="{prompt_end - CARD_X0}" height="22" '
               'fill="currentColor" opacity="0.10"/>')
    out.append(f'<text x="{(CARD_X0 + prompt_end) / 2:.0f}" y="77" fill="currentColor" '
               'font-size="11" text-anchor="middle">{{band_prompt}}</text>')
    out.append(f'<rect x="{resp_start}" y="62" width="{row_end - resp_start}" height="22" '
               'fill="currentColor" opacity="0.10"/>')
    out.append(f'<text x="{(resp_start + row_end) / 2:.0f}" y="77" fill="currentColor" '
               'font-size="11" text-anchor="middle">{{band_resp}}</text>')

    # five cards, one bar each
    for i, v in enumerate(values):
        x = CARD_X0 + CARD_STEP * i
        h = float(v) * SCALE
        out.append(f'<rect x="{x}" y="{CARD_Y}" width="{CARD_W}" height="{CARD_H}" rx="5" '
                   'fill="none" stroke="currentColor" stroke-width="1.2" opacity="0.45"/>')
        out.append(f'<text x="{x + CARD_W / 2:.0f}" y="{CARD_Y + 24}" fill="currentColor" '
                   f'font-size="11" text-anchor="middle" opacity="0.75">{{{{target}}}} {i + 1}</text>')
        out.append(f'<rect x="{x + 32}" y="{BASE_Y - h:.1f}" width="54" height="{h:.1f}" rx="2" '
                   'fill="currentColor" opacity="0.40"/>')
        out.append(f'<text x="{x + CARD_W / 2:.0f}" y="{BASE_Y + 22:.0f}" fill="currentColor" '
                   f'font-size="13" text-anchor="middle">{v}</text>')

    # zero line and the mean over all five
    out.append(f'<path d="M{CARD_X0} {BASE_Y:.0f} H{row_end}" fill="none" stroke="currentColor" '
               'stroke-width="1.2"/>')
    my = BASE_Y - float(mean) * SCALE
    out.append(f'<path d="M{CARD_X0} {my:.1f} H{row_end}" fill="none" stroke="currentColor" '
               'stroke-width="1" stroke-dasharray="6 4" opacity="0.75"/>')
    out.append(f'<text x="{row_end + 8}" y="{my - 4:.1f}" fill="currentColor" font-size="11" '
               'opacity="0.85">{{mean_word}}</text>')
    out.append(f'<text x="{row_end + 8}" y="{my + 12:.1f}" fill="currentColor" '
               f'font-size="12">{mean}</text>')

    out.append('<text x="24" y="382" fill="currentColor" font-size="11" opacity="0.85">{{yaxis}}</text>')
    out.append('<text x="24" y="408" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append('</svg>')
    return "\n".join(out) + "\n"
