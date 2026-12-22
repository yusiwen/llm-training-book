"""Chapter 5, figure 2 (G-type): what would have to change.

The same five-target E6 toy as figure 5-1, with the two prompt positions crossed out and
labelled -1: they leave the sum and the count, so the mean is over the three response targets
only. The per-target -log p values, the response-only mean, the ratio and the target counts
come from facts/handcalc.toml (e6.*).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "05-2-what-would-have-to-change"

CARD_X0, CARD_STEP, CARD_W = 30, 130, 118
CARD_Y, CARD_H = 104, 252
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
    resp_mean = f["e6.resp.nats"]
    ratio = f["e6.ratio"]
    n_prompt = int(f["e6.targets.prompt"])
    row_end = CARD_X0 + CARD_STEP * 4 + CARD_W
    prompt_end = CARD_X0 + CARD_STEP * (n_prompt - 1) + CARD_W
    resp_start = CARD_X0 + CARD_STEP * n_prompt

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 450" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    # the two bands: prompt (label -1), response (scored)
    out.append(f'<rect x="{CARD_X0}" y="58" width="{prompt_end - CARD_X0}" height="36" '
               'fill="currentColor" opacity="0.10"/>')
    out.append(f'<text x="{(CARD_X0 + prompt_end) / 2:.0f}" y="74" fill="currentColor" '
               'font-size="11" text-anchor="middle" opacity="0.85">{{band_prompt_l1}}</text>')
    out.append(f'<text x="{(CARD_X0 + prompt_end) / 2:.0f}" y="88" fill="currentColor" '
               'font-size="11" text-anchor="middle" opacity="0.7">{{band_prompt_l2}}</text>')
    out.append(f'<rect x="{resp_start}" y="58" width="{row_end - resp_start}" height="36" '
               'fill="currentColor" opacity="0.10"/>')
    out.append(f'<text x="{(resp_start + row_end) / 2:.0f}" y="74" fill="currentColor" '
               'font-size="11" text-anchor="middle" opacity="0.85">{{band_resp_l1}}</text>')
    out.append(f'<text x="{(resp_start + row_end) / 2:.0f}" y="88" fill="currentColor" '
               'font-size="11" text-anchor="middle" opacity="0.7">{{band_resp_l2}}</text>')

    # five cards: the two prompt ones greyed and crossed, the three response ones scored
    for i, v in enumerate(values):
        x = CARD_X0 + CARD_STEP * i
        h = float(v) * SCALE
        masked = i < n_prompt
        box_op, bar_op, text_op = ("0.3", "0.14", "0.4") if masked else ("0.45", "0.40", "1")
        out.append(f'<rect x="{x}" y="{CARD_Y}" width="{CARD_W}" height="{CARD_H}" rx="5" '
                   f'fill="none" stroke="currentColor" stroke-width="1.2" opacity="{box_op}"/>')
        out.append(f'<text x="{x + CARD_W / 2:.0f}" y="{CARD_Y + 24}" fill="currentColor" '
                   f'font-size="11" text-anchor="middle" opacity="{text_op}">{{{{target}}}} {i + 1}</text>')
        out.append(f'<rect x="{x + 32}" y="{BASE_Y - h:.1f}" width="54" height="{h:.1f}" rx="2" '
                   f'fill="currentColor" opacity="{bar_op}"/>')
        out.append(f'<text x="{x + CARD_W / 2:.0f}" y="{BASE_Y + 22:.0f}" fill="currentColor" '
                   f'font-size="13" text-anchor="middle" opacity="{text_op}">{v}</text>')
        if masked:
            out.append(f'<path d="M{x + 6} {CARD_Y + 6} L{x + CARD_W - 6} {CARD_Y + CARD_H - 6} '
                       f'M{x + CARD_W - 6} {CARD_Y + 6} L{x + 6} {CARD_Y + CARD_H - 6}" fill="none" '
                       'stroke="currentColor" stroke-width="1.2" opacity="0.45"/>')

    out.append(f'<path d="M{CARD_X0} {BASE_Y:.0f} H{row_end}" fill="none" stroke="currentColor" '
               'stroke-width="1.2"/>')
    # the mean over the three scored targets only
    my = BASE_Y - float(resp_mean) * SCALE
    out.append(f'<path d="M{resp_start} {my:.1f} H{row_end}" fill="none" stroke="currentColor" '
               'stroke-width="1" stroke-dasharray="6 4" opacity="0.75"/>')
    out.append(f'<text x="{row_end + 8}" y="{my - 4:.1f}" fill="currentColor" font-size="11" '
               'opacity="0.85">{{mean_word}}</text>')
    out.append(f'<text x="{row_end + 8}" y="{my + 12:.1f}" fill="currentColor" '
               f'font-size="12">{resp_mean}</text>')

    out.append('<text x="24" y="382" fill="currentColor" font-size="11" opacity="0.85">{{yaxis}}</text>')
    out.append(f'<text x="24" y="406" fill="currentColor" font-size="12">{{{{ratio_pre}}}} {ratio}</text>')
    out.append('<text x="24" y="430" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append('</svg>')
    return "\n".join(out) + "\n"
