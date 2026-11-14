"""Chapter 13, figure 1 (G-type): the row map of the gpt4-clean parquet.

One bar for all 2,732,634 rows (test + reserved + val are a sliver at the head), then the
first 20,000 rows enlarged into their three blocks: test 0-4,999, reserved 5,000-9,999,
val 10,000-19,999. Every printed number comes from facts/numbers.toml or facts/handcalc.toml.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "13-1-row-map"


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    total = f["splits.total.rows"]
    train_stories = f["splits.train.stories"]
    train_start = f["splits.train.start"]
    train_end = f["splits.train.end"]
    origin = f["splits.row.origin"]
    test_end = f["splits.test.end"]
    res_start = f["splits.reserved.start"]
    res_end = f["splits.reserved.end"]
    val_start = f["splits.val.start"]
    val_end = f["splits.val.end"]
    test_stories = f["splits.test.stories"]
    res_stories = f["splits.reserved.stories"]
    val_stories = f["splits.val.stories"]
    head_rows = f["splits.head.rows"]

    x0, x1 = 40.0, 720.0
    w_all = x1 - x0
    # 20,000 / 2,732,634 of the full bar; draw at least 6 px so the head stays visible
    head_w = max(6.0, w_all * 20000.0 / float(total.replace(",", "")))

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 320" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    # --- the whole file -----------------------------------------------------
    out.append('<text x="40" y="82" fill="currentColor" font-size="12" opacity="0.9">{{whole_title}}</text>')
    out.append(f'<text x="720" y="82" fill="currentColor" font-size="12" text-anchor="end" opacity="0.9">{total} {{{{rows_word}}}}</text>')
    out.append(f'<rect x="{x0:.0f}" y="92" width="{head_w:.1f}" height="28" rx="2" fill="currentColor" opacity="0.95"/>')
    out.append(f'<rect x="{x0 + head_w:.1f}" y="92" width="{w_all - head_w:.1f}" height="28" rx="2" fill="currentColor" opacity="0.28"/>')
    out.append(f'<text x="40" y="142" fill="currentColor" font-size="11" opacity="0.85">{{{{train_name}}}} · {train_start}–{train_end} · {train_stories} {{{{stories}}}}</text>')

    # --- the head, enlarged -------------------------------------------------
    out.append(f'<text x="40" y="176" fill="currentColor" font-size="12" opacity="0.9">{{{{zoomed_title}}}} {head_rows} {{{{rows_word}}}}</text>')
    zy, zh = 188.0, 48.0
    segs = [
        (x0, 170.0, 0.55, "{{test_name}}", f"{origin}–{test_end}", f"{test_stories} {{{{stories}}}}"),
        (x0 + 170.0, 170.0, 0.22, "{{reserved_name}}", f"{res_start}–{res_end}", f"{res_stories} {{{{rows_word}}}} · {{{{untouched}}}}"),
        (x0 + 340.0, 340.0, 0.40, "{{val_name}}", f"{val_start}–{val_end}", f"{val_stories} {{{{stories}}}}"),
    ]
    for sx, sw, op, name, rng, count in segs:
        out.append(f'<rect x="{sx:.0f}" y="{zy:.0f}" width="{sw:.0f}" height="{zh:.0f}" fill="currentColor" opacity="{op:.2f}"/>')
        out.append(f'<text x="{sx + sw / 2:.0f}" y="208" fill="currentColor" font-size="12" text-anchor="middle" opacity="0.95">{name}</text>')
        out.append(f'<text x="{sx + sw / 2:.0f}" y="226" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.9">{rng}</text>')
        out.append(f'<text x="{sx + sw / 2:.0f}" y="258" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.8">{count}</text>')
    for gx in (x0, x0 + 170.0, x0 + 340.0, x1):
        out.append(f'<path d="M{gx:.0f} {zy:.0f} V{zy + zh:.0f}" fill="none" stroke="currentColor" stroke-width="1" opacity="0.7"/>')
    out.append(f'<rect x="{x0:.0f}" y="{zy:.0f}" width="{w_all:.0f}" height="{zh:.0f}" fill="none" stroke="currentColor" stroke-width="1" opacity="0.6"/>')

    out.append('<text x="24" y="300" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
