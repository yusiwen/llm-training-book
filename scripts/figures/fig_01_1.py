"""Figure 1-1 (G-type) — two steps of the next-token loop, measured on C-11M.

Bars are the top entries of the next-token table after `Once upon a time` and after the comma
is appended. Probabilities are read from facts/numbers.toml (kind experiment, recorded in
facts/experiments/01-1-next-token.md), not typed here.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import arrow, box, lab, marker_def, num, svg  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "01-1-next-token-loop"
MARKER = "m011"
SCALE = 220  # pixels for probability 1.0


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def bars(x0: int, y0: int, rows: list[tuple[str, int, str | None]]) -> list[str]:
    """rows: (token text, bar pixels, probability label or None)."""
    out = []
    bx = x0 + 96
    for i, (token, width, label) in enumerate(rows):
        y = y0 + i * 24
        out.append(num(x0 + 88, y + 12, token, size=12, anchor="end"))
        out.append(
            f'<rect x="{bx}" y="{y + 1}" width="{max(width, 1)}" height="14" '
            f'fill="currentColor" opacity="0.14"/>'
        )
        out.append(f'<rect x="{bx}" y="{y + 12}" width="{max(width, 1)}" height="2" fill="currentColor"/>')
        if label:
            out.append(num(bx + max(width, 1) + 7, y + 12, label, size=11))
    return out


def master() -> str:
    f = _facts()
    s1a, s1b = f["fig_01_1.step1.top1_p"], f["fig_01_1.step1.top2_p"]
    s2a, s2b, s2c = f["fig_01_1.step2.top1_p"], f["fig_01_1.step2.top2_p"], f["fig_01_1.step2.top3_p"]
    body = [marker_def(MARKER)]
    # the prefix
    body.append(box(20, 16, 720, 42))
    body.append(lab(34, 42, "prompt_label", size=12, anchor="start", opacity="0.8"))
    body.append(num(190, 42, "Once upon a time", size=14))

    # panel 1
    body.append(box(20, 74, 344, 164))
    body.append(lab(34, 98, "step1_label", size=12, anchor="start", opacity="0.85"))
    body.append(
        "\n".join(
            bars(
                20,
                112,
                [
                    (",", round(float(s1a) * SCALE), s1a),
                    (" there", round(float(s1b) * SCALE), s1b),
                    (" in", 1, None),
                    (" a", 1, None),
                    (" two", 1, None),
                ],
            )
        )
    )

    # arrow between the panels
    body.append(arrow(366, 156, 388, 156, marker=MARKER))

    # panel 2
    body.append(box(392, 74, 348, 164))
    body.append(lab(406, 98, "step2_label", size=12, anchor="start", opacity="0.85"))
    body.append(
        "\n".join(
            bars(
                392,
                112,
                [
                    (" there", round(float(s2a) * SCALE), s2a),
                    (" in", round(float(s2b) * SCALE), s2b),
                    (" a", round(float(s2c) * SCALE), s2c),
                    (" two", 1, None),
                    (" on", 1, None),
                ],
            )
        )
    )

    body.append(lab(380, 268, "loop_label", size=12, opacity="0.85"))
    return svg(288, "\n".join(body))
