"""Figure 2-1 (G-type) — one sentence cut three ways: characters, tok512, tok2048.

Text numbers (48, 16, 13, the two tokens/byte ratios) are read from facts/numbers.toml
(fig_02_1.* from facts/experiments/02-1-tokenize.md; ratios from docs/data-migration.md),
so the figure cannot drift from the chapter's evidence.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import box, lab, num, svg  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "02-1-one-sentence-three-cuts"

TOK512 = (
    "▁Lily · ▁found · ▁a · ▁sh · in · y · ▁red · ▁ro · b · ot · ▁u · nder · "
    "▁the · ▁big · ▁tree · ."
)
TOK2048 = (
    "▁Lily · ▁found · ▁a · ▁shiny · ▁red · ▁ro · b · ot · ▁under · ▁the · "
    "▁big · ▁tree · ."
)


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    chars = f["fig_02_1.chars"]
    p512 = f["fig_02_1.tok512.pieces"]
    p2048 = f["fig_02_1.tok2048.pieces"]
    tpb512 = f["splits.val.tpb"]
    tpb2048 = f["era_b.c11m.tokens_per_byte"]

    body = []
    body.append(num(24, 38, "Lily found a shiny red robot under the big tree.", size=14))

    body.append(box(20, 52, 720, 36))
    body.append(lab(32, 75, "chars_label", size=12, anchor="start"))
    body.append(num(130, 75, chars, size=12))

    body.append(box(20, 96, 720, 36))
    body.append(lab(32, 119, "tok512_label", size=12, anchor="start"))
    body.append(num(120, 119, p512, size=12))
    body.append(num(150, 119, TOK512, size=11))

    body.append(box(20, 140, 720, 36))
    body.append(lab(32, 163, "tok2048_label", size=12, anchor="start"))
    body.append(num(120, 163, p2048, size=12))
    body.append(num(150, 163, TOK2048, size=11))

    body.append(lab(24, 198, "diff_label", size=12, anchor="start", opacity="0.85"))
    body.append(num(24, 218, "▁sh · in · y  ->  ▁shiny        ▁u · nder  ->  ▁under", size=11))

    body.append(lab(24, 250, "tpb_label", size=12, anchor="start", opacity="0.85"))
    body.append(num(24, 274, "tok512: " + tpb512, size=13))
    body.append(num(360, 274, "tok2048: " + tpb2048, size=13))
    body.append(lab(24, 306, "fallback_label", size=12, anchor="start", opacity="0.85"))
    return svg(322, "\n".join(body))
