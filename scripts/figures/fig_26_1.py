"""Chapter 26, figure 1 (G-type): a dialogue is a format.

The E5 render of `<s> User: Hi! </s> <s> Assistant: Hello! </s>` with tok2048: 21 token chips
in two turns, each chip carrying its piece text and the id underneath. Boundaries are BOS/EOS
(ids 1 and 2), role words are ordinary pieces (`▁ U s er :` — five chips each), content is the
rest. Ids and counts come from facts/numbers.toml (fig_26_1.id.*, chat.*) and facts/experiments/
E5.md.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "26-1-a-dialogue-is-a-format"

TURN1 = [(1, "<s>", "b"), (1975, "▁", "r"), (2033, "U", "r"), (1984, "s", "r"), (285, "er", "r"),
         (2030, ":", "r"), (309, "▁H", "c"), (1983, "i", "c"), (2008, "!", "c"), (2, "</s>", "b")]
TURN2 = [(1, "<s>", "b"), (388, "▁A", "r"), (561, "ss", "r"), (651, "ist", "r"), (714, "ant", "r"),
         (2030, ":", "r"), (316, "▁He", "c"), (296, "ll", "c"), (1979, "o", "c"), (2008, "!", "c"),
         (2, "</s>", "b")]
FILL = {"b": "0.55", "r": "0.26", "c": "0.11"}


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def _esc(value: str) -> str:
    """Piece text is data: `<s>` and `</s>` must not be parsed as tags."""
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _row(chips: list[tuple[int, str, str]], y: float, x0: float, cell: float, w: float) -> list[str]:
    out = []
    for i, (tid, piece, kind) in enumerate(chips):
        x = x0 + i * cell
        out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="34" rx="3" fill="currentColor" opacity="{FILL[kind]}"/>')
        out.append(f'<text x="{x + w / 2:.1f}" y="{y + 15:.1f}" fill="currentColor" font-size="11" text-anchor="middle">{_esc(piece)}</text>')
        out.append(f'<text x="{x + w / 2:.1f}" y="{y + 28:.1f}" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.7">{tid}</text>')
    return out


def master() -> str:
    f = _facts()
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 400" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')
    out.append('<text x="24" y="82" fill="currentColor" font-size="12" opacity="0.9">{{turn1}}</text>')
    out += _row(TURN1, 92, 24, 52.0, 46.0)
    out.append('<text x="24" y="164" fill="currentColor" font-size="12" opacity="0.9">{{turn2}}</text>')
    out += _row(TURN2, 174, 24, 52.0, 46.0)

    # legend
    lx, ly = 24.0, 244.0
    for i, (kind, slot) in enumerate((("b", "leg_boundary"), ("r", "leg_role"), ("c", "leg_content"))):
        x = lx + i * 236.0
        out.append(f'<rect x="{x:.1f}" y="{ly:.1f}" width="18" height="14" rx="2" fill="currentColor" opacity="{FILL[kind]}"/>')
        out.append(f'<text x="{x + 26:.1f}" y="{ly + 12:.1f}" fill="currentColor" font-size="11" opacity="0.85">{{{{{slot}}}}}</text>')

    # the arithmetic strip
    y = 286.0
    out.append(f'<path d="M24 {y:.0f} H736" fill="none" stroke="currentColor" stroke-width="0.8" opacity="0.4"/>')
    out.append(f'<text x="24" y="{y + 22:.0f}" fill="currentColor" font-size="11" opacity="0.85">{{{{ids_line}}}}</text>')
    out.append(f'<text x="24" y="{y + 42:.0f}" fill="currentColor" font-size="11" opacity="0.85">{{{{pieces_line}}}}</text>')
    out.append(f'<text x="24" y="{y + 62:.0f}" fill="currentColor" font-size="11" opacity="0.85">{{{{total_line}}}} {f["chat.render.tokens"]}</text>')
    out.append(f'<text x="24" y="{y + 82:.0f}" fill="currentColor" font-size="11" opacity="0.85">{{{{share_line}}}} {f["chat.role.share_pct"]}%</text>')
    out.append('<text x="24" y="390" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
