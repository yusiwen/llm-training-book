"""Chapter 40, figure 1 (G-type schematic) — TinyLLM's post-training pipeline.

Three data builders feed one SFT start (S2); three arms run in parallel, PPO hangs off the
reward model behind a gate, and LoRA is a side door on SFT. No numeric labels: the measured
values stay in chapters 39-40 and in experiment E11.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("figlib", _HERE / "lib.py")
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)  # type: ignore[union-attr]

BASE = "40-1-post-training-pipeline"


def _box(x: int, y: int, w: int, h: int, tag: str, title: str, lines: tuple[str, ...]) -> list[str]:
    out = [lib.box(x, y, w, h)]
    out.append(lib.lab(x + 12, y + 18, tag, size=11, anchor="start", opacity=0.6))
    out.append(lib.lab(x + 12, y + 38, title, size=13, anchor="start", weight="bold", opacity=0.95))
    for i, slot in enumerate(lines):
        out.append(lib.lab(x + 12, y + 50 + 13 * i, slot, size=11, anchor="start", opacity=0.82))
    return out


def master() -> str:
    rows: list[str] = [lib.marker_def()]
    rows.append(lib.lab(24, 26, "head", size=14, anchor="start", opacity=0.9))
    rows.append(lib.lab(24, 46, "sub", size=11, anchor="start", opacity=0.7))
    # row 1: three data builders
    rows += _box(24, 62, 224, 70, "d_sft_tag", "d_sft_t", ("d_sft_1", "d_sft_2"))
    rows += _box(268, 62, 224, 70, "d_pref_tag", "d_pref_t", ("d_pref_1", "d_pref_2"))
    rows += _box(512, 62, 224, 70, "d_rlvr_tag", "d_rlvr_t", ("d_rlvr_1", "d_rlvr_2"))
    rows.append(lib.arrow(136, 132, 300, 156))
    rows.append(lib.arrow(380, 132, 380, 156))
    rows.append(lib.arrow(624, 132, 460, 156))
    # row 2: the shared start
    rows += _box(270, 158, 220, 66, "s2_tag", "s2_t", ("s2_1", "s2_2"))
    rows.append(lib.arrow(330, 224, 136, 246))
    rows.append(lib.arrow(380, 224, 380, 246))
    rows.append(lib.arrow(430, 224, 624, 246))
    # row 3: three parallel arms
    rows += _box(24, 248, 224, 88, "rm_tag", "rm_t", ("rm_1", "rm_2", "rm_3"))
    rows += _box(268, 248, 224, 88, "dpo_tag", "dpo_t", ("dpo_1", "dpo_2"))
    rows += _box(512, 248, 224, 88, "grpo_tag", "grpo_t", ("grpo_1", "grpo_2"))
    # row 4: the gated PPO arm under RM, plus the shared retention ruler
    rows.append(lib.arrow(136, 336, 136, 370))
    rows.append(lib.lab(146, 360, "gate", size=11, anchor="start", opacity=0.7))
    rows += _box(24, 372, 224, 88, "ppo_tag", "ppo_t", ("ppo_1", "ppo_2", "ppo_3"))
    rows += _box(268, 372, 468, 88, "guard_tag", "guard_t", ("guard_1", "guard_2"))
    rows.append(lib.lab(24, 474, "foot", size=11, anchor="start", opacity=0.7))
    body = "\n".join(rows)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 480" role="img" '
        'aria-label="{{aria}}">\n' + body + "\n</svg>\n"
    )
