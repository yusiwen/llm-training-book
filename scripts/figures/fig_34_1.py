"""Chapter 34, figure 1 (G-type; the plan lists it as an S-type) — DPO is a re-parameterisation.

One preference pair drawn through two paths: the PPO path of chapter 33 (a reward model
scores the two answers) and the DPO path of this chapter (the implicit reward
beta * ln(pi_theta / pi_ref)). Both paths reach the same margin and the same pair loss.
Every number is the chapter's hand calculation, read from facts/handcalc.toml: margin 0.80,
sigma 0.689974, loss 0.371101, push 0.155013, beta 0.5, gap 1.60.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "34-1-dpo-is-a-reparameterisation"


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def _s(name: str) -> str:
    return "{{" + name + "}}"


def _card(x: int, y: int, w: int, h: int, title: str, lines: tuple[str, ...]) -> list[str]:
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="none" '
           f'stroke="currentColor" stroke-width="1" opacity="0.35"/>']
    out.append(f'<text x="{x + 16}" y="{y + 28}" fill="currentColor" font-size="12" '
               f'opacity="0.9">{_s(title)}</text>')
    for i, slot in enumerate(lines):
        out.append(f'<text x="{x + 16}" y="{y + 54 + 22 * i}" fill="currentColor" '
                   f'font-size="11" opacity="0.75">{_s(slot)}</text>')
    return out


def master() -> str:
    f = _facts()
    margin, gap, beta = f["dpo.moved.margin"], f["dpo.moved.delta"], f["dpo.beta"]
    sigma, loss, push = f["dpo.moved.sigma"], f["dpo.moved.loss"], f["dpo.moved.push"]

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 520" role="img" '
           f'aria-label="{_s("aria")}">']
    out.append('<defs><marker id="m341" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
               'markerHeight="7" orient="auto-start-reverse">'
               '<path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker></defs>')
    out.append(f'<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{_s("head")}</text>')
    out.append(f'<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{_s("sub")}</text>')

    # left: the PPO path of chapter 33
    out += _card(30, 76, 330, 172, "ppo_title", ("ppo_l1", "ppo_l2"))
    out.append(f'<text x="46" y="204" fill="currentColor" font-size="11" opacity="0.75">{_s("margin_lbl")}</text>')
    out.append(f'<text x="46" y="232" fill="currentColor" font-size="13" opacity="0.95">{margin}</text>')

    # right: the DPO path of this chapter
    out += _card(400, 76, 330, 172, "dpo_title", ("dpo_l1", "dpo_l2"))
    out.append(f'<text x="416" y="204" fill="currentColor" font-size="11" opacity="0.75">{_s("margin_lbl2")}</text>')
    out.append(f'<text x="416" y="232" fill="currentColor" font-size="13" opacity="0.95">'
               f'β Δ = {beta} × {gap} = {margin}</text>')

    # both paths feed one pair loss
    out.append('<path d="M195 256 L330 320" fill="none" stroke="currentColor" stroke-width="1.2" '
               'marker-end="url(#m341)"/>')
    out.append('<path d="M565 256 L430 320" fill="none" stroke="currentColor" stroke-width="1.2" '
               'marker-end="url(#m341)"/>')

    out.append('<rect x="210" y="324" width="340" height="112" rx="6" fill="none" '
               'stroke="currentColor" stroke-width="1.4" opacity="0.8"/>')
    out.append(f'<text x="226" y="352" fill="currentColor" font-size="12" opacity="0.9">{_s("loss_title")}</text>')
    out.append(f'<text x="226" y="382" fill="currentColor" font-size="13" opacity="0.95">'
               f'−ln σ({margin}) = {loss}</text>')
    out.append(f'<text x="226" y="408" fill="currentColor" font-size="12" opacity="0.85">'
               f'σ = {sigma}   push = {push}</text>')
    out.append(f'<text x="226" y="428" fill="currentColor" font-size="11" opacity="0.7">{_s("loss_l2")}</text>')

    out.append(f'<text x="24" y="470" fill="currentColor" font-size="11" opacity="0.7">{_s("foot_note")}</text>')
    out.append(f'<text x="24" y="492" fill="currentColor" font-size="11" opacity="0.6">{_s("foot_note2")}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
