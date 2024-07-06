"""Drawing helpers for figure masters.

A master is an SVG whose words are `{{slot}}` placeholders. `scripts/figures/build.py`
substitutes the slot from `figures/labels/<base>.toml` to produce the `.en.svg` and
`.zh.svg` pairs, so geometry exists once and the two languages can never drift.

Only the standard library is used; the helpers below keep a figure short enough to read
(60 lines of SVG is the ceiling in AUTHORING §4). A number may be written literally in a
label slot only if it exists in `facts/numbers.toml` or `facts/handcalc.toml` — gate G8
checks every `<text>` number.
"""

from __future__ import annotations

WIDTH = 760  # the mdBook content column; viewBox width is always 760


def esc(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg(height: int, body, aria: str = "aria") -> str:
    """Wrap body lines into an inline SVG. `body` may be a string or a list of lines.

    `aria` is the label slot of the aria-label attribute.
    """
    inner = "\n".join(body) if isinstance(body, (list, tuple)) else body
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
        f'role="img" aria-label="{{{{{aria}}}}}">\n' + inner + "\n</svg>\n"
    )


def lab(x, y, slot, size=13, anchor="middle", weight=None, opacity=None) -> str:
    """A text label whose words come from the label table slot `slot`."""
    attrs = [f'x="{x}"', f'y="{y}"', 'fill="currentColor"', f'font-size="{size}"']
    if anchor != "start":
        attrs.append(f'text-anchor="{anchor}"')
    if weight:
        attrs.append(f'font-weight="{weight}"')
    if opacity is not None:
        attrs.append(f'opacity="{opacity}"')
    return f'<text {" ".join(attrs)}>{{{{{slot}}}}}</text>'


def num(x, y, text, size=12, anchor="start", opacity=None) -> str:
    """A literal: numbers or symbols (math, ids), never prose words."""
    attrs = [f'x="{x}"', f'y="{y}"', 'fill="currentColor"', f'font-size="{size}"']
    if anchor != "start":
        attrs.append(f'text-anchor="{anchor}"')
    if opacity is not None:
        attrs.append(f'opacity="{opacity}"')
    return f'<text {" ".join(attrs)}>{esc(text)}</text>'


def box(x, y, w, h, rx=6, opacity=None) -> str:
    o = f' opacity="{opacity}"' if opacity is not None else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="none" stroke="currentColor" stroke-width="1.4"{o}/>')


def band(x, y, w, h, opacity=0.06) -> str:
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
            f'fill="currentColor" opacity="{opacity}"/>')


def arrow(x1, y1, x2, y2, marker="m00", dashed=False) -> str:
    dash = ' stroke-dasharray="4 3"' if dashed else ""
    return (f'<path d="M{x1} {y1} L{x2} {y2}" fill="none" stroke="currentColor" '
            f'stroke-width="1.2"{dash} marker-end="url(#{marker})"/>')


def marker_def(marker="m00") -> str:
    return (
        f'<defs><marker id="{marker}" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0 0 L10 5 L0 10 z" fill="currentColor"/></marker></defs>'
    )
