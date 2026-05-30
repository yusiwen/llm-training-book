"""Chapter 22, figure 1 (G-type): throughput and compile on GB10.

Grouped bars of milliseconds per optimizer step (eager vs torch.compile) for the four
configs, with the speed-up and the two token rates under each group and the run protocol on
the figure. Every number is read from facts/numbers.toml.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "22-1-throughput-and-compile"
CFGS = ("a260k", "b1m", "c11m", "d26m")


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    y0, ytop, vmax = 250.0, 70.0, 500.0
    scale = (y0 - ytop) / vmax
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 372" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="26" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="46" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')
    # legend
    out.append('<rect x="520" y="16" width="16" height="10" fill="currentColor" opacity="0.32"/>')
    out.append('<text x="542" y="25" fill="currentColor" font-size="11" opacity="0.9">{{legend_eager}}</text>')
    out.append('<rect x="620" y="16" width="16" height="10" fill="currentColor" opacity="0.72"/>')
    out.append('<text x="642" y="25" fill="currentColor" font-size="11" opacity="0.9">{{legend_compiled}}</text>')
    out.append(f'<path d="M50 {y0:.0f} H730" fill="none" stroke="currentColor" stroke-width="1.2"/>')
    out.append('<text x="24" y="66" fill="currentColor" font-size="11" opacity="0.85">{{yaxis}}</text>')
    centers = [120, 280, 440, 600]
    for cx, cfg in zip(centers, CFGS):
        e = float(f[f"compile.{cfg}.eager_ms"])
        c = float(f[f"compile.{cfg}.compiled_ms"])
        for dx, val, op, label in ((-52, e, 0.32, f[f"compile.{cfg}.eager_ms"]),
                                   (4, c, 0.72, f[f"compile.{cfg}.compiled_ms"])):
            h = val * scale
            out.append(f'<rect x="{cx + dx}" y="{y0 - h:.1f}" width="48" height="{h:.1f}" rx="2" fill="currentColor" opacity="{op}"/>')
            out.append(f'<text x="{cx + dx + 24}" y="{y0 - h - 6:.1f}" fill="currentColor" font-size="11" text-anchor="middle">{label}</text>')
        out.append(f'<text x="{cx}" y="{y0 + 20:.0f}" fill="currentColor" font-size="12" text-anchor="middle">{{{{r_{cfg}}}}}</text>')
        out.append(f'<text x="{cx}" y="{y0 + 38:.0f}" fill="currentColor" font-size="11" text-anchor="middle" font-weight="bold">{f[f"compile.{cfg}.speedup"]}x</text>')
        out.append(f'<text x="{cx}" y="{y0 + 56:.0f}" fill="currentColor" font-size="11" text-anchor="middle" opacity="0.85">{f[f"compile.{cfg}.eager_tok_s"]} → {f[f"compile.{cfg}.compiled_tok_s"]}</text>')
    out.append(f'<text x="24" y="{y0 + 76:.0f}" fill="currentColor" font-size="11" opacity="0.7">{{{{row_tok}}}}</text>')
    out.append(f'<text x="24" y="{y0 + 94:.0f}" fill="currentColor" font-size="11" opacity="0.7">{{{{protocol}}}}</text>')
    out.append('</svg>')
    return "\n".join(out) + "\n"
