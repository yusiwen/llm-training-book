"""Chapter 25, figure 1 (G-type; the plan lists it as an S-type) — a base model has nowhere to stop.

E3 prompt 1, `Q: What is the capital of France?\nA:`, continued greedily for 32 tokens by the
archived C-11M checkpoint on CPU. Each bar is the probability of the token the model chose at that
step (the 32 values are the `--probs` run recorded in facts/experiments/E3.md); the annotations
carry the five numbers kept in facts/numbers.toml (fig_25_1.*): 32 tokens, first p 0.1421,
min 0.1106, max 0.8191, p(EOS) max 0.0022.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = "25-1-a-base-model-has-nowhere-to-stop"

# chosen-token probabilities of the 32 greedy steps (E3 --probs; geometry only, labels use facts)
P = (0.1421, 0.5678, 0.7690, 0.8161, 0.6507, 0.2047, 0.2547, 0.2481, 0.7266, 0.2975,
     0.1531, 0.4837, 0.7544, 0.4906, 0.8191, 0.4444, 0.7456, 0.3832, 0.4952, 0.1106,
     0.3423, 0.4251, 0.1813, 0.8016, 0.1779, 0.6967, 0.5804, 0.2030, 0.2074, 0.2538,
     0.1394, 0.1668)


def _facts() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, table in (("numbers.toml", "number"), ("handcalc.toml", "calc")):
        data = tomllib.loads((ROOT / "facts" / name).read_text(encoding="utf-8"))
        out.update({row["key"]: str(row["value"]) for row in data.get(table, [])})
    return out


def master() -> str:
    f = _facts()
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 430" role="img" aria-label="{{aria}}">']
    out.append('<text x="24" y="28" fill="currentColor" font-size="12" opacity="0.85">{{head}}</text>')
    out.append('<text x="24" y="48" fill="currentColor" font-size="11" opacity="0.7">{{sub}}</text>')

    # the prompt
    out.append('<rect x="24" y="60" width="712" height="64" rx="4" fill="currentColor" opacity="0.08"/>')
    out.append('<text x="36" y="78" fill="currentColor" font-size="11" opacity="0.8">{{prompt}}</text>')
    out.append('<text x="36" y="98" fill="currentColor" font-size="13">Q: What is the capital of France?</text>')
    out.append('<text x="36" y="114" fill="currentColor" font-size="13">A:</text>')

    # continuation strip: 32 bars
    x0, cell, bw, ybase, scale = 30.0, 21.5, 14.0, 312.0, 190.0
    peak = max(range(len(P)), key=lambda i: P[i])
    low = min(range(len(P)), key=lambda i: P[i])
    for i, p in enumerate(P):
        x = x0 + i * cell
        h = p * scale
        out.append(f'<rect x="{x:.1f}" y="{ybase - h:.1f}" width="{bw:.0f}" height="{h:.1f}" rx="1.5" fill="currentColor" opacity="0.34"/>')
        if i in (0, peak, low):
            op = "0.85" if i == peak else "0.7"
            out.append(f'<text x="{x + bw / 2:.1f}" y="{ybase - h - 7:.1f}" fill="currentColor" font-size="11" text-anchor="middle" opacity="{op}">{p:.4f}</text>')
    out.append(f'<path d="M{24} {ybase:.0f} H736" fill="none" stroke="currentColor" stroke-width="1"/>')
    out.append(f'<text x="24" y="{ybase + 18:.0f}" fill="currentColor" font-size="11" opacity="0.85">{{{{strip}}}}</text>')
    out.append(f'<text x="736" y="{ybase + 18:.0f}" fill="currentColor" font-size="11" text-anchor="end" opacity="0.8">{{{{minmax}}}} {f["fig_25_1.p_min"]} / {f["fig_25_1.p_max"]}</text>')
    out.append(f'<text x="24" y="{ybase + 36:.0f}" fill="currentColor" font-size="11" opacity="0.8">{{{{first}}}} {f["fig_25_1.first_p"]}</text>')
    out.append(f'<text x="736" y="{ybase + 36:.0f}" fill="currentColor" font-size="11" text-anchor="end" opacity="0.8">{{{{eos}}}} {f["fig_25_1.eos_p_max"]}</text>')

    # the continuation, as text
    out.append('<rect x="24" y="352" width="712" height="38" rx="4" fill="currentColor" opacity="0.05"/>')
    out.append('<text x="36" y="376" fill="currentColor" font-size="12">{{cont}}</text>')
    out.append('<text x="24" y="418" fill="currentColor" font-size="11" opacity="0.7">{{foot_note}}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
