#!/usr/bin/env python3
"""Generate the Appendix D provenance tables from facts/numbers.toml and facts/handcalc.toml.

The page carries the generated block between the two HTML comment markers below; everything
else on the page is prose. `--check` regenerates each edition's block in memory, compares it
byte-for-byte with the block in the page, and fails on any difference (the same pattern as
`scripts/figures/build.py --check`). Standard library only.

  python3 scripts/gen_appendix_d.py --lang en --write   # rewrite the en page's block
  python3 scripts/gen_appendix_d.py --check             # verify every page that exists
  python3 scripts/gen_appendix_d.py --stats             # counts printed by the lab
"""

from __future__ import annotations

import argparse
import difflib
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BEGIN = "<!-- BEGIN GENERATED: provenance -->"
END = "<!-- END GENERATED: provenance -->"
PAGES = {
    "en": ROOT / "src/en/appendix/d-provenance/index.md",
    "zh": ROOT / "src/zh/appendix/d-provenance/index.md",
}

SECTIONS = (
    ("report", "Report numbers", "报告数字"),
    ("experiment", "Experiment numbers", "实验数字"),
    ("literature", "Literature numbers", "文献数字"),
    ("handcalc", "Hand calculations", "手算"),
)
HEADER = {
    "en": "| Key | Value | Kind | Source | sha256 |",
    "zh": "| 键 | 值 | 类型 | 来源 | sha256 |",
}
CHAPTER = {"en": "Chapter {ch} — {n} rows", "zh": "第 {ch} 章——{n} 行"}
SECTION = {"en": "{name} — {n} rows", "zh": "{name}——{n} 行"}


def _load() -> tuple[list[dict], list[dict]]:
    numbers = tomllib.loads((ROOT / "facts/numbers.toml").read_text(encoding="utf-8")).get("number", [])
    calcs = tomllib.loads((ROOT / "facts/handcalc.toml").read_text(encoding="utf-8")).get("calc", [])
    return numbers, calcs


def _chapter_order(chapters: set[str]) -> list[str]:
    return sorted(chapters, key=lambda c: (0, int(c)) if c.isdigit() else (1, c))


def _cell(value: object) -> str:
    text = str(value).replace("|", "\\|")
    if "`" in text:
        return text
    return f"`{text}`"


def records() -> dict[str, list[dict]]:
    """All facts as provenance rows, grouped by kind in section order."""
    numbers, calcs = _load()
    out: dict[str, list[dict]] = {key: [] for key, _, _ in SECTIONS}
    for rec in numbers:
        kind = str(rec.get("kind", ""))
        if kind not in out:
            raise SystemExit(f"facts/numbers.toml: record {rec.get('key')!r} has unknown kind {kind!r}")
        source = str(rec.get("source", ""))
        if kind == "experiment" and "/" not in source:
            source = f"facts/experiments/{source}"
        out[kind].append({
            "key": str(rec["key"]),
            "value": str(rec["value"]),
            "kind": kind,
            "source": source,
            "sha": (str(rec["sha256"])[:12] if rec.get("sha256") else "—"),
            "chapter": str(rec.get("chapter", "")),
        })
    for rec in calcs:
        out["handcalc"].append({
            "key": str(rec["key"]),
            "value": str(rec["value"]),
            "kind": "handcalc",
            "source": "facts/handcalc.toml",
            "sha": "—",
            "chapter": str(rec.get("chapter", "")),
        })
    for rows in out.values():
        # numeric chapter order, then key order, so two runs on the same facts are identical
        rows.sort(key=lambda r: ((0, f"{int(r['chapter']):08d}") if r["chapter"].isdigit()
                                 else (1, r["chapter"]), r["key"]))
    return out


def block(lang: str) -> str:
    if lang not in PAGES:
        raise SystemExit(f"unknown language {lang!r}")
    data = records()
    lines = [BEGIN]
    for kind, name_en, name_zh in SECTIONS:
        rows = data[kind]
        if not rows:
            continue
        name = name_en if lang == "en" else name_zh
        lines.append("")
        lines.append(f"### " + SECTION[lang].format(name=name, n=len(rows)))
        chapters: dict[str, list[dict]] = {}
        for row in rows:
            chapters.setdefault(row["chapter"], []).append(row)
        for ch in _chapter_order(set(chapters)):
            group = chapters[ch]
            lines.append("")
            label = f"{int(ch)}" if ch.isdigit() else ch
            lines.append("#### " + CHAPTER[lang].format(ch=label, n=len(group)))
            lines.append("")
            lines.append(HEADER[lang])
            lines.append("|---|---|---|---|---|")
            for r in group:
                lines.append(
                    f"| {_cell(r['key'])} | {_cell(r['value'])} | {r['kind']} | "
                    f"{_cell(r['source'])} | {_cell(r['sha'])} |"
                )
    lines.append("")
    lines.append(END)
    return "\n".join(lines)


def extract_block(text: str) -> str:
    begins = list(re.finditer(r"^" + re.escape(BEGIN) + r"$", text, flags=re.M))
    ends = list(re.finditer(r"^" + re.escape(END) + r"$", text, flags=re.M))
    if len(begins) != 1 or len(ends) != 1:
        raise ValueError(f"expected exactly one {BEGIN} line and one {END} line")
    start, stop = begins[0].start(), ends[0].end()
    if stop < start:
        raise ValueError("END marker appears before BEGIN marker")
    return text[start:stop]


def check() -> int:
    failures = 0
    for lang in ("en", "zh"):
        page = PAGES[lang]
        if not page.exists():
            print(f"appendix D: {lang} page not present (pending)")
            continue
        want = block(lang)
        try:
            have = extract_block(page.read_text(encoding="utf-8"))
        except ValueError as exc:
            print(f"[FAIL] {page.relative_to(ROOT)}: {exc}", file=sys.stderr)
            failures += 1
            continue
        if have.encode("utf-8") != want.encode("utf-8"):
            print(f"[FAIL] {page.relative_to(ROOT)}: generated provenance block differs from facts", file=sys.stderr)
            diff = list(difflib.unified_diff(
                have.splitlines(), want.splitlines(),
                fromfile=f"{page.relative_to(ROOT)} (committed)", tofile="regenerated", lineterm="",
            ))
            for line in diff[:24]:
                print("  " + line, file=sys.stderr)
            failures += 1
        else:
            print(f"appendix D: {lang} table matches facts")
    return 1 if failures else 0


def write(lang: str) -> int:
    page = PAGES[lang]
    if not page.exists():
        print(f"[FAIL] {page.relative_to(ROOT)} does not exist; create the page with its markers first",
              file=sys.stderr)
        return 1
    text = page.read_text(encoding="utf-8")
    try:
        old = extract_block(text)
    except ValueError as exc:
        print(f"[FAIL] {page.relative_to(ROOT)}: {exc}", file=sys.stderr)
        return 1
    new = block(lang)
    if old == new:
        print(f"appendix D: {lang} table already current")
        return 0
    page.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"appendix D: wrote {page.relative_to(ROOT)}")
    return 0


def stats() -> int:
    data = records()
    total = sum(len(v) for v in data.values())
    counts = ", ".join(f"{len(data[k])} {k}" for k, _, _ in SECTIONS)
    chapters = sorted({r["chapter"] for rows in data.values() for r in rows}, key=lambda c: int(c))
    sources = {k: len({r["source"] for r in data[k] if k != "handcalc"}) for k, _, _ in SECTIONS}
    print(f"appendix D: {total} rows — {counts}")
    print(f"chapters: {len(chapters)} (ch{int(chapters[0])}–{int(chapters[-1])})")
    print("sources: " + ", ".join(f"{sources[k]} {k}" for k, _, _ in SECTIONS if k != "handcalc"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=("en", "zh"), default="en", help="edition to write (default: en)")
    ap.add_argument("--write", action="store_true", help="rewrite the page's generated block")
    ap.add_argument("--check", action="store_true", help="compare every existing page with the generated block")
    ap.add_argument("--stats", action="store_true", help="print row and source counts")
    args = ap.parse_args()
    if args.check:
        return check()
    if args.write:
        return write(args.lang)
    if args.stats:
        return stats()
    print(block(args.lang))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
