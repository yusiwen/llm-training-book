#!/usr/bin/env python3
"""Check that Chinese prose in src/zh does not hard-wrap inside a paragraph.

CommonMark turns a single newline inside a paragraph into a space. That is what you
want in English (the wrap sits where a space already was); in Chinese it injects a
visible space in the middle of a sentence, because the source has no space there.
So every Chinese paragraph, list item and figure caption is written on one line.

The check flags a prose line that continues the previous prose line inside the same
block. Fenced code, display math, tables, headings, HTML blocks and the front block
are skipped.

  python3 scripts/check-wrap.py --check   # exit 1 on a wrapped Chinese paragraph
Standard library only.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIST_RE = re.compile(r"^\s*(?:\d+\.|[-*])\s+")
BLOCK_PREFIXES = ("#", "|", "<!--", ">", "%")


def wrapped_lines(text: str) -> list[int]:
    """Line numbers (1-based) of prose lines that continue the previous line."""
    lines = text.split("\n")
    bad: list[int] = []
    in_front = in_code = in_math = in_fig = False
    prev_prose = False
    for i, line in enumerate(lines, 1):
        s = line.strip()
        if i == 1 and s.startswith("<!--"):
            in_front = True
            prev_prose = False
            continue
        if in_front:
            if s == "-->":
                in_front = False
            continue
        if s.startswith("```"):
            in_code = not in_code
            prev_prose = False
            continue
        if in_code:
            continue
        if in_math:
            if s.endswith("$$") or s == "$$":
                in_math = False
            prev_prose = False
            continue
        if s.startswith("$$"):
            if s == "$$" or not s.endswith("$$"):
                in_math = True
            prev_prose = False
            continue
        if s == "<figure>":
            in_fig = True
            prev_prose = False
            continue
        if in_fig:
            if s == "</figure>":
                in_fig = False
            prev_prose = False
            continue
        if LIST_RE.match(line):
            prev_prose = True
            continue
        if (not s or s.startswith(BLOCK_PREFIXES) or s.startswith("<")
                or s.startswith("{{#") or s.startswith("{{<")):
            prev_prose = False
            continue
        if prev_prose:
            bad.append(i)
        prev_prose = True
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="verify src/zh (default)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        cases = [
            ("一段话\n接着写。\n", [2], "wrapped paragraph"),
            ("一段话接着写。\n", [], "one line"),
            ("1. 问题\n   续行？\n", [2], "wrapped list item"),
            ("```\ncode\nmore\n```\n", [], "code fence"),
            ("$$\na\nb\n$$\n", [], "display math"),
            ("## 标题\n正文\n", [], "heading then paragraph"),
            ("<figure>\n{{#include a.svg}}\n</figure>\n\n图 1-1 · 注\n", [], "figure block"),
            ("段落\n\n下一段\n", [], "two paragraphs"),
            ("一段话继续\n{{num:key}} 后面\n", [2], "continuation starting with a marker"),
            ("<figure>\n{{#include a.svg}}\n</figure>\n", [], "include is not prose"),
        ]
        failed = 0
        for text, want, name in cases:
            got = wrapped_lines(text)
            if got != want:
                print(f"[FAIL] selftest {name}: want {want}, got {got}", file=sys.stderr)
                failed += 1
        print(f"check-wrap selftest: {len(cases)} cases, {failed} failed")
        return 1 if failed else 0

    errs = []
    for path in sorted((ROOT / "src/zh").rglob("*.md")):
        for line in wrapped_lines(path.read_text(encoding="utf-8")):
            errs.append(f"{path.relative_to(ROOT)}:{line}: Chinese prose wrapped across lines "
                        "(CommonMark turns the break into a space — keep the paragraph on one line)")
    if errs:
        for e in errs[:40]:
            print(f"[FAIL] {e}", file=sys.stderr)
        if len(errs) > 40:
            print(f"[FAIL] ... and {len(errs) - 40} more", file=sys.stderr)
        return 1
    if not args.quiet:
        n = sum(1 for p in (ROOT / "src/zh").rglob("*.md"))
        print(f"wrap: {n} Chinese files, no hard-wrapped prose")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
