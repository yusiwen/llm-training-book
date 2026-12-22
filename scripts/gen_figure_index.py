#!/usr/bin/env python3
"""Generate the Appendix H figure index from the chapter captions and the rendered figures.

The index is not typed by hand: every row comes from a caption line in a chapter
(`Figure NN-k · ...` in English, `图 NN-k · ...` in Chinese) plus the figure files, so the
index cannot drift from the book. The page carries the generated block between the two HTML
comment markers; everything else on the page is prose. `--check` regenerates the block in
memory and fails on any byte difference (the same pattern as `scripts/gen_appendix_d.py`).

  python3 scripts/gen_figure_index.py --write   # rewrite both pages' generated block
  python3 scripts/gen_figure_index.py --check   # verify both pages
  python3 scripts/gen_figure_index.py --stats   # the counts the appendix quotes
Standard library only.
"""

from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BEGIN = "<!-- BEGIN GENERATED: figure-index -->"
END = "<!-- END GENERATED: figure-index -->"
PAGES = {
    "en": ROOT / "src/en/appendix/h-figure-index/index.md",
    "zh": ROOT / "src/zh/appendix/h-figure-index/index.md",
}
CAPTION_RE = {
    "en": re.compile(r"^Figure (\d+-\d+) · (.+)$"),
    "zh": re.compile(r"^图 (\d+-\d+) · (.+)$"),
}
SVG_RE = re.compile(r"^(\d\d)-(\d+)-([a-z0-9-]+)\.(en|zh)\.svg$")
HEADER = {
    "en": "| Figure | Chapter | What it shows | Drawn |\n|---|---|---|---|",
    "zh": "| 图 | 章 | 画的是什么 | 画法 |\n|---|---|---|---|",
}


def captions(lang: str) -> dict[str, tuple[str, str]]:
    """id -> (chapter dir name, caption text) from the edition's chapter pages.

    A caption may wrap onto the following lines (a markdown paragraph), so the continuation
    lines are joined into one string until a blank line or a block-level marker.
    """
    out: dict[str, tuple[str, str]] = {}
    for page in sorted((ROOT / "src" / lang).rglob("index.md")):
        lines = page.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            m = CAPTION_RE[lang].match(line.strip())
            if not m:
                continue
            parts = [m.group(2).strip()]
            for cont in lines[i + 1:]:
                s = cont.strip()
                if not s or s.startswith(("#", "<", "|", "```", "{{", "-", "*")) or CAPTION_RE[lang].match(s):
                    break
                parts.append(s)
            text = " ".join(parts).replace("|", "\\|")
            out[m.group(1)] = (page.parent.name, text)
    return out


def figure_files() -> dict[str, dict[str, str]]:
    """id -> {lang: base} for every rendered figure pair, plus the drawing method."""
    out: dict[str, dict[str, str]] = {}
    for p in sorted((ROOT / "figures").glob("*.svg")):
        m = SVG_RE.match(p.name)
        if not m:
            continue
        fid = f"{int(m.group(1))}-{int(m.group(2))}"
        out.setdefault(fid, {})[m.group(4)] = p.name.rsplit(".", 2)[0]
    return out


def method(base: str) -> str:
    """G when a generator script exists for the figure, S for a hand-authored master."""
    nn, k = base.split("-")[:2]
    script = ROOT / "scripts" / "figures" / f"fig_{int(nn):02d}_{k}.py"
    return "G" if script.exists() else "S"


def sort_key(fid: str) -> tuple[int, int]:
    nn, k = fid.split("-")
    return int(nn), int(k)


def table(lang: str) -> list[str]:
    caps = captions(lang)
    files = figure_files()
    rows = [HEADER[lang]]
    for fid in sorted(files, key=sort_key):
        base = files[fid][lang]
        chapter = fid.split("-")[0].lstrip("0") or "0"
        text = caps.get(fid, ("", ""))[1]
        rows.append(f"| {fid} | {chapter} | {text} | {method(base)} |")
    return rows


def block(lang: str) -> str:
    return "\n".join([BEGIN, *table(lang), END])


def check() -> int:
    failures = 0
    en, zh = captions("en"), captions("zh")
    files = figure_files()
    ids = set(files)
    for name, caps in (("en", en), ("zh", zh)):
        for fid in sorted(ids - set(caps), key=sort_key):
            print(f"[FAIL] figure {fid} has no {name} caption", file=sys.stderr)
            failures += 1
        for fid in sorted(set(caps) - ids, key=sort_key):
            print(f"[FAIL] caption {fid} ({name}) has no rendered figure", file=sys.stderr)
            failures += 1
        for fid in sorted(ids & set(caps), key=sort_key):
            pair = files[fid]
            if name not in pair:
                print(f"[FAIL] figure {fid} has no .{name}.svg", file=sys.stderr)
                failures += 1
    for lang, page in PAGES.items():
        if not page.exists():
            continue
        text = page.read_text(encoding="utf-8")
        start, stop = text.find(BEGIN), text.find(END)
        if start < 0 or stop < 0:
            print(f"[FAIL] {page.relative_to(ROOT)}: generated markers are missing", file=sys.stderr)
            failures += 1
            continue
        have = text[start:stop + len(END)]
        want = block(lang)
        if have != want:
            diff = "\n".join(difflib.unified_diff(have.splitlines(), want.splitlines(),
                                                  fromfile="page", tofile="generated", lineterm=""))
            print(f"[FAIL] {page.relative_to(ROOT)}: generated block is stale\n{diff}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


def write() -> int:
    for lang, page in PAGES.items():
        if not page.exists():
            print(f"[FAIL] {page.relative_to(ROOT)} does not exist yet", file=sys.stderr)
            return 1
        text = page.read_text(encoding="utf-8")
        start, stop = text.find(BEGIN), text.find(END)
        if start < 0 or stop < 0:
            print(f"[FAIL] {page.relative_to(ROOT)}: generated markers are missing", file=sys.stderr)
            return 1
        page.write_text(text[:start] + block(lang) + text[stop + len(END):], encoding="utf-8")
    return 0


def stats() -> int:
    files = figure_files()
    kinds: dict[str, int] = {}
    for fid, langs in files.items():
        m = method(langs.get("en") or next(iter(langs.values())))
        kinds[m] = kinds.get(m, 0) + 1
    print(f"figures: {len(files)} pairs ({kinds.get('G', 0)} generated, {kinds.get('S', 0)} schematic)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()
    if args.stats:
        return stats()
    if args.write:
        return write()
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
