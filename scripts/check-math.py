#!/usr/bin/env python3
"""Check that every formula in the built site actually reaches MathJax intact.

MathJax runs in the browser on the text nodes mdBook produced, so the markdown pass has
already happened. Two failures are invisible to the rest of the gate:

1. **The markdown escaper eats math.** CommonMark reads a pair of subscript underscores in
   one formula (`\\mathcal{L}_{\\text{SFT}}` ... `N_{\\text{resp}}`) as emphasis, so the page
   gets `<em>` in the middle of the math and MathJax typesets nothing there. The fix is to
   write `\\_` for those underscores in the source — one backslash each.
2. **A LaTeX escape survives into the page.** `\\_` that reaches the HTML means MathJax
   prints a visible backslash inside `\\text{...}` (usually a doubled `\\\\_` in the source).
3. **A control character in a source file.** A `\\f` typed through a string escape becomes a
   form feed and turns `\\frac` into rubbish.
4. **A spacing or brace escape written with one backslash.** CommonMark treats a backslash
   before ASCII punctuation as an escape, so `\\;` `\\,` `\\{` `\\}` in the source arrive at MathJax as
   bare `;` `,` `{` `}` — the page prints the semicolon instead of a space and loses the set braces
   (the preface's rule formula printed `;=;`). Write them doubled (`\\\\;`) so one backslash survives;
   `\\_` is the documented exception (one backslash, markdown turns it into the bare `_` TeX wants).

Run after scripts/build.sh; the source check needs no build.
Standard library only.
"""

from __future__ import annotations

import argparse
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
MATH_RE = re.compile(
    r"\$\$.*?\$\$|\\\[.*?\\\]|\\\(.*?\\\)|(?<!\$)\$(?!\$)[^$\n]+?\$(?!\$)", re.S
)
CODE_RE = re.compile(r"<pre.*?</pre>|<code.*?</code>|<script.*?</script>|<style.*?</style>", re.S)
MAIN_RE = re.compile(r"<main>(.*?)</main>", re.S)
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
SRC_MATH_RE = re.compile(r"\$\$.*?\$\$|(?<!\$)\$(?!\$)[^$\n]+?\$(?!\$)", re.S)
SWALLOWED_RE = re.compile(r"(?<!\\)\\([,;:!={}])")


def check_body(body: str, label: str) -> list[str]:
    """Check one page body (the contents of <main>)."""
    errs: list[str] = []
    body = CODE_RE.sub("", body)
    for span in MATH_RE.finditer(body):
        math = span.group(0)
        tags = sorted(set(TAG_RE.findall(math)))
        if tags:
            snippet = math[:90].replace("\n", " ")
            errs.append(
                f"{label}: HTML {tags} inside math — markdown read the underscores as emphasis "
                f"(escape them as \\_ in the source): {snippet}"
            )
            continue
        if "\\_" in math:
            snippet = math[:90].replace("\n", " ")
            errs.append(f"{label}: \\_ reaches MathJax (it will print the backslash): {snippet}")
        if CONTROL_RE.search(math):
            errs.append(f"{label}: control character inside math")
    return errs


def check_page(path: Path, label: str) -> list[str]:
    text = path.read_text(encoding="utf-8")
    m = MAIN_RE.search(text)
    return check_body(m.group(1) if m else text, label)


def check_sources(root: Path) -> list[str]:
    errs: list[str] = []
    for path in sorted((root / "src").rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        for m in CONTROL_RE.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            errs.append(
                f"{path.relative_to(root)}:{line}: control character U+{ord(m.group(0)):04X} "
                "(a LaTeX command was written through a string escape)"
            )
        for span in SRC_MATH_RE.finditer(text):
            for m in SWALLOWED_RE.finditer(span.group(0)):
                at = span.start() + m.start()
                line = text.count("\n", 0, at) + 1
                snippet = text[at:at + 40].splitlines()[0]
                errs.append(
                    f"{path.relative_to(root)}:{line}: markdown swallows \\{m.group(1)} inside math "
                    f"(write \\\\{m.group(1)} in the source): {snippet}"
                )
    return errs


def run(book: Path) -> list[str]:
    errs = check_sources(book.parent)
    for page in sorted(book.rglob("index.html")):
        if len(page.relative_to(book).parts) < 3:
            continue  # the landing page has no formulas
        errs += check_page(page, str(page.relative_to(book.parent)))
    return errs


CASES = {
    "em-plane": [r"<p>$$ \mathcal{L}<em>{\text{SFT}} = 1 $$</p>", True],
    "em-inline": [r"<p>cost $\text{grad}<em>{x}$ per step</p>", True],
    "backslash-under": [r"<p>$$\text{grad}\_accum$$</p>", True],
    "clean-display": [r"<p>$$\mathcal{L}_{\text{SFT}} = 1$$</p>", False],
    "clean-inline": [r"<p>$p_\theta(x_t)$ and <code>$$ not math $$</code></p>", False],
}


def selftest() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="check-math-"))
    failed = 0
    try:
        for name, (body, want) in CASES.items():
            page = tmp / name / "index.html"
            page.parent.mkdir(parents=True)
            page.write_text(f"<html><body><main>{body}</main></body></html>", encoding="utf-8")
            got = bool(check_page(page, name))
            if got != want:
                print(
                    f"[FAIL] selftest {name}: expected {'an error' if want else 'clean'}, got "
                    f"{'an error' if got else 'clean'}",
                    file=sys.stderr,
                )
                failed += 1
        # the source control-character case: a form feed inside \frac
        root = tmp / "repo"
        (root / "src/en/x").mkdir(parents=True)
        (root / "src/en/x/index.md").write_text("ok\n$$\\frac{1}{2}$$\n", encoding="utf-8")
        if check_sources(root):
            print("[FAIL] selftest source-clean: reported an error on a clean source", file=sys.stderr)
            failed += 1
        (root / "src/en/x/index.md").write_text("ok\n$$\x0crac{1}{2}$$\n", encoding="utf-8")
        if not check_sources(root):
            print("[FAIL] selftest source-ff: a form feed was not reported", file=sys.stderr)
            failed += 1
        (root / "src/en/x/index.md").write_text("ok\n$$ a \\;= b $$\n", encoding="utf-8")
        if not check_sources(root):
            print("[FAIL] selftest source-esc: a swallowed \\; was not reported", file=sys.stderr)
            failed += 1
        (root / "src/en/x/index.md").write_text("ok\n$$ a \\\\;= b, x\\_1 $$\n", encoding="utf-8")
        if check_sources(root):
            print("[FAIL] selftest source-esc-clean: doubled \\\\; or \\_ was reported", file=sys.stderr)
            failed += 1
        print(f"check-math selftest: {len(CASES)} page cases + 4 source cases, {failed} failed")
        return 1 if failed else 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    book = ROOT / "book"
    if not (book / "en").is_dir():
        print("[FAIL] book/en is not built; run scripts/build.sh first", file=sys.stderr)
        return 1
    errs = run(book)
    if errs:
        for e in errs[:40]:
            print(f"[FAIL] {e}", file=sys.stderr)
        if len(errs) > 40:
            print(f"[FAIL] ... and {len(errs) - 40} more", file=sys.stderr)
        return 1
    if not args.quiet:
        pages = sum(1 for p in book.rglob("index.html") if len(p.relative_to(book).parts) >= 3)
        print(f"math: {pages} pages clean (no tag inside math, no stray \\_, no swallowed escape, no control character)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
