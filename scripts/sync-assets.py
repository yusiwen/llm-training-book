#!/usr/bin/env python3
"""Write the landing page that sits above the two editions (book/index.html).

It is the only asset the build generates besides the books themselves: a tiny page that
picks a language, states the titles and points at the licences. Standard library only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOOK = ROOT / "book"

PAGE = """<!DOCTYPE html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Learning LLM Training the Hard Way · 从零训练一个小语言模型</title>
<style>
  body {{ font-family: system-ui, -apple-system, "Segoe UI", "Noto Sans CJK SC", sans-serif;
         max-width: 46rem; margin: 0 auto; padding: 3rem 1.25rem 4rem; line-height: 1.7; }}
  h1 {{ font-size: 1.8rem; margin: 0 0 .25rem; }}
  .sub {{ color: #666; margin: 0 0 2rem; }}
  ul.editions {{ list-style: none; padding: 0; font-size: 1.15rem; }}
  ul.editions li {{ margin: .4rem 0; }}
  footer {{ margin-top: 3rem; padding-top: 1.25rem; border-top: 1px solid #ddd;
           font-size: .875rem; color: #555; }}
</style>
<body>
<h1>Learning LLM Training the Hard Way</h1>
<p class="sub">Training a Small Language Model from Scratch in Python<br>
<em>从零训练一个小语言模型：损失、数据与后训练</em></p>

<p>A beginner-first book about how a language model is trained — the loss, the data, the
optimiser, and what post-training changes — using a 260K–11M-parameter model trained from
scratch in Python as the one running example.</p>

<ul class="editions">
  <li><a href="en/">English edition</a></li>
  <li><a href="zh/">中文版</a></li>
</ul>

<footer>
<p>Every number is expanded from <code>facts/</code> and checked against the report that
produced it; both editions are built from one source of truth.</p>
<p>Prose CC BY-NC-SA 4.0 · code Apache-2.0 · dataset CDLA-Sharing-1.0 (Appendix F).</p>
</footer>
</body>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    BOOK.mkdir(parents=True, exist_ok=True)
    (BOOK / "index.html").write_text(PAGE, encoding="utf-8")
    if not args.quiet:
        print("landing page: book/index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
