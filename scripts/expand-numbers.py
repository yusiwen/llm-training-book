#!/usr/bin/env python3
"""Expand {{num:key}} markers from facts/ into a staging copy of each source tree.

The sources keep the markers (so the two editions carry the identical marker and a number
can never differ between them); mdBook sees the expanded copy. `--check` resolves every
marker without writing anything, which is what verify.sh runs before the build.
Standard library only.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKER_RE = re.compile(r"\{\{num:([A-Za-z0-9_.\-]+)\}\}")


def load_values() -> tuple[dict[str, str], list[str]]:
    values: dict[str, str] = {}
    errors: list[str] = []
    for path, table in ((ROOT / "facts/numbers.toml", "number"), (ROOT / "facts/handcalc.toml", "calc")):
        if not path.exists():
            continue
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        for record in data.get(table, []):
            key = record.get("key")
            value = record.get("value")
            if not key or value is None:
                errors.append(f"{path.relative_to(ROOT)}: a {table} record is missing key or value")
                continue
            if key in values and values[key] != str(value):
                errors.append(f"{path.relative_to(ROOT)}: key {key} defined twice with different values")
            values[key] = str(value)
    return values, errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    values, errors = load_values()
    used = 0
    if not args.check:
        shutil.rmtree(ROOT / "tmp/src-en", ignore_errors=True)
        shutil.rmtree(ROOT / "tmp/src-zh", ignore_errors=True)

    for lang in ("en", "zh"):
        src = ROOT / "src" / lang
        if not src.is_dir():
            continue
        for path in sorted(src.rglob("*.md")):
            text = path.read_text(encoding="utf-8")
            keys = MARKER_RE.findall(text)
            for key in keys:
                if key not in values:
                    errors.append(f"{path.relative_to(ROOT)}: unknown number key {key!r}")
            used += len(keys)

            def sub(match: re.Match[str]) -> str:
                return values.get(match.group(1), match.group(0))

            expanded = MARKER_RE.sub(sub, text)
            if not args.check:
                dest = ROOT / "tmp" / f"src-{lang}" / path.relative_to(src)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(expanded, encoding="utf-8")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    if not args.quiet:
        print(f"numbers: {used} marker(s) resolved against {len(values)} facts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
