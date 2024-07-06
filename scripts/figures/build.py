#!/usr/bin/env python3
"""Render every figure pair: master + labels -> figures/NN-k-slug.{en,zh}.svg.

Masters come from two places:
  figures/masters/NN-k-slug.svg    hand-authored geometry with {{slot}} placeholders
  scripts/figures/fig_NN_k.py      generated geometry; module function `master() -> str`

Labels come from figures/labels/NN-k-slug.toml:  slot = { en = "...", zh = "..." }

The rendered files ARE committed (they are what the chapters include) and nobody edits
them by hand: `--check` re-renders into memory and fails on any byte difference.
Standard library only.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
MASTERS = ROOT / "figures" / "masters"
LABELS = ROOT / "figures" / "labels"
FIGURES = ROOT / "figures"
GEN_DIR = Path(__file__).resolve().parent

SLOT_RE = re.compile(r"\{\{([a-z0-9_]+)\}\}")


def load_label_table(base: str) -> tuple[dict[str, dict[str, str]] | None, list[str]]:
    path = LABELS / f"{base}.toml"
    errors: list[str] = []
    if not path.exists():
        return None, [f"{path.relative_to(ROOT)}: missing label table for {base}"]
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    labels: dict[str, dict[str, str]] = {}
    for slot, value in data.items():
        if slot in ("figure", "id", "note"):
            continue
        if not isinstance(value, dict) or set(value) < {"en", "zh"}:
            errors.append(f"{path.relative_to(ROOT)}: slot {slot!r} needs both en and zh")
            continue
        for lang in ("en", "zh"):
            if not str(value.get(lang, "")).strip():
                errors.append(f"{path.relative_to(ROOT)}: slot {slot!r} has an empty {lang}")
        labels[slot] = {"en": str(value.get("en", "")), "zh": str(value.get("zh", ""))}
    return labels, errors


def collect_masters() -> tuple[dict[str, str], list[str]]:
    masters: dict[str, str] = {}
    errors: list[str] = []
    if MASTERS.is_dir():
        for path in sorted(MASTERS.glob("*.svg")):
            masters[path.stem] = path.read_text(encoding="utf-8")
    for path in sorted(GEN_DIR.glob("fig_*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            text = module.master()
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            errors.append(f"scripts/figures/{path.name}: {type(exc).__name__}: {exc}")
            continue
        if not isinstance(text, str) or "<svg" not in text:
            errors.append(f"scripts/figures/{path.name}: master() did not return an SVG string")
            continue
        base = getattr(module, "BASE", path.stem.removeprefix("fig_").replace("_", "-"))
        masters[base] = text
    return masters, errors


def xml_escape(value: str) -> str:
    """Label values are words, not markup: escape them so `<unk>` stays text."""
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render(master: str, labels: dict[str, dict[str, str]]) -> dict[str, str]:
    return {
        lang: SLOT_RE.sub(lambda m: xml_escape(labels[m.group(1)][lang]), master)
        for lang in ("en", "zh")
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="render in memory and diff against the files on disk")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    masters, errors = collect_masters()
    written = 0
    for base, master in sorted(masters.items()):
        labels, errs = load_label_table(base)
        errors.extend(errs)
        if labels is None:
            continue
        used = set(SLOT_RE.findall(master))
        missing = sorted(used - set(labels))
        unused = sorted(set(labels) - used)
        if missing:
            errors.append(f"{base}: slots without labels: {', '.join(missing)}")
        if unused:
            errors.append(f"{base}: labels never used by the master: {', '.join(unused)}")
        if missing:
            continue
        for lang, text in render(master, labels).items():
            dest = FIGURES / f"{base}.{lang}.svg"
            if args.check:
                current = dest.read_text(encoding="utf-8") if dest.exists() else None
                if current != text:
                    errors.append(f"figures/{base}.{lang}.svg: out of date (run scripts/figures/build.py)")
            else:
                dest.write_text(text, encoding="utf-8")
                written += 1

    # rendered files without a master are stale build output
    if FIGURES.is_dir():
        for svg in sorted(FIGURES.glob("*.svg")):
            base = re.sub(r"\.(en|zh)\.svg$", "", svg.name)
            if base not in masters:
                errors.append(f"figures/{svg.name}: rendered file without a master or generator")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    if not args.quiet:
        print(f"figures: {len(masters)} masters, {'checked' if args.check else str(written) + ' files written'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
