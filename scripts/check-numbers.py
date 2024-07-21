#!/usr/bin/env python3
"""Check every facts/numbers.toml record against the source it names.

  kind = report      -> sha256 and value must be found in ../TinyLLM/<source>
  kind = experiment  -> value must be found in facts/experiments/<source>
  kind = handcalc    -> the same key/value must exist in facts/handcalc.toml
  kind = literature  -> nothing to check here (the citation block is a human check)

Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SIBLING = ROOT.parent / "TinyLLM"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow-missing-sibling", action="store_true",
                    help="skip report verification when ../TinyLLM is not checked out")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    errors: list[str] = []
    numbers_file = ROOT / "facts/numbers.toml"
    numbers = tomllib.loads(numbers_file.read_text(encoding="utf-8")).get("number", []) \
        if numbers_file.exists() else []
    calcs = tomllib.loads((ROOT / "facts/handcalc.toml").read_text(encoding="utf-8")).get("calc", []) \
        if (ROOT / "facts/handcalc.toml").exists() else []
    calc_map = {c.get("key"): str(c.get("value")) for c in calcs}

    have_sibling = SIBLING.is_dir()
    if not have_sibling and not args.allow_missing_sibling:
        print("[FAIL] ../TinyLLM is not checked out; pass --allow-missing-sibling to skip report checks",
              file=sys.stderr)
        return 1

    checked = 0
    for rec in numbers:
        key, value, kind = rec.get("key"), rec.get("value"), rec.get("kind")
        if not key or value is None or kind not in ("report", "experiment", "handcalc", "literature"):
            errors.append(f"numbers.toml: record {key!r} needs key, value and a valid kind")
            continue
        value = str(value)
        if kind == "report":
            if not have_sibling:
                continue
            source = rec.get("source")
            if not source:
                errors.append(f"{key}: report record needs a source")
                continue
            path = SIBLING / source
            if not path.exists():
                errors.append(f"{key}: source {source} does not exist in ../TinyLLM")
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if rec.get("sha256") != digest:
                errors.append(f"{key}: sha256 mismatch for {source} (recorded {rec.get('sha256')}, now {digest})")
            if value not in path.read_text(encoding="utf-8"):
                errors.append(f"{key}: value {value} not found in {source}")
            checked += 1
        elif kind == "experiment":
            source = rec.get("source", "")
            path = ROOT / "facts" / "experiments" / Path(source).name
            if not path.exists():
                errors.append(f"{key}: experiment source facts/experiments/{Path(source).name} does not exist")
                continue
            if value not in path.read_text(encoding="utf-8"):
                errors.append(f"{key}: value {value} not found in facts/experiments/{path.name}")
            checked += 1
        elif kind == "handcalc":
            if calc_map.get(key) != value:
                errors.append(f"{key}: handcalc record must match facts/handcalc.toml ({calc_map.get(key)!r} != {value!r})")
            checked += 1
        else:  # literature
            if not rec.get("source"):
                errors.append(f"{key}: literature record needs a source (the paper)")
            checked += 1

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    if not args.quiet:
        note = "" if have_sibling else " (no ../TinyLLM: report sources not re-hashed)"
        print(f"numbers: {len(numbers)} record(s), {len(calcs)} hand calc(s), {checked} checked{note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
