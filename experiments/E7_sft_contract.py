#!/usr/bin/env python3
"""E7 — the Phase 2 SFT contract: template, mask boundary, manifest counts, the bar.

This experiment reads the Phase 2 artifacts of the companion project (no weights, no
training): the manifest's `sft` block, the checklist config, the SFT reports' checklist
tables, and the `tinyllm.sft` mask rule applied to the chapter-26 dialogue. It fixes the
numbers the data / objective / evaluation chapters print:

  * template v1 and the manifest counts (20k and 100k training pairs, 1,000 dev pairs,
    4,812 held-out pairs from the reserved rows);
  * the mask boundary on "User: Hi! / Assistant: Hello!" (prompt 16, response 5, total 21);
  * the 12-item checklist (4 format, 4 instruction, 4 off-distribution) and its 12/12 pass
    in every SFT report;
  * the 20 % bar target (0.8 x 1.246891 = 0.997513) and each run's reduction.

Run with the TinyLLM venv (it imports `tinyllm.sft`, which needs torch; nothing trains):

    ../TinyLLM/.venv/bin/python experiments/E7_sft_contract.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path


def find_tinyllm() -> Path:
    env = os.environ.get("TINYLLM_ROOT")
    here = Path(__file__).resolve().parent.parent
    cand = [Path(env)] if env else []
    cand.append(here.parent / "TinyLLM")
    for p in cand:
        if (p / "tinyllm" / "sft.py").exists():
            return p
    raise SystemExit("E7: TinyLLM checkout not found next to the book (set TINYLLM_ROOT)")


REPORTS = (
    "2026-12-23-sft-c11m.md",
    "2026-12-23-sft-c11m-lambda01.md",
    "2026-12-23-sft-c11m-100k.md",
    "2026-12-23-sft-d26m-100k-probe.md",
    "2026-12-24-sft-d26m-1b-100k.md",
    "2026-12-24-sft-d26m-2b-100k.md",
)


def checklist_counts(path: Path) -> tuple[int, dict[str, int]]:
    text = path.read_text(encoding="utf-8")
    items = len(re.findall(r"^\s*-\s+id:", text, flags=re.M))
    groups: dict[str, int] = {}
    for g in re.findall(r"^\s*group:\s*([a-z_]+)", text, flags=re.M):
        groups[g] = groups.get(g, 0) + 1
    return items, groups


def report_checklist_pass(path: Path) -> tuple[int, int]:
    rows = 0
    ok = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| ([fio]\d) \| ([a-z_]+) \| (yes|no) \|", line)
        if m:
            rows += 1
            ok += int(m.group(3) == "yes")
    return ok, rows


def main() -> int:
    tiny = find_tinyllm()
    sys.path.insert(0, str(tiny))
    try:
        from tinyllm.sft import TEMPLATE_VERSION, make_example, template_sha256, turn_ids
        from tinyllm.tokenizer import Tokenizer
    except ImportError as exc:  # pragma: no cover - reported for the reader
        print(f"E7: cannot import tinyllm.sft ({exc}); run with ../TinyLLM/.venv/bin/python")
        return 2

    manifest = json.loads((tiny / "data" / "manifest.json").read_text(encoding="utf-8"))
    sft = manifest["sft"]
    train20 = sft["train"]
    var = sft["variants"]["100k"]
    train100 = var["train"]
    dev = var["dev"]
    held = var["heldout"]
    reserved_rows = 5000

    tok = Tokenizer.load(tiny / "data" / "tok2048.model")
    p_ids, r_ids = turn_ids(tok, "Hi!", "Hello!")
    x, labels = make_example(tok, "Hi!", "Hello!", block_size=64)
    in_turn = len(p_ids) + len(r_ids)
    masked_in_turn = int((labels[:in_turn] == -1).sum())
    scored = int((labels != -1).sum())

    items, groups = checklist_counts(tiny / "configs" / "sft-checklist.yaml")
    passes = []
    for name in REPORTS:
        ok, rows = report_checklist_pass(tiny / "reports" / name)
        passes.append((name, ok, rows))

    base, runs = 1.246891, \
        (("R0", 1.063760), ("D1", 1.052300), ("S1", 0.998195), ("S2", 0.947252))
    target = 0.8 * base

    print(f"template v{TEMPLATE_VERSION} sha256: {template_sha256()}")
    print("mask on 'User: Hi!' / 'Assistant: Hello!':")
    print(f"  prompt ids: {len(p_ids)}  response ids: {len(r_ids)}  total: {in_turn}")
    print(f"  labels -1 in the turn: {masked_in_turn} (last prompt label = {labels[len(p_ids)-1]};"
          f" first response label = {labels[len(p_ids)]})")
    print(f"  scored labels over a 64-slot window: {scored}")
    print(f"manifest sft block (template v{TEMPLATE_VERSION}, seed {sft['seed']}):")
    print(f"  train: {train20['pairs']:,} pairs, {train20['scored_tokens']:,} scored tokens")
    print(f"  train[100k]: {train100['pairs']:,} pairs, {train100['scored_tokens']:,} scored tokens")
    print(f"  dev: {dev['pairs']:,} pairs, {dev['scored_tokens']:,} scored tokens")
    print(f"  heldout: {held['pairs']:,} pairs ({held['scored_tokens']:,} scored tokens),"
          f" rows {held['rows'][0]}–{held['rows'][1]-1}")
    print(f"  reserved rows {reserved_rows:,} - {held['pairs']:,} held-out pairs"
          f" = {reserved_rows - held['pairs']} rows dropped for the 512-token window")
    print(f"checklist: {items} items = "
          + " + ".join(f"{groups[g]} {g}" for g in ("format", "instruction", "off_distribution")))
    for name, ok, rows in passes:
        print(f"  {name}: checklist {ok}/{rows}")
    print(f"bar target = 0.8 x {base:.6f} = {target:.6f}")
    for name, loss in runs:
        print(f"  {name}: held-out {loss:.6f} -> reduction {100*(1-loss/base):.1f}% (bar"
              f" {'met' if loss <= target else 'not met'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
