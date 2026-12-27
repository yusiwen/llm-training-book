#!/usr/bin/env python3
"""E10 — the rank-8 attention LoRA run on C-11M against the full fine-tune.

Standard-library arithmetic over the numbers recorded in TinyLLM's
reports/2026-12-23-sft-c11m-100k.md and reports/2026-12-27-sft-c11m-100k-lora.md,
collected in facts/experiments/E10.md. Trains nothing and reads no weights.
"""

from __future__ import annotations


def main() -> int:
    base, full, lora = 1.246891, 1.0523, 1.0561
    bar = 1.1496
    full_red = (base - full) / base * 100
    lora_red = (base - lora) / base * 100
    recovered = (base - lora) / (base - full) * 100
    trainable, total = 147456, 11408256
    print("LoRA rank-8 attention ledger checks")
    print(f"trainable {trainable:,} / base {total:,} = {trainable / total * 100:.2f}%")
    print(f"base {base:.6f} -> full FT {full:.4f} ({full_red:.1f}% reduction)")
    print(f"LoRA {lora:.4f} ({lora_red:.1f}% reduction); bar <= {bar:.4f} "
          f"-> margin {bar - lora:+.4f} (met)")
    print(f"share of full-FT reduction recovered: {recovered:.1f}%")
    print("checklist 12/12; val bpb 0.438254 <= 0.440544 (met)")
    print("adapter file 605,523 bytes = 0.58 MB; wall 1519.7 s vs full 1431.3 s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
