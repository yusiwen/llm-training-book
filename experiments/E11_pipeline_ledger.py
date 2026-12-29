#!/usr/bin/env python3
"""E11 — the post-training pipeline ledger: data streams, selected arms, products.

Standard-library arithmetic over the counts recorded in TinyLLM's data/manifest.json and
in the Phase 2/3/4 reports collected in facts/experiments/E11.md. It trains nothing and
reads no weights.
"""

from __future__ import annotations


def main() -> int:
    fams, train_per, dev_per, held_per = 4, 1200, 100, 200
    train, dev, held = fams * train_per, fams * dev_per, fams * held_per
    assert (train, dev, held) == (4800, 400, 800)
    print("Post-training pipeline ledger")
    print(f"rlvr: {fams} families x {train_per:,} = {train:,} train; "
          f"x {dev_per} = {dev:,} dev; x {held_per} = {held:,} held-out")
    print("rlvr sources: sft_train_100k -> train, sft_dev_100k -> dev, "
          "sft_heldout_100k -> held-out (reserved rows 5,000-9,999)")
    print("sft: 20,000 and 100,000 train pairs; 4,812 held-out pairs from reserved rows")
    print("pref: 20,000 -> 50,000 train pairs; dev 1,000; held-out 2,000")
    print("one S2 -> RM 0.9840 | DPO 0.9850 | GRPO +0.305 +0.650 +0.555 +0.000 | "
          "PPO L2 0.3138 vs 0.2988 | LoRA 1.0561")
    adapter = 605523
    print(f"products: RM ckpt (scorer), DPO/GRPO/PPO ckpt (full policy), PPO value_head, "
          f"LoRA adapter {adapter:,} bytes = {adapter / 1048576:.2f} MiB")
    print("checks: 4*1200=4800, 4*100=400, 4*200=800; adapter 0.58 MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
