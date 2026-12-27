#!/usr/bin/env python3
"""E9 — the Phase 3 post-training results: RM, DPO, GRPO and PPO.

Standard-library arithmetic over the selected-arm numbers recorded in the TinyLLM Phase 3
reports and collected in facts/experiments/E9.md. It trains nothing and reads no weights.
"""

from __future__ import annotations


def main() -> int:
    rm_acc, rm_bar = 0.9840, 0.9735
    print("Phase 3 selected-arm checks")
    print(f"RM: held-out {rm_acc:.4f} vs bar {rm_bar:.4f} -> margin {rm_acc - rm_bar:+.4f} (met)")
    print("RM retention: pair 0.956691, bpb 0.402258, checklist 12/12, "
          "length 1.0417x / 0.9718x (met)")
    print("DPO: implicit 0.9850, pair 0.9684, bpb 0.405064, checklist 12/12 (met)")
    deltas = [0.990 - 0.685, 0.955 - 0.305, 0.760 - 0.205, 0.000 - 0.000]
    improved = sum(1 for d in deltas if d >= 0.10)
    print(f"GRPO: families improved {improved}; deltas "
          + " ".join(f"{d:+.3f}" for d in deltas)
          + "; pair 0.9707, bpb 0.405310 (met)")
    print(f"PPO K4: hard stop step 149; sft loss 8.1299 = {8.1299 / 1.041977:.1f}x limit; "
          "checklist 0/12")
    print(f"L2: held-out RLVR 0.3138 vs S2 0.2988 -> {0.3138 - 0.2988:+.4f}; "
          "retention loss 0.960119, bpb 0.400589, checklist 12/12")
    l2_deltas = [0.900 - 0.685, 0.130 - 0.305, 0.225 - 0.205, 0.000 - 0.000]
    print("L2 families: subject {:+.4f}, two_subjects {:+.4f}, target_word {:+.4f}, "
          "three_sentences {:+.4f}".format(*l2_deltas))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
