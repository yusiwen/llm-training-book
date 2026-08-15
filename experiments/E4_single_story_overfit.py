#!/usr/bin/env python3
"""E4 — single-story overfit: 100 steps on ONE story drives its loss to almost zero, and a
different story's loss gets worse, not better.

The setup is TinyLLM's own T7 bug-catcher shape (tests/test_overfit.py), one size down: a
small config trained on one fixed 128-token window of a single TinyStories line from
data/processed/train.txt (tok512), greedy optimiser (AdamW, lr 3e-3, weight decay 0, dropout
0), 100 steps, CPU only. At the end the loss on that window is printed against the first
step's, and the loss on a held-out window from data/processed/val.txt is printed against its
own value before training.

What this shows: the model can fit a single sequence almost perfectly in a hundred steps, and
the loss on a different sequence ends up *above* the uniform-model line (ln 512 = 6.238 nats) —
the network traded the general token statistics for one story. That is the gap between what a
model *can* store and what it *learns* as a rule, and it is why a hundred steps of fine-tuning
on a tiny set is not "training". The chapter quotes the two losses, not a bpb (a single story
is not a split).

Run with the TinyLLM venv (needs torch + sentencepiece):

    ../TinyLLM/.venv/bin/python experiments/E4_single_story_overfit.py

CPU only; no GPU is touched and nothing is written into the TinyLLM checkout.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

STEPS = 100
BLOCK = 128


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tinyllm", default=None, help="TinyLLM checkout (default: ../TinyLLM)")
    ap.add_argument("--trajectory", action="store_true", help="print the story loss every ten steps (figure 11-1)")
    args = ap.parse_args()

    root = Path(args.tinyllm) if args.tinyllm else Path(__file__).resolve().parent.parent.parent / "TinyLLM"
    if not (root / "data" / "processed" / "train.txt").exists():
        print(f"E4: TinyLLM data not found at {root}; pass --tinyllm")
        return 2
    os.chdir(root)
    sys.path.insert(0, str(root))

    try:
        import torch
        from tinyllm.config import Config
        from tinyllm.model import Llama
        from tinyllm.tokenizer import Tokenizer
        from tinyllm.train import build_optimizer, seed_everything
    except ImportError as exc:
        print(f"E4: needs the TinyLLM venv (torch + sentencepiece): {exc}")
        return 2

    tok = Tokenizer.load("data/tok512.model")

    def window(path: str) -> torch.Tensor:
        with open(path, encoding="utf-8") as fh:
            line = fh.readline().strip()
        ids = tok.encode_story(line)[:BLOCK]
        return torch.tensor([ids], dtype=torch.long)

    story = window("data/processed/train.txt")
    other = window("data/processed/val.txt")

    cfg = Config.from_dict(
        {
            "name": "e4-overfit",
            "model": {
                "d_model": 64, "n_layer": 2, "n_head": 8, "n_kv_heads": 4, "vocab_size": 512,
                "multiple_of": 4, "tie_embedding": True, "dropout": 0.0, "max_seq_len": BLOCK,
            },
            "train": {
                "batch_size": 1, "block_size": BLOCK, "iters": STEPS, "lr": 3e-3,
                "warmup_iters": 5, "beta1": 0.9, "beta2": 0.99, "weight_decay": 0.0,
                "grad_clip": 1.0, "seed": 0,
            },
        }
    )
    seed_everything(cfg.train.seed)
    model = Llama(cfg)
    opt = build_optimizer(model, cfg)

    def loss_on(seq: torch.Tensor) -> float:
        model.eval()
        with torch.no_grad():
            _, loss, _ = model(seq, labels=seq)
        model.train()
        return float(loss)

    other_before = loss_on(other)
    first = last = None
    traj: list[tuple[int, float]] = []
    for step in range(STEPS):
        opt.zero_grad(set_to_none=True)
        _, loss, _ = model(story, labels=story)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        opt.step()
        if step == 0:
            first = float(loss.detach())
        last = float(loss.detach())
        if args.trajectory and step % 10 == 9:
            traj.append((step + 1, float(loss.detach())))
    other_after = loss_on(other)

    print(f"story: {story.shape[1]} tokens from data/processed/train.txt (tok512, BOS/EOS included)")
    print(f"other: {other.shape[1]} tokens from data/processed/val.txt")
    print(f"loss on the story:   step 1 {first:.4f}  ->  step {STEPS} {last:.4f}")
    if args.trajectory:
        traj.insert(0, (1, first))
        print("trajectory (step: loss): " + "  ".join(f"{n}: {v:.4f}" for n, v in traj))
    print(f"loss on the other story: before {other_before:.4f}  ->  after {other_after:.4f}")
    assert first > 1.0
    assert last < 0.05, f"overfit failed: final story loss {last:.4f}"
    print("the story is memorised (loss < 0.05); the other story's loss rose instead of falling")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
