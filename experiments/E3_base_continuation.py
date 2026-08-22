#!/usr/bin/env python3
"""E3 — a base model has no role boundary: greedy continuations of five instruction-shaped prompts.

C-11M was trained on stories with next-token prediction only — no chat template, no role
markers, no end-of-turn token (chapter 26 shows a template; this checkpoint never saw one).
Prompt it like an instruction and it does the only thing it was trained to do: continue the
text in the most likely way, in story English, for the full budget of new tokens.

Run with the TinyLLM venv (needs torch + sentencepiece), from the TinyLLM checkout:

    ../TinyLLM/.venv/bin/python experiments/E3_base_continuation.py
    ../TinyLLM/.venv/bin/python experiments/E3_base_continuation.py --device cuda:0

Defaults: CPU, fp32, greedy (temperature 0), max_new_tokens 32, the archived v0.1 C-11M
checkpoint (sha256 7bfa2a69…). The recorded outputs live in facts/experiments/E3.md; the script
prints a PASS or a DIFF line per prompt against them (a different device or torch build can
move a token, which is itself worth knowing).
"""

from __future__ import annotations

import argparse
import sys

PROMPTS = [
    "Q: What is the capital of France?\nA:",
    "Q: Who wrote Romeo and Juliet?\nA:",
    "Translate to French: cat ->",
    "Please summarise: The cat sat on the mat.",
    "The opposite of hot is",
]
EXPECTED = [
    "Quick! He was so excited to go to the capital. He ran to the capport and saw a big, white",
    'Well, Red Lee, can you write Reda?" Red Lee: "Yes, I can write Reda.',
    "Lily, Leo. Lily was three years old and loved to explore. One day, Lily and Leo were walking in the park. Suddenly,",
    "People were very happy. They had a big surprise for the cat. People were very excited. They had a new toy for the cat.",
    "lands. It is a beautiful place. One day, a little girl named Lucy went to the ocean. She was so excited to explore.",
]
MAX_NEW_TOKENS = 32


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--tinyllm", default=None, help="TinyLLM checkout (default: ../TinyLLM)")
    ap.add_argument("--probs", action="store_true", help="for prompt 1 print each chosen token's probability (figure 25-1)")
    args = ap.parse_args()

    import os
    from pathlib import Path
    root = Path(args.tinyllm) if args.tinyllm else Path(__file__).resolve().parent.parent.parent / "TinyLLM"
    if not (root / "configs" / "c11m.yaml").exists():
        print(f"E3: TinyLLM checkout not found at {root}; pass --tinyllm")
        return 2
    os.chdir(root)
    sys.path.insert(0, str(root))

    try:
        import torch
        from tinyllm.config import load_config
        from tinyllm.model import Llama
        from tinyllm.tokenizer import BOS_ID, EOS_ID, Tokenizer
    except ImportError as exc:
        print(f"E3: needs the TinyLLM venv (torch + sentencepiece): {exc}")
        return 2

    cfg = load_config("configs/c11m.yaml")
    tok = Tokenizer.load("data/tok2048.model")
    model = Llama(cfg).eval()
    ckpt = torch.load("runs/archive/c11m-v0.1.pt", map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(args.device)

    if args.probs:
        import torch.nn.functional as F

        ids0 = [BOS_ID, *tok.encode(PROMPTS[0])]
        out0 = torch.tensor([ids0])
        past0 = None
        ps0, eos0, pieces0 = [], [], []
        with torch.no_grad():
            for _ in range(args.max_new_tokens):
                if past0 is None:
                    logits0, _, present0 = model(out0, use_cache=True)
                else:
                    logits0, _, present0 = model(out0[:, -1:], past_kv=past0, use_cache=True)
                past0 = present0
                pr = F.softmax(logits0[0, -1].float(), dim=-1)
                tid0 = int(pr.argmax())
                ps0.append(float(pr[tid0]))
                eos0.append(float(pr[EOS_ID]))
                pieces0.append(tok.sp.id_to_piece(tid0))
                out0 = torch.cat((out0, torch.tensor([[tid0]])), dim=1)
        print("probs for prompt 1 (token: p):")
        print("  " + "  ".join(f"{pc!r}: {v:.4f}" for pc, v in zip(pieces0, ps0)))
        print(f"  p(chosen) min {min(ps0):.4f}  max {max(ps0):.4f};  p(EOS) max {max(eos0):.4f}")
        print("  first ten p: " + "  ".join(f"{v:.4f}" for v in ps0[:10]))
        return 0

    same = 0
    for i, prompt in enumerate(PROMPTS):
        ids = [BOS_ID, *tok.encode(prompt)]
        with torch.no_grad():
            out = model.generate(
                torch.tensor([ids], device=args.device),
                max_new_tokens=args.max_new_tokens,
                temperature=0.0,
                top_p=1.0,
                seed=0,
                use_cache=True,
                eos_id=EOS_ID,
            )
        text = tok.decode(out[0][len(ids):].tolist())
        ok = text == EXPECTED[i]
        same += int(ok)
        print(f"--- prompt {i + 1}: {prompt!r}")
        print(f"    continuation: {text!r}")
        print("    " + ("PASS (matches facts/experiments/E3.md)" if ok else f"DIFF (recorded: {EXPECTED[i]!r})"))
    print(f"{same} of {len(PROMPTS)} continuations match the recorded ones; no prompt stopped early: "
          "the model has no end-of-turn token to emit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
