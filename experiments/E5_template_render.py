#!/usr/bin/env python3
"""E5 — render a two-turn chat template with tok2048 (for chapter 26).

A dialogue only reaches a language model as a byte string. The format a project chooses
decides which tokens the model actually sees; this script renders one minimal template and
prints the ids, so the reader can see the price of not reserving role tokens:

    <s> User: Hi! </s> <s> Assistant: Hello! </s>

tok2048 has a 2048-piece vocabulary trained on TinyStories; its only special ids are
`unk=0`, `bos=1`, `eos=2`. There is no `User` token and no `Assistant` token: each role
word is spelled out by ordinary pieces (`▁`, `U`, `s`, `er`, `:` for "User:"), so the role
markers cost five tokens each and half of the rendered sequence.

Run with a python that has sentencepiece (the TinyLLM venv works):

    ../TinyLLM/.venv/bin/python experiments/E5_template_render.py
    ../TinyLLM/.venv/bin/python experiments/E5_template_render.py --model /path/to/tok2048.model

Standard library plus sentencepiece; no TinyLLM weight is touched and nothing trains.
"""

from __future__ import annotations

import argparse
import os
import sys

TURNS = (("User", "Hi!"), ("Assistant", "Hello!"))
BOS_ID, EOS_ID = 1, 2

# What the render came out as when this experiment was written (recorded in
# facts/handcalc.toml: chat.render.tokens, chat.role.user.pieces, ...).
EXPECTED_IDS = [
    1, 1975, 2033, 1984, 285, 2030, 309, 1983, 2008, 2,
    1, 388, 561, 651, 714, 2030, 316, 296, 1979, 2008, 2,
]


def find_model(explicit: str | None) -> str | None:
    cand = [explicit, os.environ.get("TOK2048_MODEL")]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cand.append(os.path.join(root, "..", "TinyLLM", "data", "tok2048.model"))
    for c in cand:
        if c and os.path.exists(c):
            return os.path.abspath(c)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=None, help="path to data/tok2048.model")
    args = ap.parse_args()

    try:
        import sentencepiece as spm
    except ImportError:
        print("E5: sentencepiece is not importable by this python; "
              "run with the TinyLLM venv (e.g. ../TinyLLM/.venv/bin/python).")
        return 2

    path = find_model(args.model)
    if path is None:
        print("E5: data/tok2048.model not found; pass --model or set TOK2048_MODEL.")
        return 2

    sp = spm.SentencePieceProcessor(model_file=path)
    print(f"model: {os.path.basename(path)} (vocab {sp.get_piece_size()}, "
          f"unk {sp.unk_id()}, bos {sp.bos_id()}, eos {sp.eos_id()})")

    ids: list[int] = []
    for role, text in TURNS:
        turn = sp.encode(f"{role}: {text}", out_type=int)
        ids += [BOS_ID, *turn, EOS_ID]
        pieces = [sp.id_to_piece(i) for i in turn]
        role_ids = sp.encode(f"{role}:", out_type=int)
        print(f"\n{role}: {text!r}")
        print("  ids: " + " ".join(str(i) for i in [BOS_ID, *turn, EOS_ID]))
        print("  pieces: " + " | ".join([f"<s>", *pieces, "</s>"]))
        print(f"  role marker {role + ':':<12} {len(role_ids)} of the turn's {len(turn)} pieces")

    print("\nfull render ids: " + " ".join(str(i) for i in ids))
    role_pieces = len(sp.encode("User:", out_type=int)) + len(sp.encode("Assistant:", out_type=int))
    share = 100.0 * role_pieces / len(ids)
    print(f"tokens: {len(ids)} total, {role_pieces} of them the two role markers "
          f"({share:.1f} percent); bos={BOS_ID}, eos={EOS_ID}")

    assert ids == EXPECTED_IDS, ids
    assert len(ids) == 21 and role_pieces == 10
    print("matches facts/handcalc.toml: 21 tokens, 5 pieces per role marker, bos 1, eos 2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
