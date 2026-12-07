# 02-1 · one sentence cut three ways

Measurement page for chapter 2 and figure 2-1.

- Tokenizers: `data/tok512.model` (era B retrain, 512 slots, no byte fallback) and
  `data/tok2048.model` (2048 slots, 256 byte pieces + merges)
- Sentence: `Lily found a shiny red robot under the big tree.` (48 characters, 48 bytes)

Command, in the TinyLLM checkout, once per tokenizer:

```
.venv/bin/python -c "from tinyllm.tokenizer import Tokenizer; t=Tokenizer.load('data/tok2048.model'); ids=t.encode('Lily found a shiny red robot under the big tree.'); print(len(ids), [t.id_to_piece(i) for i in ids])"
```

Results:

| cut | pieces | first pieces |
|---|---|---|
| characters | 48 | `L`,`i`,`l`,`y`,… |
| tok512 | 16 | `▁Lily ▁found ▁a ▁sh in y ▁red ▁ro b ot ▁u nder ▁the ▁big ▁tree .` |
| tok2048 | 13 | `▁Lily ▁found ▁a ▁shiny ▁red ▁ro b ot ▁under ▁the ▁big ▁tree .` |

Byte fallback check on `café naïve`:

| tokenizer | `<unk>` count |
|---|---|
| tok512 | 2 |
| tok2048 | 0 |

Numbers printed on figure 2-1: 48, 16, 13 (from this page) and the validation-split
ratios 0.356228 / 0.271892 (from `docs/data-migration.md`).
