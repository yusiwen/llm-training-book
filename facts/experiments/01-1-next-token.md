# 01-1 · the next-token distribution after `Once upon a time`

Measurement page for chapter 1 and figure 1-1. Two steps of the loop, read off the C-11M
checkpoint on the GB10.

- Model: C-11M (`configs/c11m.yaml`), checkpoint `runs/archive/c11m-v0.1.pt`
  sha256 `7bfa2a69157d5c32e665c25d48df6e19c1063135464bcd334969a62d1fdc7987`
- Tokenizer: `tok2048`; prompt ids `[1, 432, 440, 261, 403]` (BOS + `Once upon a time`)
- Device: NVIDIA GB10; torch 2.15.0+cu132 in the TinyLLM venv

Command (in the TinyLLM checkout):

```
.venv/bin/python -c "import torch; ..."   # loads configs/c11m.yaml + the ckpt, softmax of the last logits row,
                                          # then appends the argmax token and repeats once
```

Step 1 — after `Once upon a time`:

| rank | token | probability |
|---|---|---|
| 1 | `,` | 0.94 (0.93950) |
| 2 | ` there` | 0.06 (0.05852) |
| 3 | ` in` | 0.001 (0.00141) |
| 4 | ` a` | 0.0003 (0.00028) |
| 5 | ` two` | 0.00004 |

Step 2 — after `Once upon a time,` (the comma appended, fed back):

| rank | token | probability |
|---|---|---|
| 1 | ` there` | 0.73 (0.7316) |
| 2 | ` in` | 0.23 (0.2335) |
| 3 | ` a` | 0.03 (0.0322) |
| 4 | ` two` | 0.001 (0.0009) |
| 5 | ` on` | 0.0004 |

The numbers printed on figure 1-1 are the rounded values in the "probability" column:
0.94, 0.06, 0.73, 0.23, 0.03.
