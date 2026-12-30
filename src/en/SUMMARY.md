# Summary

- [Preface](preface/index.md)

# Part 0 · Before we start

- [0 · What this book answers](00-what-this-book-answers/index.md)
- [1 · The model guesses the next token](01-the-model-guesses-the-next-token/index.md)
- [2 · Text becomes numbers](02-text-becomes-numbers/index.md)

# Part I · From one guess to one number

- [3 · A probability table](03-a-probability-table/index.md)
- [4 · Cross-entropy](04-cross-entropy/index.md)
- [5 · The loss has no term for obeying](05-the-loss-has-no-term-for-obeying/index.md)
- [6 · Loss, ppl, bpb](06-loss-ppl-bpb/index.md)

# Part II · Training is turning knobs

- [7 · What 260K parameters are](07-what-260k-parameters-are/index.md)
- [8 · Gradient descent](08-gradient-descent/index.md)
- [9 · One training step](09-one-training-step/index.md)
- [10 · Learning rate and a sweep](10-learning-rate-and-a-sweep/index.md)
- [11 · Overfitting and dropout](11-overfitting-and-dropout/index.md)

# Part III · Data is the other half

- [12 · The corpus and its templates](12-the-corpus-and-its-templates/index.md)
- [13 · Splits and the one-shot test](13-splits-and-the-one-shot-test/index.md)
- [14 · From .txt to .bin](14-from-txt-to-bin/index.md)
- [15 · Reproducibility and the gate](15-reproducibility-and-the-gate/index.md)

# Part IV · Inside the model

- [16 · Attention and the causal mask](16-attention-and-the-causal-mask/index.md)
- [17 · RoPE: relative position](17-rope-relative-position/index.md)
- [18 · Residual, RMSNorm, SwiGLU, GQA](18-residual-rmsnorm-swiglu-gqa/index.md)
- [19 · The parameter ledger](19-the-parameter-ledger/index.md)

# Part V · Same model, different sizes and devices

- [20 · Does bigger always win?](20-does-bigger-always-win/index.md)
- [21 · The same experiment on three GPUs](21-the-same-experiment-on-three-gpus/index.md)
- [22 · Throughput and compile](22-throughput-and-compile/index.md)
- [23 · Sampling: temperature, top-p](23-sampling-temperature-top-p/index.md)
- [24 · Memorization or generalization](24-memorization-or-generalization/index.md)

# Part VI · Post-training I: SFT

- [25 · Why a base model cannot chat](25-why-a-base-model-cannot-chat/index.md)
- [26 · A dialogue is a format](26-a-dialogue-is-a-format/index.md)
- [27 · Where SFT data comes from](27-where-sft-data-comes-from/index.md)
- [28 · SFT objective: same loss, other window](28-sft-objective-same-loss-other-window/index.md)
- [29 · What a real SFT run shows](29-what-a-real-sft-run-shows/index.md)
- [30 · When LoRA is enough](30-when-lora-is-enough/index.md)
- [31 · Evaluating after SFT](31-evaluating-after-sft/index.md)

# Part VII · Post-training II: preference and RL

- [32 · The reward model](32-the-reward-model/index.md)
- [33 · PPO and the KL leash](33-ppo-and-the-kl-leash/index.md)
- [34 · DPO](34-dpo/index.md)
- [35 · GRPO and verifiable rewards](35-grpo-and-verifiable-rewards/index.md)
- [36 · The post-training map](36-the-post-training-map/index.md)
- [37 · Failure modes and safety](37-failure-modes-and-safety/index.md)
- [38 · TinyLLM Phase 2: what was built and measured](38-tinyllm-phase-2-route/index.md)
- [39 · TinyLLM Phase 3: preference and RL — what was built and measured](39-tinyllm-phase-3/index.md)
- [40 · The post-training pipeline: from data to products](40-post-training-pipeline/index.md)

# Appendices

- [Appendix A · Glossary](appendix/a-glossary/index.md)
- [Appendix B · Formula sheet](appendix/b-formula-sheet/index.md)
- [Appendix C · Command index](appendix/c-command-index/index.md)
- [Appendix D · Provenance](appendix/d-provenance/index.md)
- [Appendix E · Twenty common misreadings](appendix/e-misreadings/index.md)
- [Appendix F · Data and licence](appendix/f-data-and-licence/index.md)
- [Appendix G · ROUTE ledger](appendix/g-route-ledger/index.md)
- [Appendix H · Index of figures](appendix/h-figure-index/index.md)
- [Appendix I · The shape of the training data](appendix/i-data-shapes/index.md)
