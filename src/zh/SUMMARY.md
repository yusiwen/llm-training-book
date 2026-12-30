# Summary

- [前言](preface/index.md)

# 第零部分 · 开始之前

- [0 · 这本书回答什么](00-what-this-book-answers/index.md)
- [1 · 模型只猜下一个词元](01-the-model-guesses-the-next-token/index.md)
- [2 · 文本变成数字](02-text-becomes-numbers/index.md)

# 第一部分 · 从一次猜测到一个数

- [3 · 一张概率表](03-a-probability-table/index.md)
- [4 · 交叉熵](04-cross-entropy/index.md)
- [5 · 损失里没有“听话”这一项](05-the-loss-has-no-term-for-obeying/index.md)
- [6 · 损失、困惑度与 bpb](06-loss-ppl-bpb/index.md)

# 第二部分 · 训练就是拧旋钮

- [7 · 260K 个参数是什么](07-what-260k-parameters-are/index.md)
- [8 · 梯度下降](08-gradient-descent/index.md)
- [9 · 一次训练步](09-one-training-step/index.md)
- [10 · 学习率与一次扫参](10-learning-rate-and-a-sweep/index.md)
- [11 · 过拟合与 dropout](11-overfitting-and-dropout/index.md)

# 第三部分 · 数据是另一半

- [12 · 语料与它的模板](12-the-corpus-and-its-templates/index.md)
- [13 · 切分与只考一次的测试](13-splits-and-the-one-shot-test/index.md)
- [14 · 从 .txt 到 .bin](14-from-txt-to-bin/index.md)
- [15 · 可复现性与闸门](15-reproducibility-and-the-gate/index.md)

# 第四部分 · 模型内部

- [16 · 注意力与因果掩码](16-attention-and-the-causal-mask/index.md)
- [17 · RoPE：相对位置](17-rope-relative-position/index.md)
- [18 · 残差、RMSNorm、SwiGLU、GQA](18-residual-rmsnorm-swiglu-gqa/index.md)
- [19 · 参数账本](19-the-parameter-ledger/index.md)

# 第五部分 · 同一个模型、不同尺寸与设备

- [20 · 越大就越好吗？](20-does-bigger-always-win/index.md)
- [21 · 同一实验，三块 GPU](21-the-same-experiment-on-three-gpus/index.md)
- [22 · 吞吐与编译](22-throughput-and-compile/index.md)
- [23 · 采样：温度与 top-p](23-sampling-temperature-top-p/index.md)
- [24 · 记忆还是泛化](24-memorization-or-generalization/index.md)

# 第六部分 · 后训练（一）：SFT

- [25 · 基础模型为什么不能聊天](25-why-a-base-model-cannot-chat/index.md)
- [26 · 对话是一种格式](26-a-dialogue-is-a-format/index.md)
- [27 · SFT 数据从哪里来](27-where-sft-data-comes-from/index.md)
- [28 · SFT 目标：同一个损失，另一个窗口](28-sft-objective-same-loss-other-window/index.md)
- [29 · 一次真实的 SFT 跑起来是什么样](29-what-a-real-sft-run-shows/index.md)
- [30 · LoRA 什么时候够用](30-when-lora-is-enough/index.md)
- [31 · SFT 之后怎么评估](31-evaluating-after-sft/index.md)

# 第七部分 · 后训练（二）：偏好与强化学习

- [32 · 奖励模型](32-the-reward-model/index.md)
- [33 · PPO 与 KL 缰绳](33-ppo-and-the-kl-leash/index.md)
- [34 · DPO：不用奖励模型的偏好学习](34-dpo/index.md)
- [35 · GRPO 与可验证的奖励](35-grpo-and-verifiable-rewards/index.md)
- [36 · 后训练地图](36-the-post-training-map/index.md)
- [37 · 失败模式与安全](37-failure-modes-and-safety/index.md)
- [38 · TinyLLM 第二阶段：造了什么，量到了什么](38-tinyllm-phase-2-route/index.md)
- [39 · TinyLLM 第三阶段：偏好与强化学习——造了什么，量到了什么](39-tinyllm-phase-3/index.md)
- [40 · 后训练流水线：从数据到产物](40-post-training-pipeline/index.md)

# 附录

- [附录 A · 术语表](appendix/a-glossary/index.md)
- [附录 B · 公式表](appendix/b-formula-sheet/index.md)
- [附录 C · 命令索引](appendix/c-command-index/index.md)
- [附录 D · 数据来源](appendix/d-provenance/index.md)
- [附录 E · 二十条常见误解](appendix/e-misreadings/index.md)
- [附录 F · 数据与许可](appendix/f-data-and-licence/index.md)
- [附录 G · ROUTE 台账](appendix/g-route-ledger/index.md)
- [附录 H · 图示索引](appendix/h-figure-index/index.md)
- [附录 I · 训练数据的样子](appendix/i-data-shapes/index.md)
