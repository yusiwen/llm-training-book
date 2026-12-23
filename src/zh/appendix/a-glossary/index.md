<!--
status: draft
kind: demo
evidence: standards/glossary.toml
-->

# 附录 A · 术语表

## 问题

这本书里的每个词是什么意思——中文版又管它叫什么？

一本双语书把数字、图和论证放在两个版本里共享，却不共享词。`token` 在一个版本里是词元，在另一个版本里是 `token`。要是每一章各译各的，读者拿图和旁边的段落一对照，就会看见同一个东西有两个名字，也分不清作者是在说两件事还是一件事。附录 A 就是挡住这件事的那张表：`standards/glossary.toml` 里 59 条术语记录，每条记英文术语、中文术语，以及第一次定义它的那一章。这份文件是唯一的源头；这一页就是它渲染出来的样子。

## 先建立直觉

想象一间工坊里有一只抽屉柜，两个人共用：一个用英文记笔记，一个用中文记笔记。每只抽屉只贴一张标签，两种语言都写上，标签从柜子旁边的一张清单里抄。这张清单不是工坊的词典，它是命名约定。需要新抽屉时，就加一行，并记下第一次需要它的那一天。于是两条规则同时成立：一只抽屉不会有两个名字；名字由清单定，不由打开抽屉的人定。

"章"那一列扮演的是"第一次需要它的那一天"。`logits` 的 `first` 是 `3`，因为第 3 章是这个量第一次成为本书拿来算的东西的地方；读者在图上碰到"未归一化分数"而不认得这个词，就能在这里查到它，翻到第 3 章。`RoPE` 的 `first` 是 `17`，中文列写的是"旋转位置编码"——这是这个操作的名字，不是缩写的音译。这样读这张表，它同时是这本书的地图：按部分分组，按章排序，每一组正好顺着它服务的那几章往前走。

这份文件有一点不寻常。它是跟着章节模板一起在 2024-06-29 进来的，那一笔提交同时建了 `templates/chapter-en.md` 和 `templates/chapter-zh.md`，此后它没有再被改过。它出生时的 59 条记录就是下面这 59 行。也就是说，这些名字是在用它们的章节写出来之前就定好的：命名在这里是一份计划，章节后来长进了这些名字里。这也解释了为什么这些行一直伸到种子提交那天还不存在的章节——`LoRA`、奖励模型、最后那一整组，都是先有名、后有章；也没有哪一章需要给种子已经命过名的东西再起第二个名字。

一行是指针，不是定义。它不告诉你 logits 是什么、预热怎么排、`SwiGLU` 怎么念；这些是 `first` 那一列写的那一章的事，这一行存在，是为了让你从手上拿着的那个版本找到那一章。读的时候就这样用它：中文句子里、图里或图注里有一个词你不认得，就在中文版的表里查到它，看旁边的 English，想看图就顺着章号翻过去。这一行之所以短，是因为它的差事是导航；论证在它指着的那一章里。

中文列里坐着两类术语。一类是借词，原样留着：softmax、Transformer、RMSNorm、SwiGLU、AdamW、dropout、LoRA、PPO、DPO、GRPO、RLHF。另一类是描述：`logits` 写成"未归一化分数"（这个向量是什么，而不是英语里有人怎么叫它），`bits per byte` 写成"每字节比特数"，`RoPE` 写成"旋转位置编码"，`top-p` 写成"top-p 采样"。一个术语落在哪一类，是这一列里记下的一个决定，不是每一章各自重新发明的文风。

这张表还有一种用法，是给校对的人：拿任意一页中文稿对着它，凡是表里有的术语，写法必须和 `zh` 列一致；表里没有的，才轮到译者的判断。两个版本的句子可以完全不同，用词习惯也可以不同，但同一个东西不允许出现第三种说法。所以这张表既是写的时候用的，也是查的时候用的。

两个版本之间的不对称值得直说。两边带的是同一批行，但中文版的正文和图注受 `zh` 列约束，英文版的正文在术语之外可以随便用平常的英文。所以这份文件对一个是规则，对另一个是钥匙：英文读者查它，是要知道正在读的那句里的"嵌入"或"因果掩码"是什么；中文读者查它，是要知道一个新词可以叫什么。两边都不需要第三列，两边都需要"首次出现"那一列。

## 公式

一条记录有三个必填字段、一个可选字段：

```toml
[[term]]
en = "logits"
zh = "未归一化分数"
first = "3"
```

`en` 是英文版的术语，`zh` 是中文版的术语，`first` 是第一次定义它的那一章，`note`（今天没用到：这份文件 59 条记录里没有一条备注）是一行小注。这张附录每个版本一列：在中文版里，你读的是术语，往右看是 English；在英文版里，同一行是英文术语往右看中文。行是单位；除了行，别的都不算名字。

三条规则把这张表和章节绑在一起：

- **一个术语一个写法。** 每一行的 `en` 互不相同，每一行的 `zh` 也互不相同；没有术语出现两次，也没有哪一行是另一行的同义词。
- **图注检查读的是同一批行。** 当标签表 `figures/labels/*.toml` 里某个槽的 `en` 正好是一个术语，闸门 G8 就要求这个槽的 `zh` 等于这一行的 `zh`。图不能把术语拼得和旁边的正文不一样。
- **这份附录是生成出来的，不是手打的。** 下面这些行由脚本从 TOML 里读出来，所以这一页和那道检查不可能互相矛盾。哪一行错了，改的是文件。

拆开一行来看。`top-p` 的英文术语是 `top-p`，`zh` 是"top-p 采样"，多了"采样"两个字——中文名告诉你这是一条采样规则，英文名只是那个切点的字母。它的 `first` 是 23，所以第 23 章是这条规则被定义的地方，也是中文正文用这个名称的地方。行里没有一个字解释这个切点怎么算：行定下写法和章号，别的由那一章负责。两列是同一个词的行，比如 `softmax`，记下的东西同样是有意的——中文版的术语也是这个借词，两个版本都不给它另造译名。

排序是部分、再章、再记录在文件里的位置。"首次出现"那一列是要跳去的目标。59 行、24 章第一次定义术语。

### 第 0–II 部分 · 从一个猜测到一个数，再到旋钮（第 0–11 章）

| 术语 | English | 首次出现（章） |
|---|---|---|
| 词元 | `token` | 2 |
| 分词器 | `tokenizer` | 2 |
| 词表 | `vocabulary` | 2 |
| 字节 | `byte` | 2 |
| 未归一化分数 | `logits` | 3 |
| softmax | `softmax` | 3 |
| 概率 | `probability` | 3 |
| 对数似然 | `log-likelihood` | 4 |
| 交叉熵 | `cross-entropy` | 4 |
| 负对数似然 | `negative log-likelihood` | 4 |
| 困惑度 | `perplexity` | 4 |
| 损失 | `loss` | 4 |
| 每字节比特数 | `bits per byte` | 6 |
| Transformer | `transformer` | 7 |
| 嵌入 | `embedding` | 7 |
| 梯度 | `gradient` | 8 |
| AdamW | `AdamW` | 9 |
| 梯度裁剪 | `gradient clipping` | 9 |
| 批 | `batch` | 9 |
| 步 | `step` | 9 |
| 迭代 | `iteration` | 9 |
| 轮 | `epoch` | 9 |
| 学习率 | `learning rate` | 10 |
| 预热 | `warmup` | 10 |
| 余弦衰减 | `cosine decay` | 10 |
| 过拟合 | `overfitting` | 11 |
| dropout | `dropout` | 11 |

### 第 III 部分 · 数据是另一半（第 12–15 章）

| 术语 | English | 首次出现（章） |
|---|---|---|
| 训练集 | `training set` | 13 |
| 验证集 | `validation set` | 13 |
| 测试集 | `test set` | 13 |
| 上下文窗口 | `context window` | 14 |

### 第 IV 部分 · 模型内部（第 16–19 章）

| 术语 | English | 首次出现（章） |
|---|---|---|
| 注意力 | `attention` | 16 |
| 查询 | `query` | 16 |
| 键 | `key` | 16 |
| 值 | `value` | 16 |
| 头 | `head` | 16 |
| 因果掩码 | `causal mask` | 16 |
| 旋转位置编码 | `RoPE` | 17 |
| 分组查询注意力 | `grouped-query attention` | 18 |
| KV 缓存 | `KV cache` | 18 |
| 残差流 | `residual stream` | 18 |
| RMSNorm | `RMSNorm` | 18 |
| SwiGLU | `SwiGLU` | 18 |

### 第 V 部分 · 同一个模型，不同大小与设备（第 20–24 章）

| 术语 | English | 首次出现（章） |
|---|---|---|
| 采样 | `sampling` | 23 |
| 贪心解码 | `greedy decoding` | 23 |
| 温度 | `temperature` | 23 |
| top-p 采样 | `top-p` | 23 |
| 记忆化 | `memorisation` | 24 |

### 第 VI–VII 部分 · 后训练（第 25–38 章）

| 术语 | English | 首次出现（章） |
|---|---|---|
| 监督微调 | `supervised fine-tuning` | 25 |
| 对话模板 | `chat template` | 26 |
| 标签掩码 | `label mask` | 28 |
| LoRA | `LoRA` | 30 |
| 偏好对 | `preference pair` | 32 |
| 奖励模型 | `reward model` | 32 |
| PPO | `PPO` | 33 |
| KL 散度 | `KL divergence` | 33 |
| RLHF | `RLHF` | 33 |
| DPO | `DPO` | 34 |
| GRPO | `GRPO` | 35 |

## 在 TinyLLM 里看哪里

术语表是本书的文件——`standards/glossary.toml`——TinyLLM 里没有它的副本，这是故意的：参考实现没有义务用本书的名字。TinyLLM 有的是每个术语背后的代码，每一章的"在 TinyLLM 里看哪里"打开的就是定义这个东西的那个文件。想要东西本身、不想要词的人，对上是这样一张表：

| 术语 | 文件 | 代码里对应的地方 |
|---|---|---|
| 词元、词表 | `tinyllm/tokenizer.py` | `Tokenizer.encode`、`Tokenizer.decode`、`Tokenizer.vocab_size` |
| 注意力、查询、键、值、头、因果掩码 | `tinyllm/model.py` | `CausalSelfAttention.forward` 按头算出 `q`、`k`、`v`，并把 `is_causal` 传进去 |
| RoPE | `tinyllm/model.py` | `precompute_rope`、`apply_rope` |
| 残差流、RMSNorm、SwiGLU | `tinyllm/model.py` | `Block.forward` 里的 `x + h` 和 `x + mlp(norm2(x))`；`RMSNorm`、`SwiGLU` |
| KV 缓存 | `tinyllm/model.py` | `past_kv` 参数和返回的 `present` 一对 |
| 交叉熵、损失 | `tinyllm/model.py` | `cross_entropy` |
| 标签掩码 | `tinyllm/model.py` | `cross_entropy(ignore_index=-1)`；`Llama.forward(labels=...)` |
| AdamW、梯度裁剪、步、批 | `tinyllm/train.py` | `build_optimizer`；`train_steps` 里的 `clip_grad_norm_` |
| 学习率、预热、余弦衰减 | `tinyllm/lr.py` | `lr_at` |
| 采样、贪心解码、温度、top-p 采样 | `tinyllm/model.py` | `sample_token`、`Llama.generate` |
| 记忆化 | `tinyllm/sample.py` | `memorization_probe` |

上面这张对照表本身不经过闸门：它是给读者的阅读辅助，一行一行对着代码写的，改代码名时要靠人跟着改。被机器检查的是标签表与术语表之间的那一层（G8），以及正文里每个数字的来路（G3）。分清哪一层有机器看着、哪一层靠人，是读本书所有"检查"时的常识：闸门只保证它能用一行正则或一次查表判断的事，别的写在 `AUTHORING.md` 和 `REVIEW.md` 里靠人读。

这张表里有两行值得再看一眼，因为本书的名字是在这两处向代码低头的。`greedy decoding` 在 `sample_token` 里就是 `temperature <= 0.0`，它返回 `argmax`，不是抽一次样；`top-p` 是除完温度之后按累计概率切的那一刀。而 `KV cache` 不是一个类名：它是穿过 `CausalSelfAttention.forward` 的那个 `past_kv` 元组，正是这个原因，第 18 章说这门缓存是训练与推理的分岔。

后训练那一组今天几乎没有代码在后面：监督微调、对话模板、LoRA、偏好对、奖励模型、PPO、KL 散度、RLHF、DPO、GRPO 这些东西，本书是照着文献和第二阶段计划写的，仓库里没有训练器、配置或脚本用到它们。`chat template` 也一样，只是多一个转折：第 26 章渲染的模板是本书自己的一次实验（E5，`experiments/E5_template_render.py`），不是 `tinyllm/` 里的模块。`label mask` 那一行是反证：SFT 要用的掩码已经存在了，就是 `cross_entropy` 里 `ignore_index=-1` 的约定。这张对照里缺一行，说的是仓库，不是这个词：术语表命名的东西就是本书要论证的东西，代码等那章路线章变成实测章时才来。

## 动手环节

两条命令，都只读。第一条按章数出这张表：

```
python3 -c "import tomllib, collections, pathlib; g = tomllib.loads(pathlib.Path('standards/glossary.toml').read_text())['term']; c = collections.Counter(t['first'] for t in g); print(len(g), 'terms'); print(' '.join(f'ch{k}={v}' for k, v in sorted(c.items(), key=lambda kv: int(kv[0]))))"
```

```
59 terms
ch2=4 ch3=3 ch4=5 ch6=1 ch7=2 ch8=1 ch9=6 ch10=3 ch11=2 ch13=3 ch14=1 ch16=6 ch17=1 ch18=5 ch23=4 ch24=1 ch25=1 ch26=1 ch28=1 ch30=1 ch32=2 ch33=3 ch34=1 ch35=1
```

读第二行就是读这本书的词汇负担。第 9 章（一次训练步：AdamW、梯度裁剪、批、步、迭代、轮）第一次定义六个术语；第 16 章（注意力）六个；第 4 章（对数似然、交叉熵、负对数似然、困惑度、损失）五个；第 18 章（残差、RMSNorm、SwiGLU 那个块）五个。这些是引入机器的章，而需要名字的正是机器。第 2 章那四个——词元、分词器、词表、字节——是其余一切跑在上面的字母表。有 24 章至少第一次定义一个术语；别的章用的是继承来的名字。

第一条命令也是这份文件最省事的维护检查。要是 `terms` 跟这篇附录的行数对不上，说明这一页在某个地方被手改过，生成坏了。要是哪一章的计数跳了，说明那一章的记录被加了术语而章本身没改。要是章数少了，说明有一行被派给了一个不存在的章。这三件事都不需要读正文：文件要么自洽，要么不自洽。

第二条命令就是闸门 G8 做的那道图注检查，对整个仓库的标签表跑一遍：

```
python3 - <<'PY'
import pathlib, tomllib
g = {t["en"].lower(): t["zh"] for t in tomllib.loads(pathlib.Path("standards/glossary.toml").read_text())["term"]}
tables = sorted(pathlib.Path("figures/labels").glob("*.toml"))
bad = [(p.name, s, v["zh"], g[v["en"].lower()]) for p in tables
       for s, v in tomllib.loads(p.read_text()).items()
       if isinstance(v, dict) and v.get("en", "").lower() in g and v.get("zh", "") != g[v["en"].lower()]]
print(len(tables), "label tables;", len(bad), "disagreements")
PY
```

```
45 label tables; 0 disagreements
```

两条命令都可以原样粘进终端，都不写文件。第一条数的是文件自己，第二条数的是文件与图之间的一致程度；两条都绿，才说明这一页和它背后的规则是一回事。要是第一条绿而第二条报出不一致，要改的是那张标签表，不是术语表；要是第一条就报错，那连这篇附录都不该合入。

45 张标签表，没有一个标签跟术语表不一致。这个 0 就是这份文件的用意：图可以把图注写短，但不能给术语改名。这个数也如实说明了检查覆盖多远——它只在英文槽正好是一个术语的时候才比 `en` 和 `zh`，所以这 45 张表里有不少标签不归术语表管，那些槽是自由的。

## 三条常见误解

**"它是词典：左边英文，右边译文。"** 左列是英文版的术语，右列是中文版的术语；两个都不是对方的译文，因为两个版本是各自写的。两列相同的行——softmax、LoRA、DPO、GRPO——记的是"这里用借词"这个决定，不是少了一个译名。两列属于不同种类的行——`logits` 对"未归一化分数"——记的是"名字说清这个量是什么"这个决定。把表当命名约定读，两种行都带信息；把表当词典读，两列相同的行就像是偷懒。

**"标签短，所以图里可以用更短的词。"** 图里的文字槽住在 `figures/labels/<NN-k-slug>.toml`，每个槽有一个 `en` 和一个 `zh`；只要 `en` 是一个术语，G8 就拿这个 `zh` 和这篇附录比。`step` 那个槽写"步"，因为那一行就是"步"；一个标签想写"沿日程的每一步"，而术语表里是 `step`，那它要改的是英文词，不是中文词。这条规则在写图的时候正好抓到过这个例子，第二条实验命令就是为它才有的。

**"不在表里的词，这本书就不能用。"** 术语表是地板，不是天花板。它命名的是那些承载一个可测量想法的部件；平常英文——前缀、窗口、行、种子、标签——不需要行，也没有行。这条规则管的是读者要在两个版本之间、正文与图之间搬来搬去的那些名字。一个新量需要名字，就在第一次定义它的那一章的提交里加一行，`first` 写上那一章；这篇附录随后自己就长出来了，因为这一页是生成的。

### 自测

1. 图注里的中文术语从哪里来？哪一道闸门检查在比这两个？
2. "首次出现"那一列告诉你什么？说出 `top-p` 的首次出现章号和同一行的中文术语。
3. 举一行中文术语是描述而不是借词的例子，并说明这个描述说清了这个量的什么。
4. `standards/glossary.toml` 有多少条术语记录？从种子提交以来这份文件被改过几次？
5. 某一章要给一个新量起名。哪个文件变，哪个字段记下章号，表里哪一行会自己更新？

## 本篇用到的证据

| 数量 | 值 | 来源 |
|---|---|---|
| 术语记录 | 59 | `standards/glossary.toml` |
| 种子提交 `c59eed1` 时的记录数 | 59 | `git show c59eed1:standards/glossary.toml` |
| 首次定义术语的章数 | 24 | `standards/glossary.toml`（`first` 列） |
| 标签表数量 / 与术语表不一致的 | 45 / 0 | `figures/labels/*.toml`；第二条实验命令 |
| 自 `c59eed1` 以来术语表的改动 | 0 | `git log -- standards/glossary.toml` |
