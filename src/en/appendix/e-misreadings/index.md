<!--
status: draft
kind: demo
evidence: chapters 1–38 prose; reports cited per item
-->

# Appendix E · Twenty common misreadings

## The question

Which wrong mental models does this book keep running into, and where is each one corrected?

A beginner reading thirty-eight chapters meets the same handful of mistakes in new clothes. The
loss is read as accuracy, perplexity as bits per byte, a next-token prediction as reasoning, a
parameter count as a promise, a template as decoration. Each correction is small, and each is
derived somewhere in the book rather than asserted here. This appendix gathers twenty of them in
one list so a reader can check a belief quickly, see why it is tempting, and follow the chapter
that takes it apart. None of these is a new measurement; the list points, and the chapters argue.

## Intuition first

Picture a walking map of a town with twenty places where visitors reliably take the wrong turn.
At every corner the map prints three things: the turn people take, why the street looks like it
leads that way, and the street that actually goes where they wanted. Reading the map is not the
same as walking the town. The map is useful before the walk and again when you are lost, but the
view from each corner only exists when you get there.

That is what this list is. Each numbered item names a wrong belief in the beginner's own words,
says why the wording is tempting, gives the correction in a sentence or two, and names the
chapter where the correct picture is derived. The "why it is tempting" line is not an excuse. It
is there because a misreading usually borrows a word that is true somewhere else: loss really is
a price the model pays, the model really does produce one token at a time, and the template really
does change the string the model sees. The mistake is carrying that true word one step too far.

Read the list as a single idea worn twenty ways. The book's thesis says training is four bricks —
conditional probability, the negative log of the true token's probability, an average over
positions, and gradient descent — and that everything else is a choice about which tokens the
average runs over and over what data. Most of the twenty items break one brick or mistake a
choice for a law. When two items seem unrelated, look for the brick underneath.

## The formula

One entry in this list is a triple

$$
m = (b,\\; c,\\; k)
$$

where $b$ is the belief as a beginner would state it, $c$ is the correction in plain words, and
$k$ is the chapter number where the correction is derived. The list has twenty such triples. The
order of the triple matters: $b$ is quoted charitably, $c$ is short enough to remember, and $k$
is a promise the reader can check.

Take item 9 as a worked example. The belief $b$ is "SFT changes the loss function." The
correction $c$ is that the cross-entropy expression is unchanged and only the set of tokens
included in the average changes — the labels outside the response are masked out. The chapter
$k$ is Chapter 28, where the same masked-loss toy is computed twice: once with every position as
a target, once with only the response tokens, and the two means differ because the denominator
differs. That gives the triple

$$
m_9 = (\text{SFT changes the loss},\\; \text{same loss, other window},\\; 28).
$$

The pattern repeats. Item 1 has $k = 4$ and $k = 6$: cross-entropy defines the loss, and Chapter 6
converts the same loss to perplexity and bits per byte. Item 13 has $k = 20$: the $6ND$ estimate
is an accounting rule under stated assumptions, not a natural law. The formula is deliberately
thin because the appendix adds no new quantity; it is an index of corrections, and the evidence
for each correction lives under its $k$.

### The twenty misreadings

1. **"A lower loss means the model is more accurate."** It is tempting because both numbers move
   the right way during training. The correction: cross-entropy scores the probability given to
   the true token, not whether the top token was right; a model can lower its average loss while
   still choosing a wrong token often. Derived in Chapter 4 and Chapter 6.

2. **"Perplexity is a different measurement from bits per byte."** It is tempting because reports
   print both. The correction: they are the same loss read on different rulers — perplexity
   exponentiates nats per token, and bits per byte converts the same loss to base 2 and divides
   by bytes per token. Derived in Chapter 6.

3. **"The loss has a term for obeying instructions."** It is tempting because SFT looks like
   teaching obedience. The correction: cross-entropy only rewards the true next token; nothing in
   the objective names instruction, truth or refusal. Derived in Chapter 5.

4. **"The model is reasoning toward its answer."** It is tempting because multi-step text reads
   like thought. The correction: at each step the model produces a probability table over next
   tokens and takes one; apparent reasoning is text it was trained to continue. Derived in
   Chapter 1 and Chapter 5.

5. **"A bigger model is always better."** It is tempting because scaling curves rise to the
   right. The correction: at fixed compute, size competes with tokens; C-11M and D-26M spent
   nearly the same compute and landed close in bits per byte, while the 260K model was far
   over-trained relative to the tokens-per-parameter reference. Derived in Chapter 19 and
   Chapter 20.

6. **"Overfitting means the model needs more data."** It is tempting because the training loss
   falls while validation stalls. The correction: it can also mean too many epochs over the same
   stories or too much capacity; the fix is measured (dropout, epochs, data), not assumed.
   Derived in Chapter 11 and Chapter 24.

7. **"Dropout stays on at inference."** It is tempting because the config lists a rate. The
   correction: dropout is active only while training; evaluation runs with it switched off.
   Derived in Chapter 11 and Chapter 16.

8. **"The mask is a detail."** It is tempting because any mask hides something. The correction:
   the causal mask must be strictly upper-triangular so position $i$ sees only $j \le i$, and the
   SFT label mask is a different mask on targets; swapping either leaks future tokens or changes
   the average. Derived in Chapter 16 and Chapter 28.

9. **"SFT changes the loss function."** It is tempting because SFT has its own trainer and
   objective. The correction: the cross-entropy expression is unchanged; only the window of
   targets changes — response tokens stay, prompt tokens are removed from the denominator.
   Derived in Chapter 28.

10. **"If validation looks good, the split is fine."** It is tempting because a validation number
    is printed. The correction: template and story overlap leak between splits; the corpus
    pipeline removes near-duplicates and reserves rows, and the leak check is part of the data
    work. Derived in Chapter 12 and Chapter 13.

11. **"A test score is a test score, however many times you compute it."** It is tempting to
    evaluate every checkpoint. The correction: a one-shot test must be fixed before scoring and
    read once; repeated peeking turns it into a validation set. Derived in Chapter 13 and
    Chapter 31.

12. **"Parameter count tells you how much training a model got."** It is tempting because the
    parameter table is exact. The correction: parameters and tokens are separate axes; tokens per
    parameter compares them, and the TinyLLM models sit at very different points on that ratio.
    Derived in Chapter 7 and Chapter 20.

13. **"The $6ND$ compute estimate is a law of nature."** It is tempting because the formula is
    clean. The correction: it is an accounting estimate under assumptions (dense matmuls,
    forward plus backward, all parameters used); attention and other overheads change the
    constants, so read it as an estimate, not a promise. Derived in Chapter 20.

14. **"LoRA saves compute because it trains fewer parameters."** It is tempting because the
    trainable share is small. The correction: LoRA reduces optimizer state and checkpoint memory;
    the forward and backward passes over the frozen weights still cost close to a full
    fine-tune. Derived in Chapter 30.

15. **"The reward model knows which answer is true."** It is tempting because it outputs a
    scalar score. The correction: it predicts a preference from the pairs it was trained on and
    can be wrong, biased or gamed; its holdout accuracy is measured on a handful of pairs, not on
    truth. Derived in Chapter 32.

16. **"DPO needs no data beyond the model."** It is tempting because DPO has no separate reward
    model and no rollouts. The correction: DPO still needs a dataset of preference pairs and a
    reference policy; it removes reward-model training, not preference data. Derived in
    Chapter 34.

17. **"GRPO removes the critic, so training is free."** It is tempting because the value network
    is gone. The correction: GRPO samples a group of completions per prompt and scores each one;
    the rollout cost remains and often dominates. Derived in Chapter 35.

18. **"The KL penalty is a mathematical convenience."** It is tempting because it is one term in
    the objective. The correction: it is the leash that keeps the policy near its reference;
    without it, the optimiser can drift into reward hacking or language collapse. Derived in
    Chapter 33.

19. **"The model remembers what it was never trained on."** It is tempting because fluent recall
    sounds like memory. The correction: memorisation requires the text to be in the training
    data; the probe matches training stories, and anything else is generalisation or invention.
    Derived in Chapter 24.

20. **"A chat template is cosmetic."** It is tempting because it looks like formatting. The
    correction: the template decides the exact token sequence, including role tokens and
    beginning/end-of-sequence markers; the same words under a different template produce
    different token ids and different behaviour. Derived in Chapter 26.

## Where to look in TinyLLM

The corrections are observed in a few places in the sibling checkout. The model file holds the
mask and the dropout switch; the training and evaluation files hold the loss, the average and
the split; the config holds the run's numbers.

| Path | What it settles | Items |
|---|---|---|
| `tinyllm/model.py` | causal mask construction; `dropout` applied only when `training` is true | 7, 8 |
| `tinyllm/train.py` | cross-entropy over shifted targets; gradient clipping and the optimiser step | 1, 3, 12 |
| `tinyllm/evaluate.py` | fixed-window scoring, loss and bits-per-byte from the same pass | 1, 2, 10, 11 |
| `configs/a260k.yaml` | block size, batch size, dropout rate, evaluation interval | 6, 7, 12 |
| `scripts/prep_corpus.py` | split boundaries, reserved rows and the manifest | 10, 19 |
| `tinyllm/sample.py` | next-token sampling and the memorisation probe | 4, 9, 19, 20 |
| `reports/` | the dated comparisons and the one-shot test report | 5, 11, 12 |

The table names where a claim can be seen in code or data. It does not replace the chapter: the
derivation of item 14 (LoRA saves memory, not compute) is in Chapter 30's arithmetic, and item
15 (a reward model does not know truth) is in Chapter 32's pair loss. Use the paths to confirm a
function exists and does what the list says, then read the chapter for why the number comes out
that way.

## The lab

A one-line check proves the list has exactly twenty entries and that every entry names a chapter.
Run it from the book repository root on the English page:

```bash
grep -c '^[0-9]\+\. \*\*' src/en/appendix/e-misreadings/index.md
```

Its output on the committed page:

```text
20
```

A second check collects the distinct chapter numbers cited by the entries, so a reader can see
that the list is an index into the book rather than a separate essay:

```bash
grep -o 'Chapter [0-9]\+' src/en/appendix/e-misreadings/index.md | sort -u | wc -l
```

Its output:

```text
20
```

The second count is a property of this page and changes if an item is added or a citation is
dropped; it is not a measurement of the model. The point of the lab is the same as the gate's:
a list that claims twenty items should be countable, and every correction should point at a
chapter where the work was done. If you want the full gate instead, `bash scripts/verify.sh`
runs the template check that requires the six headings and the self-check on this appendix too.

## Three common misreadings

**"These twenty are the only mistakes a beginner can make."** The list is a greatest-hits of the
book's recurring confusions, not an exhaustive taxonomy. A reader can hold a wrong model that
never appears here — about tokenizer merges, about attention heads, about a particular
hyperparameter — and the method for checking it is the same: find the term, find the chapter that
derives it, see which quantity the claim quietly replaces.

**"Memorising the correction is the same as understanding it."** The correction sentence is a
label, and the label is only trustworthy after the derivation. Item 5 says "bigger is not always
better," which sounds like a slogan until you have seen the C-11M and D-26M comparison at nearly
the same compute and the tokens-per-parameter arithmetic behind it (Chapter 20). Used as a
checklist the list is useful; used as a substitute for the chapters it becomes another set of
slogans to misread.

**"The twenty items are independent."** They share a small number of causes: the loss is an
average over chosen positions, the model predicts one token at a time, the data determines what
can be remembered, and compute is spent per token and per parameter. Items 1, 3 and 9 are one
family; 7 and 8 are another; 10, 11 and 19 are another; 14 and 17 are about where cost is paid.
Seeing the families is the real compression, because a new mistake usually belongs to one of them.

### Self-check

1. Which item corrects "the model reasons," and what does the model actually produce at each
   step?
2. Item 9 says SFT changes the window rather than the loss. What is held fixed, and what changes
   in the denominator?
3. Why is a lower validation loss not the same as higher accuracy (item 1), and which two chapters
   derive the distinction?
4. Item 14 says LoRA saves memory rather than compute. Which quantity does it reduce, and which
   one stays close to the full fine-tune?
5. Pick one item whose correction you cannot yet derive, find its chapter, and write the chapter's
   worked example in your own words without using the word "just".

## Evidence used in this appendix

| Quantity | Value | Source |
|---|---|---|
| numbered misreadings | 20 | this appendix; counted by the lab's `grep -c` |
| distinct chapters cited | 20 | this appendix; counted by the lab's second command |
| A-260K tokens per parameter | {{num:tpp.a260k}} | `facts/handcalc.toml` (`tpp.a260k`); Chapter 20 |
| D-26M tokens per parameter | {{num:tpp.d26m}} | `facts/handcalc.toml` (`tpp.d26m`); Chapter 20 |
| Chinchilla tokens-per-parameter reference | {{num:lit.chinchilla.tpp}} | `facts/numbers.toml` (`lit.chinchilla.tpp`); Chapter 20 |
| reward-model holdout pairs | {{num:rm.holdout.pairs}} | `facts/handcalc.toml` (`rm.holdout.pairs`); Chapter 32 |
| DPO holdout pairs | {{num:dpo.holdout.pairs}} | `facts/handcalc.toml` (`dpo.holdout.pairs`); Chapter 34 |
| A-260K dropout rate | {{num:era_a.a260k.dropout}} | `facts/numbers.toml` (`era_a.a260k.dropout`); Chapter 16 |
