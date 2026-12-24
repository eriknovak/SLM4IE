---
title: BERT
kind: algorithm
status: from-paper
summary: A stack of Transformer encoder layers over token, segment and learned absolute position embeddings, pretrained to recover 15% masked tokens and to tell whether two segments were adjacent.
variant_of:
part_of:
couples_to: [{entry: subword-tokenizers/wordpiece, as: tokenizer}]
---

## Facts

- **Position encoding**: learned absolute — one vector per position added to the token embedding at the input, 512 positions
- **Attention span**: every token attends to every token — across the whole input
- **Block normalisation**: post-norm — a layer norm after each of the two residual additions
- **Activation**: GELU — in a feed-forward network of inner width four times the hidden width
- **Pretraining objective**: masked language modelling plus next-sentence prediction — the masking on 15% of the tokens
- **Tokenizer**: WordPiece — 30,000 pieces
- **Context length**: 512 tokens
- **Input**: `[CLS]`, segment A, `[SEP]`, segment B, `[SEP]`, with a learned segment embedding for A and for B
- **Sizes**: Base 12 layers, width 768, 12 heads, 110M parameters; Large 24 layers, width 1024, 16 heads, 340M parameters
- **Masking**: of the 15% chosen positions, 80% become `[MASK]`, 10% a random token, 10% stay unchanged
- **Training data**: BooksCorpus, 800M words, and English Wikipedia, 2,500M words
- **Optimizer**: Adam, learning rate 1e-4, warmup over 10,000 steps then linear decay, weight decay 0.01, dropout 0.1
- **Training length**: 1,000,000 steps of 256 sequences, about 40 passes over the data, 90% of the steps at length 128 and the last 10% at 512
- **Prediction head**: a dense layer with GELU and layer norm, then a softmax over the vocabulary whose weights are the input embeddings

## Sources

- **Paper**: BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding, Devlin et al., NAACL 2019, arXiv:1810.04805
- **Paper**: Attention Is All You Need, Vaswani et al., NeurIPS 2017, arXiv:1706.03762, the encoder layer BERT stacks
- **Code**: none in this repository; the reference implementation is the `BertModel` of the HuggingFace transformers library
- **Paper vs code**: not checked; the project has no encoder code yet

## Algorithm

```algorithm
\caption{BERT encoder: from token ids to one vector per token}
\Require token ids $x_1, \dots, x_n$ with $n \le 512$, segment ids $s_i \in \{A, B\}$, embedding tables $E_{tok}$, $E_{seg}$, $E_{pos}$, $L$ layers of width $d$ with $A$ heads
\Ensure hidden states $h^L_1, \dots, h^L_n$
\State $h^0_i \gets \mathrm{Dropout}(\mathrm{LN}(E_{tok}[x_i] + E_{seg}[s_i] + E_{pos}[i]))$ for every $i$
\For{$\ell = 1, \dots, L$}
  \State $a \gets$ multi-head attention over $h^{\ell-1}$ with $A$ heads: for each head, $\mathrm{softmax}_j(q_i \cdot k_j / \sqrt{d/A})\, v_j$ summed over all $j$
  \State $u \gets \mathrm{LN}(h^{\ell-1} + \mathrm{Dropout}(W_o\, a))$
  \State $f \gets W_2\, \mathrm{GELU}(W_1 u + b_1) + b_2$ with inner width $4d$
  \State $h^\ell \gets \mathrm{LN}(u + \mathrm{Dropout}(f))$
\EndFor
\Return $h^L$
```

```algorithm
\caption{BERT pretraining example: masked language modelling with next-sentence prediction}
\Require a corpus of documents split into sentences, WordPiece vocabulary $V$, maximum length $T = 512$
\Ensure one input sequence, its masked-token targets and its next-sentence label
\State draw a run of sentences $A$ from one document; with probability $0.5$ let $B$ be the sentences that follow $A$ (label IsNext), otherwise sentences drawn from another document (label NotNext); trim so that $|A| + |B| \le T - 3$
\State $x \gets$ `[CLS]` $A$ `[SEP]` $B$ `[SEP]`, with segment id A for the first part and B for the second
\State $M \gets$ 15% of the token positions of $x$, drawn at random once, excluding the three special tokens
\ForAll{$i \in M$}
  \State with probability $0.8$ replace $x_i$ by `[MASK]`; with $0.1$ by a random token of $V$; with $0.1$ keep $x_i$
\EndFor
\State $h \gets$ Algorithm 1 on $x$
\State $L_{MLM} \gets \sum_{i \in M}$ cross-entropy of $\mathrm{softmax}(E_{tok}\, \mathrm{LN}(\mathrm{GELU}(W h_i)) + b)$ against the original $x_i$
\State $L_{NSP} \gets$ cross-entropy of a two-way classifier on $\tanh(W_p h_1)$ against the label
\Return $L_{MLM} + L_{NSP}$
```
