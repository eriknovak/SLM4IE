---
title: ModernBERT
kind: algorithm
status: from-paper
summary: RoBERTa's objective on an encoder rebuilt with rotary position, pre-norm blocks without bias, a gated GELU feed-forward, and attention that alternates every third layer between the whole text and a 128-token window, trained on two trillion tokens to a context of 8,192.
variant_of: encoder-transformers/roberta
part_of:
couples_to: [{entry: subword-tokenizers/byte-level-bpe, as: tokenizer}]
---

## Facts

- **Position encoding**: rotary — applied to queries and keys in every layer; base 160,000 in global layers, 10,000 in local layers; no position at the input
- **Attention span**: every third layer over the whole input — counting from the first; the others over a window of 64 tokens to each side
- **Block normalisation**: pre-norm — a layer norm before the attention and before the feed-forward part, without bias; a norm after the embedding and after the last layer; the first layer's attention norm removed
- **Activation**: gated GELU — two halves of width 1,152 in base and 2,624 in large
- **Pretraining objective**: masked language modelling — on 30% of the tokens, no next-sentence prediction
- **Tokenizer**: byte-level BPE — 50,368 pieces, a modified OLMo vocabulary with 83 unused slots
- **Context length**: 8,192 tokens
- **Bias**: none in linear layers or norms, except the decoder of the prediction head
- **Sizes**: base 22 layers, width 768, 12 heads, 149M parameters; large 28 layers, width 1024, 16 heads, 395M parameters
- **Training data**: 2 trillion tokens of mostly English web text, code and scientific text
- **Optimizer**: StableAdamW, AdamW with per-parameter update clipping; learning rate 8e-4 for base held constant after a 3 billion token warmup, 5e-4 for large after 2 billion; decay by $1 - \sqrt{t}$ over the last 50 billion tokens
- **Batch size**: warmed up from 768 to 4,608 sequences over 50 billion tokens for base, 448 to 4,928 over 10 billion for large
- **Stages**: 1.7 trillion tokens at length 1,024 with rotary base 10,000; 250 billion at length 8,192 at learning rate 3e-4 with the global base raised to 160,000; 50 billion of decay
- **Initialisation**: Megatron's for base; large starts from base's weights
- **Prediction head**: dense, GELU, layer norm, then a decoder tied to the input embeddings with a bias
- **Pooling**: mean of the token vectors for sentence tasks

## Sources

- **Paper**: Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference, Warner et al., 2024, arXiv:2412.13663
- **Paper**: RoFormer: Enhanced Transformer with Rotary Position Embedding, Su et al., 2021, arXiv:2104.09864, the rotary position
- **Paper**: GLU Variants Improve Transformer, Shazeer, 2020, arXiv:2002.05202, the gated GELU
- **Paper**: On Layer Normalization in the Transformer Architecture, Xiong et al., ICML 2020, arXiv:2002.04745, the pre-norm block
- **Code**: none in this repository; the reference implementation is the `ModernBertModel` of the HuggingFace transformers library and the authors' FlexBERT repository
- **Paper vs code**: not checked against project code. The paper says a 128-token window; the released code gives a token 64 neighbours to each side, 129 tokens in all. The first layer is global, since the code takes a layer whose index from zero is divisible by three.

## Difference from predecessor

- **Line**: 1, 3 to 6 and the return of BERT's Algorithm 1, against Algorithm 1 here
- **Predecessor**: token, segment and absolute position embeddings summed at the input; attention over every token; a layer norm after each residual addition; a GELU feed-forward with bias
- **Here**: the token embedding alone; rotary position applied to queries and keys; attention over the whole text in every third layer and over a 64-token window either side otherwise; a layer norm before each part; a gated GELU without bias
- **Change**: rotary position, alternating global and local attention, pre-norm blocks without bias, a gated GELU, and a context of 8,192.
- **Effect**: Distance rather than place reaches every layer, two thirds of the layers cost linear time in the length, and the block trains stably at depth 22 to 28.

## Algorithm

```algorithm
\caption{ModernBERT encoder: from token ids to one vector per token}
\Require token ids $x_1, \dots, x_n$ with $n \le 8192$, embedding table $E_{tok}$, $L$ layers of width $d$, window $w = 64$, rotary bases $\theta_g = 160000$ and $\theta_l = 10000$
\Ensure hidden states $h^L$
\Changed \State $h^0 \gets \mathrm{LN}(E_{tok}[x])$, with no position or segment embedding and no bias in the norm
\For{$\ell = 1, \dots, L$}
  \Changed \State $g \gets$ true if $(\ell - 1) \bmod 3 = 0$, the global layers
  \Changed \State $u \gets h^{\ell-1}$ if $\ell = 1$, else $\mathrm{LN}(h^{\ell-1})$
  \Changed \State $q, k, v \gets W_{qkv} u$ without bias; rotate $q_i$ and $k_i$ by the angle of position $i$ with base $\theta_g$ if $g$ else $\theta_l$
  \Changed \State $a_i \gets \mathrm{softmax}_j(q_i \cdot k_j / \sqrt{d / A})\, v_j$ over all $j$ if $g$, else over $j$ with $|i - j| \le w$
  \State $h \gets h^{\ell-1} + W_o\, a$
  \Changed \State $(p, z) \gets W_{in}\, \mathrm{LN}(h)$ split into two halves; $h^\ell \gets h + W_{out}(\mathrm{GELU}(p) \odot z)$
\EndFor
\Changed \Return $\mathrm{LN}(h^L)$
```
