---
title: DeBERTa V2
kind: algorithm
status: from-paper
summary: DeBERTa with a 128,000-piece SentencePiece vocabulary learned on the training data, relative distances compressed onto log-spaced buckets, position projections shared with the content projections, and a convolution beside the first layer.
variant_of: encoder-transformers/deberta
part_of:
couples_to: [{entry: subword-tokenizers/unigram, as: tokenizer}]
---

## Facts

- **Position encoding**: relative, bucketed — distances up to 128 keep their own row, longer ones share rows on a log scale, 512 rows in all; absolute position added before the masked-token prediction only
- **Attention span**: every token attends to every token — as in BERT
- **Block normalisation**: post-norm — as in BERT, with a layer norm on the relative position table
- **Activation**: GELU — as in BERT
- **Pretraining objective**: masked language modelling — on 15% of the tokens, as in RoBERTa
- **Tokenizer**: SentencePiece — 128,000 pieces learned on the training data
- **Context length**: 512 tokens — in training; the bucketed table reaches any distance
- **Position buckets**: 256 per side; the scale is stretched so that distance 511 reaches the last bucket
- **Projections**: the query and key matrices of the content are applied to the relative position table too
- **Convolution**: kernel 3 over the input embeddings, GELU, added to the first layer's output and normalised; released in the XLarge and XXLarge models
- **Sizes**: XLarge 24 layers, width 1536, 24 heads, 710M parameters; XXLarge 48 layers, width 1536, 24 heads, 1.32B parameters
- **Training data**: 160GB, the RoBERTa sources
- **Optimizer**: as in DeBERTa

## Sources

- **Paper**: DeBERTa: Decoding-enhanced BERT with Disentangled Attention, He, Liu, Gao and Chen, ICLR 2021, arXiv:2006.03654, section 5.1 and appendix on the 1.5B model, for the shared projections and the convolution
- **Paper**: DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing, He, Gao and Chen, ICLR 2023, arXiv:2111.09543, section 4, for the vocabulary and data V2 and V3 share
- **Paper**: Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer, Raffel et al., 2020, arXiv:1910.10683, whose log-spaced relative position buckets V2 adopts
- **Code**: none in this repository; the reference implementation is the `DebertaV2Model` of the HuggingFace transformers library, whose `make_log_bucket_position` the example script ports
- **Paper vs code**: the release notes say "log bucket similar to T5". The released code keeps exact distances up to half the bucket count and places the rest with $\lceil \log(|r| / 128) / \log(511 / 128) \cdot 127 \rceil + 128$, which the worked example computes. T5 uses a fixed number of exact buckets and a different scale.

## Difference from predecessor

- **Line**: 2, 3 and the first layer of Algorithm 1 of DeBERTa
- **Predecessor**: the position table has $2k = 1024$ rows, each distance up to 512 its own row, projected by its own query and key matrices; the first layer is a plain Transformer layer
- **Here**: 512 rows reached through log-spaced buckets, projected by the content's own matrices; a width-three convolution of the input embeddings is added to the first layer's output
- **Change**: log-bucketed relative distances, shared position projections, a convolution beside the first layer, and a 128,000-piece SentencePiece vocabulary.
- **Effect**: Any distance finds a row at half the table size, two projections per layer disappear, and the first layer sees every token's three-token neighbourhood.

## Algorithm

```algorithm
\caption{DeBERTa V2 encoder: convolution beside the first layer and bucketed relative attention}
\Require token ids $x_1, \dots, x_n$, embedding table $E_{tok}$, relative position table $P \in \mathbb{R}^{2b \times d}$ with $b = 256$ buckets per side, stretch $k = 512$, $L$ layers whose attention follows DeBERTa Algorithm 1 with the changes below
\Ensure hidden states $h^L$
\State $h^0 \gets \mathrm{LN}(E_{tok}[x])$
\Changed \State $h^1 \gets \mathrm{LN}(\mathrm{layer}_1(h^0) + \mathrm{GELU}(\mathrm{Conv}_3(h^0)))$
\For{$\ell = 2, \dots, L$}
  \Changed \State $Q_r \gets \mathrm{LN}(P) W_{q,c}$, $K_r \gets \mathrm{LN}(P) W_{k,c}$, with the content's own matrices of layer $\ell$
  \Changed \State $r \gets i - j$, $m \gets b / 2$; $\beta(r) \gets r$ if $|r| \le m$, else $\mathrm{sign}(r) \cdot (\lceil \log(|r| / m) / \log((k - 1) / m) \cdot (m - 1) \rceil + m)$
  \Changed \State $\delta(i, j) \gets \beta(i - j) + b$, clamped to $[0, 2b - 1]$
  \State $h^\ell \gets$ DeBERTa Algorithm 1 with these $Q_r$, $K_r$ and $\delta$, then residual, norm and feed-forward as in BERT
\EndFor
\Return $h^L$
```
