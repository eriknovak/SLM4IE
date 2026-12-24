---
title: DeBERTa
kind: algorithm
status: from-paper
summary: RoBERTa's recipe with attention that scores content and relative position separately, no position at the input, and absolute position added only in the last layers before the masked-token prediction.
variant_of: encoder-transformers/roberta
part_of:
couples_to: [{entry: subword-tokenizers/byte-level-bpe, as: tokenizer}]
---

## Facts

- **Position encoding**: relative — a shared table with one row per signed distance up to 512, read inside every layer; no position at the input; absolute position added before the masked-token prediction only
- **Attention span**: every token attends to every token — as in BERT
- **Block normalisation**: post-norm — as in BERT
- **Activation**: GELU — as in BERT
- **Pretraining objective**: masked language modelling — on 15% of the tokens, as in RoBERTa
- **Tokenizer**: byte-level BPE — 50,000 pieces, the GPT-2 vocabulary RoBERTa uses
- **Context length**: 512 tokens
- **Attention score**: content-to-content plus content-to-position plus position-to-content, divided by $\sqrt{3d}$ with $d$ the head width
- **Relative position table**: $2k$ rows of width $d$ with $k = 512$, shared by all layers, projected by their own query and key matrices
- **Enhanced mask decoder**: absolute position embeddings added after layer $L - 1$; the last layer is run twice with that sum as the query
- **Sizes**: Base 12 layers, width 768, 12 heads, 100M backbone parameters; Large 24 layers, width 1024, 16 heads; 1.5B with 48 layers, width 1536, 24 heads
- **Training data**: Wikipedia 12GB, BookCorpus 6GB, OpenWebText 38GB, Stories 31GB, 78GB after deduplication; the 1.5B model used 160GB
- **Optimizer**: Adam, learning rate 2e-4 for Base and Large, 1.5e-4 for 1.5B, warmup over 10,000 steps, linear decay, weight decay 0.01, dropout 0.1
- **Training length**: 1,000,000 steps of 2,000 sequences

## Sources

- **Paper**: DeBERTa: Decoding-enhanced BERT with Disentangled Attention, He, Liu, Gao and Chen, ICLR 2021, arXiv:2006.03654
- **Paper**: Self-Attention with Relative Position Representations, Shaw, Uszkoreit and Vaswani, NAACL 2018, arXiv:1803.02155, the relative position scheme DeBERTa extends
- **Code**: none in this repository; the reference implementation is the `DebertaModel` of the HuggingFace transformers library and the authors' DeBERTa repository
- **Paper vs code**: not checked against project code. The paper places the enhanced mask decoder "right after all the Transformer layers"; the authors' released code runs the last encoder layer twice over the states of layer $L - 1$ with the absolute position embeddings added to the query, which is what Algorithm 2 shows.

## Difference from predecessor

- **Line**: 1 of BERT's Algorithm 1 and line 3 of it, against Algorithm 1 here
- **Predecessor**: the token embedding, the segment embedding and the absolute position embedding are summed at the input, and attention compares those sums
- **Here**: the token embedding enters alone; attention adds a content-to-content, a content-to-position and a position-to-content score read from a shared table of relative distances; absolute position is added before the prediction head
- **Change**: disentangled attention over content and relative position, with absolute position moved from the input to the decoder.
- **Effect**: Every layer reads how far two tokens are apart, and where a token stands is used only to predict the masked word.

## Algorithm

```algorithm
\caption{Disentangled self-attention in one layer, one head}
\Require content states $H \in \mathbb{R}^{n \times d}$, relative position table $P \in \mathbb{R}^{2k \times d}$ shared by all layers with $k = 512$, content projections $W_{q,c}, W_{k,c}, W_{v,c}$, position projections $W_{q,r}, W_{k,r}$
\Ensure attention output $H_o \in \mathbb{R}^{n \times d}$
\State $Q_c \gets H W_{q,c}$, $K_c \gets H W_{k,c}$, $V_c \gets H W_{v,c}$
\Changed \State $Q_r \gets P W_{q,r}$, $K_r \gets P W_{k,r}$
\Changed \State $\delta(i, j) \gets 0$ if $i - j \le -k$; $2k - 1$ if $i - j \ge k$; $i - j + k$ otherwise
\Changed \State $\tilde A_{ij} \gets Q_{c,i} K_{c,j}^\top + Q_{c,i} K_{r,\delta(i,j)}^\top + K_{c,j} Q_{r,\delta(j,i)}^\top$ for every $i, j$
\Changed \State $H_o \gets \mathrm{softmax}(\tilde A / \sqrt{3d})\, V_c$
\Return $H_o$
```

```algorithm
\caption{Masked language modelling with the enhanced mask decoder}
\Require corrupted token ids $x$ with masked positions $M$, $L$ encoder layers of Algorithm 1, absolute position table $E_{pos}$, prediction head of BERT
\Ensure the masked-token loss
\Changed \State $h^0 \gets \mathrm{LN}(E_{tok}[x])$, with no position embedding
\State $h^{L-1} \gets$ layers $1$ to $L - 1$ of Algorithm 1 on $h^0$
\Changed \State $z \gets h^{L-1} + E_{pos}[1..n]$
\Changed \For{two passes}
  \Changed \State $z \gets$ layer $L$ with query from $z$ and key and value from $h^{L-1}$
\EndFor
\State $L_{MLM} \gets \sum_{i \in M}$ cross-entropy of the prediction head on $z_i$ against the original $x_i$
\Return $L_{MLM}$
```
