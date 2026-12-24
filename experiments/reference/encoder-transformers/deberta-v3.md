---
title: DeBERTa V3
kind: algorithm
status: from-paper
summary: DeBERTa V2 trained as the discriminator of replaced token detection, with a half-depth generator whose token embeddings it shares while its own gradient is kept from them.
variant_of: encoder-transformers/deberta-v2
part_of:
couples_to: [{entry: subword-tokenizers/unigram, as: tokenizer}]
---

## Facts

- **Position encoding**: relative, bucketed — as in DeBERTa V2
- **Attention span**: every token attends to every token — as in BERT
- **Block normalisation**: post-norm — as in BERT
- **Activation**: GELU — as in BERT
- **Pretraining objective**: replaced token detection — a generator trained with masked language modelling on 15% of the tokens fills the masks, the discriminator classifies every token as original or replaced, loss $L_{MLM} + 50\, L_{RTD}$
- **Tokenizer**: SentencePiece — 128,000 pieces, the DeBERTa V2 vocabulary; mDeBERTa uses 250,000 pieces
- **Context length**: 512 tokens
- **Generator**: same width as the discriminator, half its depth
- **Embedding sharing**: the discriminator's table is the generator's, with the gradient stopped, plus a residual table started at zero; after training the two are added and saved
- **Sizes**: Base 12 layers, width 768, 86M backbone and 98M embedding parameters; Large 24 layers, width 1024, 304M backbone; Small 6 layers, width 768, 44M; XSmall 12 layers, width 384, 22M
- **Training data**: 160GB, the RoBERTa sources; mDeBERTa on the 2.5TB CC100 multilingual corpus
- **Optimizer**: AdamW with $\beta_1 = 0.9$, $\beta_2 = 0.98$, learning rate 6e-4 for Base and Small and 3e-4 for Large, warmup over 10,000 steps, linear decay
- **Training length**: 500,000 steps of 8,192 sequences
- **Convolution**: none in the released base and large models

## Sources

- **Paper**: DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing, He, Gao and Chen, ICLR 2023, arXiv:2111.09543
- **Paper**: ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators, Clark, Luong, Le and Manning, ICLR 2020, arXiv:2003.10555, the replaced token detection objective
- **Code**: none in this repository; the reference implementation is the `DebertaV2Model` of the HuggingFace transformers library for the released discriminator, and the authors' DeBERTa repository for the training loop
- **Paper vs code**: not checked; the project has no encoder code yet. The released HuggingFace models are the discriminators alone, with the summed embedding table.

## Difference from predecessor

- **Line**: Algorithm 2 of RoBERTa's lineage, the pretraining step, against Algorithm 1 here
- **Predecessor**: one encoder, trained to name the 15% masked tokens
- **Here**: a half-depth generator names the masked tokens and fills them in; the encoder is trained to tell original tokens from the replacements, at every position, with a shared embedding table whose gradient flows one way
- **Change**: replaced token detection in place of masked language modelling, with gradient-disentangled embedding sharing.
- **Effect**: Every token of every sequence trains the encoder, and the embedding table is shaped by the generator alone with a correction learned by the discriminator.

## Algorithm

```algorithm
\caption{One training step of replaced token detection with gradient-disentangled embedding sharing}
\Require a sequence $x$ of $n$ tokens, generator $G$ with parameters $\theta_G$ and embedding table $E_G$, discriminator $D$ with parameters $\theta_D$ and residual embedding table $E_\Delta$ started at zero, weight $\lambda = 50$
\Ensure updated $\theta_G$, $E_G$, $\theta_D$, $E_\Delta$
\State $\tilde x_G \gets x$ with 15% of its positions $M$ masked, replaced as in BERT
\State $L_{MLM} \gets \sum_{i \in M}$ cross-entropy of $G(\tilde x_G)_i$ against $x_i$
\State update $\theta_G$ and $E_G$ by the gradient of $L_{MLM}$
\Changed \State $\tilde x_D \gets x$ with each $x_i$, $i \in M$, replaced by a token sampled from the distribution $G(\tilde x_G)_i$, without gradient
\Changed \State $E_D \gets \mathrm{sg}(E_G) + E_\Delta$
\Changed \State $L_{RTD} \gets \sum_{i=1}^{n}$ binary cross-entropy of $D(\tilde x_D)_i$ against $\mathbb{1}[\tilde x_{D,i} \ne x_i]$, with $D$ embedding its input through $E_D$
\Changed \State update $\theta_D$ and $E_\Delta$ by the gradient of $\lambda L_{RTD}$
\Return after the last step, save $E_G + E_\Delta$ as the discriminator's embedding table
```
