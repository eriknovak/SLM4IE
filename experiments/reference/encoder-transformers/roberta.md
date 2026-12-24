---
title: RoBERTa
kind: algorithm
status: from-paper
summary: BERT's encoder unchanged, retrained with a fresh mask on every pass, full sentences packed across document boundaries, no next-sentence prediction, a byte-level BPE vocabulary, and ten times the data at a batch of 8,000 sequences.
variant_of: encoder-transformers/bert
part_of:
couples_to: [{entry: subword-tokenizers/byte-level-bpe, as: tokenizer}]
---

## Facts

- **Position encoding**: learned absolute — as in BERT
- **Attention span**: every token attends to every token — as in BERT
- **Block normalisation**: post-norm — as in BERT
- **Activation**: GELU — as in BERT
- **Pretraining objective**: masked language modelling — on 15% of the tokens with a fresh mask on every pass; no next-sentence prediction
- **Tokenizer**: byte-level BPE — 50,000 pieces, the GPT-2 vocabulary
- **Context length**: 512 tokens — every training step at full length
- **Input**: full sentences taken in order across document boundaries up to 512 tokens, a separator between documents, one segment for all tokens
- **Sizes**: Base and Large as in BERT, 125M and 355M parameters with the larger vocabulary
- **Training data**: BookCorpus and Wikipedia 16GB, CC-News 76GB, OpenWebText 38GB, Stories 31GB, in all over 160GB
- **Optimizer**: Adam with $\beta_2 = 0.98$ and $\epsilon = 10^{-6}$ for stability at the large batch, peak learning rate 6e-4 for Base and 4e-4 for Large, warmup over 30,000 and 24,000 steps, linear decay, weight decay 0.01
- **Training length**: 500,000 steps of 8,000 sequences of 512 tokens, about two trillion tokens seen

## Sources

- **Paper**: RoBERTa: A Robustly Optimized BERT Pretraining Approach, Liu et al., 2019, arXiv:1907.11692
- **Paper**: Language Models are Unsupervised Multitask Learners, Radford et al., 2019, whose byte-level BPE vocabulary RoBERTa reuses
- **Code**: none in this repository; the reference implementation is the `RobertaModel` of the HuggingFace transformers library and the `roberta` model of fairseq
- **Paper vs code**: not checked; the project has no encoder code yet

## Difference from predecessor

- **Line**: 1 to 3 and the return of Algorithm 1, against lines 1 to 3 and 9 of BERT's Algorithm 2
- **Predecessor**: two segments, half of them unrelated, a mask drawn once when the corpus is prepared, and the sum of the masked-token and next-sentence losses
- **Here**: full sentences packed across documents, a mask drawn each time the sequence is fed, and the masked-token loss alone
- **Change**: dynamic masking, full-sentence packing, no next-sentence prediction, a byte-level BPE vocabulary, and ten times the data at a batch of 8,000.
- **Effect**: Every pass over the data shows a different masking, every input is 512 tokens of real text, and the encoder itself is untouched.

## Algorithm

```algorithm
\caption{RoBERTa pretraining example: dynamic masking over packed full sentences}
\Require a stream of documents, byte-level BPE vocabulary $V$ of 50,000 pieces, maximum length $T = 512$
\Ensure one input sequence and its masked-token targets
\Changed \State take full sentences in order from the stream until $T$ tokens are reached; when a document ends, add a separator token and continue with the next document
\Changed \State $x \gets$ `<s>` sentences `</s>`, with one segment id for every token
\Changed \State $M \gets$ 15% of the token positions of $x$, drawn at random now, each time $x$ is fed to the model
\ForAll{$i \in M$}
  \State with probability $0.8$ replace $x_i$ by `<mask>`; with $0.1$ by a random token of $V$; with $0.1$ keep $x_i$
\EndFor
\State $h \gets$ the BERT encoder (BERT, Algorithm 1) on $x$
\State $L_{MLM} \gets \sum_{i \in M}$ cross-entropy of the prediction head against the original $x_i$
\Changed \Return $L_{MLM}$
```
