---
title: GLiNER
kind: algorithm
status: from-paper
summary: Entity type names and the text go through one bidirectional encoder, every span of up to 12 words is scored against every type name by a sigmoid dot product, and the spans above 0.5 are kept greedily without overlap.
variant_of:
part_of:
couples_to: [{entry: encoder-transformers/deberta-v3, as: backbone}]
---

## Facts

- **Tasks**: named entity recognition — flat or nested, with any type names given at inference
- **Prompt tokens**: `[ENT]` before each type name — and `[SEP]` before the text in the paper; `<<ENT>>` and `<<SEP>>` in the released models
- **Span candidates**: every span — whose first and last word lie in the text and whose width is at most 12 words, scored against every type
- **Longest span**: 12 words
- **Scoring**: sigmoid dot product — of the span vector and the type vector; the span vector is the projected first-word and last-word vectors joined, the type vector is the projected marker vector
- **Decoding**: greedy without overlap — candidates above 0.5 sorted by score, kept greedily without overlap; the nested mode allows a span fully inside another
- **Backbone**: DeBERTa-v3 — small, base or large for English; mDeBERTa-v3-base for the multilingual model; the span and type projections are 512 wide
- **Context length**: 384 subword tokens — in the released models, prompt included
- **Training data**: Pile-NER — 44,889 passages with 240k spans of 13k types, annotated by GPT-3.5 over the Pile
- **Training**: at most 25 types per example after adding negatives, types shuffled and dropped at random, binary cross-entropy over every span and type pair, AdamW at 1e-5 for the encoder and 5e-5 for the rest, 30,000 steps with 10% warmup and cosine decay, dropout 0.4
- **Sizes**: small 50M, medium 90M, large 300M, multilingual 209M parameters

## Sources

- **Paper**: GLiNER: Generalist Model for Named Entity Recognition using Bidirectional Transformer, Zaratiana, Tomeh, Holat and Charnois, NAACL 2024, arXiv:2311.08526
- **Paper**: DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing, He, Gao and Chen, 2021, arXiv:2111.09543, the backbone
- **Code**: none in this repository; the reference implementation is the gliner package of the urchade/GLiNER repository, version 0.2.29 read for this entry: data_processing/processor.py builds the prompt, modeling/span_rep.py holds the span marker, modeling/base.py the scoring and loss, decoding/decoder.py the greedy search
- **Code**: `slm4ie/data/tasks/converters/spans.py` writes the GLiNER-style task rows this project evaluates on; `slm4ie/data/schema.py:202-214` fixes their shape
- **Model**: urchade/gliner_multi-v2.1 on the Hugging Face hub, the multilingual release; its configuration gives the width, length and markers above
- **Paper vs code**: not checked against project code. Three differences against the released package. The paper names the markers `[ENT]` and `[SEP]`; the code uses `<<ENT>>` and `<<SEP>>`. The paper builds a span vector by one feed-forward layer over the joined end vectors; the default span mode projects each end separately, joins them, applies ReLU and projects once more. The paper trains with binary cross-entropy; the code's default is focal loss, which reduces to binary cross-entropy at its default settings, with half of the negative span and type pairs dropped from the loss at random.

## Algorithm

```algorithm
\caption{GLiNER inference: type names and text through one encoder, every span scored against every type}
\Require words $w_1, \dots, w_N$, type names $t_1, \dots, t_M$, encoder $E$, span width $K = 12$, threshold $\tau = 0.5$
\Ensure a set $R$ of typed, non-overlapping spans $(i, j, m)$
\State $x \gets [\mathrm{ENT}]\, t_1 \, \dots \, [\mathrm{ENT}]\, t_M \, [\mathrm{SEP}]\, w_1 \, \dots \, w_N$
\State $H \gets E(x)$; $p_m \gets$ the vector at the $m$-th $[\mathrm{ENT}]$; $h_i \gets$ the vector at the first subword of $w_i$
\State $q_m \gets \mathrm{FFN}_t(p_m)$ for every type $m$
\ForAll{$(i, j)$ with $1 \le i \le j \le \min(i + K - 1, N)$}
  \State $s_{ij} \gets \mathrm{FFN}_o(\mathrm{ReLU}(\mathrm{FFN}_s(h_i) \oplus \mathrm{FFN}_e(h_j)))$
  \State $\phi(i, j, m) \gets \sigma(s_{ij} \cdot q_m)$ for every type $m$
\EndFor
\State $C \gets \{(i, j, m) : \phi(i, j, m) > \tau\}$, sorted by $\phi$ descending
\State $R \gets \emptyset$
\ForAll{$(i, j, m) \in C$}
  \If{no span in $R$ overlaps $[i, j]$}
    \State $R \gets R \cup \{(i, j, m)\}$
  \EndIf
\EndFor
\Return $R$
```

```algorithm
\caption{GLiNER training: one batch}
\Require examples $(w, G)$ with gold spans $G \subseteq \{(i, j, m)\}$, the types of the other examples in the batch, limits of 25 types per example
\Ensure updated encoder and projection weights
\State for each example, take its gold types, add negative types drawn from the batch at a ratio of at most 1 to 1, shuffle, drop some at random, and cut to 25
\State compute $\phi(i, j, m)$ for every span and type pair as Algorithm 1, lines 1 to 6
\State $y(i, j, m) \gets 1$ if $(i, j, m) \in G$ else $0$
\State $L \gets -\sum_{(i, j, m)} \big[\, y \log \phi + (1 - y) \log (1 - \phi) \,\big]$
\Return one AdamW step on $L$, at $10^{-5}$ for the encoder and $5 \cdot 10^{-5}$ for the projections
```
