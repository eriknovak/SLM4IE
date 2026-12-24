---
title: GLiNER2
kind: algorithm
status: from-paper
summary: GLiNER's span matching behind a schema prompt that composes entity types, classification labels and record fields in one input, with a count head for how many records to fill and a label head for classification, on a 2,048-token context.
variant_of: information-extraction/gliner
part_of:
couples_to: [{entry: encoder-transformers/deberta-v3, as: backbone}]
---

## Facts

- **Tasks**: any combination in one pass — of named entity recognition, single- and multi-label text classification, and record extraction with named fields
- **Prompt tokens**: `[P]` schema groups — each schema group is `( [P] name ( marker field … ) )`, with `[E]` before an entity type, `[C]` before a record field and `[L]` before a label; groups are joined by `[SEP_STRUCT]` and `[SEP_TEXT]` precedes the text; `[DESCRIPTION]`, `[EXAMPLE]` and `[OUTPUT]` introduce a description, an example and its answer inside a group
- **Span candidates**: every span — of at most 8 words, scored against every entity type and every stamped record field
- **Longest span**: 8 words
- **Scoring**: sigmoid dot product — GLiNER's, between the span vector and the marker vector; record fields are matched by the marker vector stamped with the record index; a label's logit is a classifier over its marker vector
- **Decoding**: greedy without overlap — spans above 0.5 kept greedily without overlap per type; a count head picks the number of records from 0 to 19 and each field takes its best span, or every span above threshold for a list field; single-label classification takes the argmax, multi-label keeps labels above 0.5
- **Backbone**: DeBERTa-v3 — DeBERTa-v3-base for the base model, mDeBERTa-v3-base for the multilingual one
- **Context length**: 2,048 tokens
- **Training data**: 254,334 examples — 135,698 real texts annotated by GPT-4o and 118,636 synthetic
- **Training**: binary cross-entropy over span and field pairs with half the negatives masked at random, cross-entropy over the record count, binary cross-entropy over label logits; AdamW at 1e-5 for the encoder and 2e-5 for the heads, weight decay 0.01, 1,000 warmup steps, gradient clipping at 1, 5 epochs
- **Sizes**: base 205M, multilingual about 300M parameters

## Sources

- **Paper**: GLiNER2: An Efficient Multi-Task Information Extraction System with Schema-Driven Interface, Zaratiana, Pasternak, Boyd, Hurn-Maloney and Lewis, 2025, arXiv:2507.18546
- **Code**: none in this repository; the reference implementation is the gliner2 package of the fastino-ai/GLiNER2 repository, version 2.1.0 read for this entry: processor.py builds the prompt, models/span/model.py holds the span grid, the count head and the losses, layers.py the span marker and the count stamping
- **Model**: fastino/gliner2-base-v1 and fastino/gliner2-multi-v1 on the Hugging Face hub; the width of 8 and the count layer above are read from their configuration
- **Paper vs code**: not checked against project code. The paper writes the prompt as `[P] name ( [E] e … ) [SEP] text`; the code wraps each group in parentheses, joins groups with `[SEP_STRUCT]`, closes the prompt with `[SEP_TEXT]`, and lowercases the text. The paper says the count is a classification over 0 to 19; the code clamps the gold count to 19 and stamps records with learned position embeddings through a GRU and a two-layer transformer. The paper gives one learning rate for task layers; the code also masks half of the negative span pairs in the structure loss.

## Difference from predecessor

- **Line**: 1 and 4 to 11 of Algorithm 1 against GLiNER's Algorithm 1
- **Predecessor**: one prompt of type names, every span of at most 12 words scored against every type, greedy decoding
- **Here**: a prompt of bracketed schema groups with four marker tokens, every span of at most 8 words scored against type and stamped field vectors, a count head and a label head beside the span scores
- **Change**: a schema prompt, record extraction with a predicted count, and classification, in one pass.
- **Effect**: One model answers an entity, a classification and a record request together, and the output is structured rather than a flat list of spans.

## Algorithm

```algorithm
\caption{GLiNER2 inference: one forward pass over a composed schema}
\Require words $w_1, \dots, w_N$, schema groups $g_1, \dots, g_G$ each with a name and fields $f_{g,1}, \dots, f_{g,k}$, encoder $E$, span width $K = 8$
\Ensure entities per type, filled records per record type, labels per classification task
\Changed \State $x \gets \mathrm{group}(g_1)\, [\mathrm{SEP\_STRUCT}] \dots \mathrm{group}(g_G)\, [\mathrm{SEP\_TEXT}]\, w_1 \dots w_N$, with $\mathrm{group}(g) = (\, [\mathrm{P}]\ \mathrm{name}\ (\, \mu\ f_{g,1} \dots \mu\ f_{g,k} \,)\,)$ and $\mu$ one of $[\mathrm{E}]$, $[\mathrm{C}]$, $[\mathrm{L}]$
\State $H \gets E(x)$; $p_g \gets$ the vector at the $[\mathrm{P}]$ of group $g$; $u_{g,k} \gets$ the vector at its $k$-th field marker; $h_i \gets$ the vector at the first subword of $w_i$
\ForAll{entity groups $g$}
  \State score every span $(i, j)$ with $j - i < K$ against every $u_{g,k}$ as GLiNER's Algorithm 1, lines 4 to 12
\EndFor
\Changed \ForAll{record groups $g$}
  \Changed \State $n \gets \arg\max_{c \in 0..19} \mathrm{MLP}_c(p_g)$
  \Changed \State $u^{(r)}_{g,k} \gets T(\mathrm{GRU}(e_r, u_{g,k}) + u_{g,k})$ for $r = 1..n$, with $e_r$ a learned embedding of the record index and $T$ a small transformer
  \Changed \State record $r$, field $k \gets$ the span with the highest $\sigma(s_{ij} \cdot u^{(r)}_{g,k})$, or every span above $0.5$ for a list field
\EndFor
\Changed \ForAll{classification groups $g$}
  \Changed \State $z_{g,k} \gets \mathrm{MLP}_l(u_{g,k})$; single-label: the $k$ with the largest $z$; multi-label: every $k$ with $\sigma(z_{g,k}) > 0.5$
\EndFor
\Return the entities, records and labels
```
