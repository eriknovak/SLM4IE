---
title: Which tokenizer should a small Slovene language model use?
slug: tokenizer-choice-slovenian
short: Slovene tokenizer choice
why: The project must choose its tokenizer before it pretrains its models, since the tokenizer is fixed for the life of a model.
status: open
planned:
  - slug: metric-redundancy-slovenian
    short: Metric redundancy
    title: Which tokenizer metrics carry information the others do not, across the vocabulary sweep?
    category: validation
    builds_on: [morph-metrics-slovenian]
  - slug: morph-table-slovenian
    short: Morph table retrain
    title: Do MorphBPE and MorphPiece, trained on the Sloleks 3.2 split, cut words closer to morphemes without losing compression?
    category: methods
    builds_on: [morph-gold-slovenian]
  - slug: bpe-pruning-slovenian
    short: Intermediate token pruning
    title: Does dropping BPE tokens that only serve as steps to longer ones free vocabulary for stems and endings at the same compression?
    category: methods
    ticket: "#23"
    builds_on: [morph-metrics-slovenian]
  - slug: stem-protection-slovenian
    short: Stem protection
    title: Does keeping the stem one symbol during BPE training, with the ending free to merge, beat forbidding every merge across a morpheme boundary?
    category: methods
    ticket: "#24"
    builds_on: [morph-table-slovenian]
  - slug: tokenizer-downstream-slovenian
    short: Tokenizer and model scores
    title: Do the tokenizer metrics predict how well a small Slovene encoder pretrained with each tokenizer does on Slovene benchmarks, at proxy scale with the architecture the encoder comparison picks?
    category: validation
    ticket: "#49"
    builds_on: [morph-gold-slovenian, encoder-architecture-slovenian]
---

# Which tokenizer should a small Slovene language model use?

## Question

Slovene is morphologically rich: a noun inflects for six cases in three numbers, and the ending carries case, number and gender. A tokenizer that cuts words into pieces by frequency alone may split stems and endings at arbitrary points. The question is whether a small Slovene model needs a tokenizer changed for this, or whether an existing algorithm is already good enough or best. The project needs the answer before it pretrains its models, since the tokenizer is fixed for the life of a model. An answer names the algorithm and the vocabulary size, rests on metrics shown to measure what they claim, and is checked against the scores of small models trained with the candidates.

## What we now believe

- **The morphological gold does not decide which tokenizer looks best, but the set of scored forms does.** The stem-ending split of the Sloleks authors and the project's corrected heuristic rank the 24 tokenizers alike [morph-gold-slovenian:F1]. Scoring only the manually checked forms reorders them, because the manual forms hold fewer nouns and the word classes rank the tokenizers apart [morph-gold-slovenian:F2]. Every morph score is therefore reported on the manual forms first, and per word class beside the pooled score.
- **Figure**: ![Kendall's τ with its bootstrap interval and its bar for every pair of tokenizer rankings: the two golds agree above their bar, the manual and all-forms rankings fall below theirs](morph-gold-slovenian/figures/sweep-rank-agreement-by-ranking-pair.svg)
- **Unigram cuts closest to the Sloleks morphemes and is the one algorithm still gaining at 128k, while compression improves for every algorithm.** Compression and Morph-Edit-Distance have not levelled off for any of the six algorithms by 128k, and morpheme-boundary F1 still rises there for Unigram alone [morph-gold-slovenian:F3]. None of four newer morph metrics levels off by 128k either, and they disagree on whether a larger vocabulary helps [morph-metrics-slovenian:F4].
- **Four newer morph metrics tell apart tokenizers that boundary F1 scores alike, but mostly by repeating boundary F1 across algorithms and vocabulary size within one.** Paradigm consistency, stem integrity, ending integrity and frequency-weighted boundary F1 pass the pre-registered test [morph-metrics-slovenian:F1]. Among tokenizers of one size they rank the algorithms much as boundary F1 does, and within an algorithm they order the sizes as tokens per form does [morph-metrics-slovenian:F2]. They join the sweep report, but whether they add anything is left to the model scores.
- **Figure**: ![Kendall's τ-b of each of the four candidate metrics with boundary F1 and with tokens per form over 21 tokenizers, all below the 0.9 bar](morph-metrics-slovenian/figures/rank-agreement-by-metric.svg)

## Threads

- **Trust in the morphological gold**: whether the gold that defines a correct morpheme cut changes which tokenizer looks best — [morph-gold-slovenian:H1], [morph-gold-slovenian:H2]
  - **Standing**: in part, [morph-gold-slovenian:F1], [morph-gold-slovenian:F2]
- **Metrics beyond boundary F1**: whether other morph metrics separate tokenizers that morpheme-boundary F1 scores alike — [morph-metrics-slovenian:H1], [morph-metrics-slovenian:H2], [morph-metrics-slovenian:H3], [morph-metrics-slovenian:H4], [morph-metrics-slovenian:Q2]
  - **Standing**: in part, [morph-metrics-slovenian:F1], [morph-metrics-slovenian:F2]
- **Vocabulary size**: which metrics still improve as the vocabulary grows, and where each levels off for Slovene — [morph-gold-slovenian:Q1], [morph-metrics-slovenian:Q1]
  - **Standing**: in part, [morph-gold-slovenian:F3], [morph-metrics-slovenian:F4]

## Open

- whether tokenizers cut lexemes unseen in training worse once seen and unseen forms are matched for length, since unseen words are also cut into more tokens — not yet planned: a follow-up on morph-metrics-slovenian
- whether the automatic noun rows of Sloleks 3.2 carry errors that move a ranking, since nouns are the class where the manual and the all-forms rankings agree least — not yet planned: an audit of the lexicon
- which metrics are redundant — answered by metric-redundancy-slovenian
- whether the morphological algorithms improve once trained on a correct table — answered by morph-table-slovenian
- whether a changed BPE training rule helps Slovene — answered by bpe-pruning-slovenian and stem-protection-slovenian
- whether any tokenizer metric predicts model quality, starting on the 24 tokenizers of the gold experiment, with the tokenizers of bpe-pruning-slovenian and stem-protection-slovenian joining as later arms — answered by tokenizer-downstream-slovenian
- whether freezing the embeddings of some tokens, such as rare tokens or tokens with a single meaning, speeds up pretraining without losing model quality — not yet planned: a follow-up on the models of tokenizer-downstream-slovenian
