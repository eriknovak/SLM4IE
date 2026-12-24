---
title: Morfessor pre-tokenization
kind: algorithm
status: from-paper
summary: Every word is first cut into morph-like pieces by Morfessor, a segmenter that learns from the word list alone; BPE or Unigram then trains and encodes inside those pieces, so no token spans a learned boundary.
---

## Facts

- **Base unit**: Unicode characters — Morfessor cuts characters, and the inner tokenizer may start from characters or bytes
- **Chunk while training**: a Morfessor morph — for every word
- **Picks next token by**: the inner tokenizer's rule — inside each morph, highest pair count for BPE or likelihood for Unigram
- **Encoding**: Morfessor's cut, then the inner tokenizer — Morfessor's most probable cut of the word, then the inner tokenizer inside each morph; or the distilled bigram model alone
- **Needs lexicon**: no — Morfessor learns from the distinct words of the corpus
- **Setting**: Morfessor's corpus weight, which trades fewer and longer morphs against more and shorter ones; how word counts are dampened, the paper keeps the defaults; the inner vocabulary size
- **Repeatable**: only with a fixed seed; Morfessor visits the words in a random order each pass
- **Export**: no standard file; a Morfessor model plus the inner tokenizer, or the bigram model after distillation
- **Registry key**: none, the method has no backend in this project

## Sources

- **Paper**: Lexically Grounded Subword Segmentation, Libovický and Helcl, EMNLP 2024, arXiv:2406.13560
- **Paper**: Morfessor 2.0: Python Implementation and Extensions for Morfessor Baseline, Virpioja, Smit, Grönroos and Kurimo, Aalto University 2013, ISBN 978-952-60-5501-5
- **Paper**: Unsupervised models for morpheme segmentation and morphology learning, Creutz and Lagus, ACM TSLP 2007, doi:10.1145/1187415.1187418
- **Code**: the Morfessor package at github.com/aalto-speech/morfessor and the authors' segmenter at github.com/ufal/legros; nothing in this repository
- **Paper vs code**: no code in this repository to compare

## Definition

Morfessor Baseline scores a lexicon of morphs $\Lambda$ with a cut for every
word by

$$\text{cost}(\Lambda) = L(\Lambda) + \alpha\, C(\Lambda)$$

where $L$ is the cost of writing the lexicon, the letters of every morph plus a
prior on how the counts are shared out, and $C$ is the cost of writing the
corpus as morphs, $-\sum_m f(m) \log \frac{f(m)}{N}$ with $f(m)$ the count of
morph $m$ and $N$ the total of all morph counts and word ends. The corpus
weight $\alpha$ is the one dial: a larger value makes every morph use cheap to
write and so yields fewer, longer morphs.

## Algorithm

```algorithm
\caption{Morfessor Baseline training by recursive splitting}
\Require distinct words $w$ with counts $f(w)$, corpus weight $\alpha$
\Ensure morph lexicon $\Lambda$ with counts, a cut for every word
\State $\Lambda \gets$ every word as one morph
\While{the last pass lowered the cost by more than a small share of the word count}
  \ForAll{words $w$ in random order}
    \State remove the morphs of $w$ from the counts
    \State score no cut and every cut position of $w$ by the cost with the two halves added
    \If{some cut scores at or below no cut}
      \State keep the best cut, add both halves with the count of $w$, and repeat from line 4 on each half
    \Else
      \State add $w$ back as one morph
    \EndIf
  \EndFor
\EndWhile
\Return $\Lambda$ and the cuts
```

```algorithm
\caption{Encoding with Morfessor pre-tokenization}
\Require text $t$, morph lexicon $\Lambda$ with counts, inner tokenizer trained on morphs
\Ensure the tokens of $t$
\State split $t$ into words and punctuation
\ForAll{words $w$}
  \State cut $w$ into the sequence of lexicon morphs with the lowest total cost, where a morph costs $\log N - \log(f(m) + \delta)$ and a string outside the lexicon is allowed at a smoothing count $\delta$
  \ForAll{morphs $m$ of $w$}
    \State cut $m$ with the inner tokenizer
  \EndFor
\EndFor
\Return every token in order
```
