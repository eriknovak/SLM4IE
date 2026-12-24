---
title: BPE-knockout
kind: algorithm
status: from-paper
summary: Byte-level BPE whose finished merge list is pruned afterwards; every merge that more often than not glues two morphemes together is removed, and the merges built on it take its parts instead.
variant_of: subword-tokenizers/byte-level-bpe
---

## Facts

- **Base unit**: UTF-8 bytes — each shown as one printable character, as in the predecessor
- **Chunk while training**: whole word — with the space before it, as in the predecessor
- **Picks next token by**: highest pair count — followed by a pruning pass that removes every merge whose blame ratio is at least one half
- **Encoding**: the pruned merges — replayed in their original priority, a merge joining all its parts at once; no lexicon
- **Needs lexicon**: once, after training — a word list cut at morpheme boundaries
- **Setting**: the blame threshold, one half in the paper; whether blame counts each reference word once or weights it by frequency, once in the paper
- **Vocabulary**: the predecessor's size less the knocked-out tokens, about 9 to 11% fewer in the paper
- **Round trip**: as the predecessor, since the byte symbols and the decoder are unchanged
- **Repeatable**: yes; the order in which merges are knocked out does not change the result
- **Export**: not a standard `tokenizer.json`, because a merge with more than two parts has no place in the HuggingFace BPE model; the paper's own package applies the pruned merges
- **Registry key**: none, the method has no backend in this project

## Sources

- **Paper**: BPE-knockout: Pruning Pre-existing BPE Tokenisers with Backwards-compatible Morphological Semi-supervision, Bauwens and Delobelle, NAACL 2024, doi:10.18653/v1/2024.naacl-long.324
- **Code**: the authors' package at github.com/bauwenst/BPE-knockout; nothing in this repository
- **Lexicon**: CELEX in the paper; here the Sloleks-derived cuts of `slm4ie/tokenizers/morphology.py` would serve
- **Paper vs code**: no code in this repository to compare

## Difference from predecessor

- **Line**: after line 11 of the training algorithm
- **Predecessor**: return a standard BPE model holding $S$, $V$ and $M$
- **Here**: blame every merge on the reference lexicon, knock out each merge with $R(m) \ge 1/2$, return the pruned tuple merges
- **Change**: a pruning pass guided by a morpheme lexicon follows training.
- **Effect**: Merges that glue morphemes together disappear, the merges above them take their parts, and the cuts fall on morpheme boundaries more often.

## Definition

For a merge $m$, let $N(m)$ be how many times it was applied while encoding
the reference words and $B(m)$ how many of those applications deleted a
boundary the reference keeps. The blame ratio is

$$R(m) = \frac{B(m)}{N(m)}$$

and a merge is knocked out when $R(m) \ge 1/2$. The threshold is a heuristic
the paper keeps fixed.

## Algorithm

```algorithm
\caption{Blame: choosing the merges to knock out}
\Require trained merges $M$ in priority order, reference words $W$ each cut at its morpheme boundaries
\Ensure the set $K$ of merges to remove
\State $N(m) \gets 0$ and $B(m) \gets 0$ for every merge $m$
\ForAll{words $w$ in $W$}
  \State encode $w$ by replaying $M$, and note for every deleted space which merge deleted it
  \ForAll{merges $m$ applied in $w$}
    \State $N(m) \gets N(m) + 1$
    \If{$m$ deleted a space that the reference cut of $w$ keeps}
      \State $B(m) \gets B(m) + 1$
    \EndIf
  \EndFor
\EndFor
\Return $K \gets \{m : B(m) / N(m) \ge 1/2\}$
```

```algorithm
\caption{Knockout: removing one token from the merge graph}
\Require vocabulary $V$, for every token its forming merge $M_i(t)$ and the merges $M_o(t)$ that consume it, the token $t$ to remove
\Ensure the graph without $t$
\If{$t$ has no forming merge}
  \Return the graph unchanged, $t$ is a byte symbol
\EndIf
\State $m_{old} \gets$ the one merge in $M_i(t)$, with parts $p_1, \dots, p_n$
\ForAll{parts $p_i$}
  \State remove $m_{old}$ from $M_o(p_i)$
\EndFor
\ForAll{merges $q$ in $M_o(t)$}
  \State replace $t$ among the parts of $q$ by $p_1, \dots, p_n$, keeping the priority of $q$
  \ForAll{parts $p_i$}
    \State add $q$ to $M_o(p_i)$
  \EndFor
\EndFor
\State remove $t$ from $V$, and empty $M_i(t)$ and $M_o(t)$
\Return the graph
```

```algorithm
\caption{Byte-tuple encoding}
\Require word $w$ as byte symbols, pruned merges $M'$ in priority order
\Ensure the tokens of $w$
\While{some merge in $M'$ matches adjacent symbols of $w$}
  \State apply the matching merge of highest priority, joining all of its parts into one symbol
\EndWhile
\Return the symbols of $w$
```
