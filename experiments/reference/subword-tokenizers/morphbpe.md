---
title: MorphBPE
kind: algorithm
status: checked
summary: Character BPE that may not join two characters across a morpheme boundary while it trains; encoding afterwards is ordinary BPE.
variant_of: subword-tokenizers/character-bpe
---

## Facts

- **Base unit**: Unicode characters
- **Chunk while training**: morpheme — for a word in the lexicon, whole word otherwise
- **Picks next token by**: highest pair count — a tie going to the pair that sorts last
- **Encoding**: standard BPE merges — no lexicon
- **Needs lexicon**: training only
- **Setting**: vocabulary size, which includes the special tokens
- **Repeatable**: yes, training has no random step
- **Export**: a standard `tokenizer.json`, loaded as a fast tokenizer
- **Registry key**: `morphbpe`

## Sources

- **Paper**: MorphBPE: A Morpho-Aware Tokenizer Bridging Linguistic Complexity for Efficient LLM Training Across Morphologies, arXiv:2502.00894
- **Code**:
  - `slm4ie/tokenizers/backends/morph_bpe.py`
  - `slm4ie/tokenizers/bpe_core.py`
  - `slm4ie/tokenizers/backends/_hf_base.py`
- **Lexicon**: `slm4ie/tokenizers/morphology.py`
- **Paper vs code**:
  - The paper does not say what happens to a word without a segmentation. The code keeps it whole.
  - The paper's pseudocode speaks of byte pairs but starts from characters. The code works on characters.
  - The paper does not say how a tie between two pairs is broken. The code takes the pair that sorts last.

## Difference from predecessor

- **Line**: 3
- **Predecessor**: $(c_1) \gets (w)$
- **Here**: $(c_1, \dots, c_k) \gets L(w)$ if $w \in L$, otherwise $(w)$
- **Change**: pairs are counted inside morphemes, not inside whole words.
- **Effect**: An ending is never joined to its stem during training, so the vocabulary fills with stems and endings.

## Algorithm

```algorithm
\caption{MorphBPE training}
\Require corpus $D$, morpheme lexicon $L$, vocabulary size $B$, special tokens $S$
\Ensure vocabulary $V$, ordered merges $M$
\State $f(w) \gets$ count of each word $w$ in $D$ \Comment{`slm4ie/tokenizers/backends/morph_bpe.py:53-55`}
\ForAll{words $w$}
  \Changed \State $(c_1, \dots, c_k) \gets L(w)$ if $w \in L$, otherwise $(w)$ \Comment{`slm4ie/tokenizers/backends/morph_bpe.py:59-60`}
  \State add $f(w)$ to $f(c_i)$ for every $i$ \Comment{`slm4ie/tokenizers/backends/morph_bpe.py:61-62`}
\EndFor
\State $V \gets$ sorted characters of all chunks, $M \gets ()$ \Comment{`slm4ie/tokenizers/bpe_core.py:116-117`}
\State $n(a, b) \gets \sum_c f(c)$ times the places where $a$ is followed by $b$ inside $c$ \Comment{`slm4ie/tokenizers/bpe_core.py:120-123`}
\While{$|V| < B - |S|$ and some pair has a count} \Comment{`slm4ie/tokenizers/bpe_core.py:126`}
  \State $(a^*, b^*) \gets$ the pair with the highest $n$ \Comment{`slm4ie/tokenizers/bpe_core.py:127`}
  \State join $a^* b^*$ in every chunk that holds it, and update $n$ \Comment{`slm4ie/tokenizers/bpe_core.py:129-135`}
  \State append $(a^*, b^*)$ to $M$, add the joined symbol to $V$ \Comment{`slm4ie/tokenizers/bpe_core.py:138-141`}
\EndWhile
\Return a standard BPE model holding $S$, $V$ and $M$ \Comment{`slm4ie/tokenizers/backends/_hf_base.py:118`}
```

```algorithm
\caption{BPE encoding, shared with Character BPE}
\Require text $t$, vocabulary $V$, ordered merges $M$
\Ensure the tokens of $t$
\State normalise $t$ to the composed Unicode form \Comment{`slm4ie/tokenizers/backends/_hf_base.py:119`}
\State split $t$ into words and runs of punctuation \Comment{`slm4ie/tokenizers/backends/_hf_base.py:120`}
\ForAll{pieces $p$}
  \State $s \gets$ characters of $p$, a character outside $V$ becoming the unknown token
  \While{some adjacent pair of $s$ is in $M$}
    \State join the adjacent pair that comes earliest in $M$
  \EndWhile
\EndFor
\Return every $s$ in order \Comment{`slm4ie/tokenizers/backends/_hf_base.py:42`}
```
