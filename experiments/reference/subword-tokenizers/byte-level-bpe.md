---
title: Byte-level BPE
kind: algorithm
status: checked
summary: Character BPE run over the bytes of the text instead of its characters, with the space before a word kept as part of the word.
variant_of: subword-tokenizers/character-bpe
---

## Facts

- **Base unit**: UTF-8 bytes — each shown as one printable character
- **Chunk while training**: whole word — with the space before it
- **Picks next token by**: highest pair count — a tie going to the pair whose symbols entered the vocabulary first
- **Encoding**: standard BPE merges — no lexicon
- **Needs lexicon**: no
- **Setting**: vocabulary size, which includes the special tokens and the 256 byte symbols
- **Unknown token**: none, every character is spelled from its bytes
- **Round trip**: decoding returns the exact text, spaces included
- **Repeatable**: yes, training has no random step
- **Export**: a standard `tokenizer.json`, loaded as a fast tokenizer
- **Registry key**: `bpe`

## Sources

- **Paper**: Language Models are Unsupervised Multitask Learners, Radford et al., OpenAI, 2019, section 2.2
- **Paper**: Neural Machine Translation with Byte-Level Subwords, arXiv:1909.03341, which names the method and studies it on its own
- **Code**:
  - `slm4ie/tokenizers/backends/hf_bpe.py`
  - `slm4ie/tokenizers/backends/_hf_base.py`
- **Paper vs code**:
  - The report cuts text with one pattern that keeps letters, digits and punctuation apart and attaches the space before a word to it. The code uses the same pattern through the byte-level pre-tokenizer of the HuggingFace `tokenizers` library.
  - The report puts no space before the first word of a text, so that word is a different symbol from the same word inside a text. The code adds the space, so every word at the start of a line is spelled like one inside it.
  - The report has one special token. The code adds the sweep's five and counts them toward the vocabulary size.
  - The report does not say how a tie between equally frequent pairs is broken. The code takes the pair whose symbols entered the vocabulary first. The example script checks this on five ties.
  - The merge loop itself runs inside the HuggingFace `tokenizers` library. The code sets its inputs and reads its output, so the loop lines cite no project code, and the example script checks each learned merge against a replay of the pair counts.
  - The report returns tokens only. The code also returns the span of text each token covers, with the space before a word left out, which is what the morpheme metrics read.

## Difference from predecessor

- **Line**: 1 and 5
- **Predecessor**: words are counted after normalising the text and splitting it into words and punctuation, and $V$ starts from the characters seen
- **Here**: words keep the space before them and are written as their bytes, and $V$ starts from the 256 byte symbols
- **Change**: the symbols are bytes, and the space before a word is part of it.
- **Effect**: Every character can be spelled, so there is no unknown token, and a piece knows whether it begins a word.

## Algorithm

```algorithm
\caption{Byte-level BPE training}
\Require corpus $D$, vocabulary size $B$, special tokens $S$
\Ensure vocabulary $V$, ordered merges $M$
\Changed \State $f(w) \gets$ count of each word $w$ in $D$, each word keeping the space before it and written as its byte symbols \Comment{`slm4ie/tokenizers/backends/hf_bpe.py:40`}
\ForAll{words $w$}
  \State $(c_1) \gets (w)$
  \State add $f(w)$ to $f(c_1)$
\EndFor
\Changed \State $V \gets S$ followed by the 256 byte symbols, $M \gets ()$ \Comment{`slm4ie/tokenizers/backends/hf_bpe.py:45`}
\State $n(a, b) \gets \sum_c f(c)$ times the places where $a$ is followed by $b$ inside $c$
\While{$|V| < B$ and some pair has a count} \Comment{`slm4ie/tokenizers/backends/hf_bpe.py:42-43`}
  \State $(a^*, b^*) \gets$ the pair with the highest $n$, a tie going to the pair whose symbols entered $V$ first
  \State join $a^* b^*$ in every chunk that holds it, and update $n$
  \State append $(a^*, b^*)$ to $M$, add the joined symbol to $V$
\EndWhile
\Return a standard BPE model holding $S$, $V$ and $M$, with a byte-level decoder \Comment{`slm4ie/tokenizers/backends/hf_bpe.py:41-49`}
```

```algorithm
\caption{Byte-level BPE encoding}
\Require text $t$, vocabulary $V$, ordered merges $M$
\Ensure the tokens of $t$, each with the span of $t$ it covers
\Changed \State put a space before $t$ and split it into words, numbers and runs of punctuation, each keeping its space \Comment{`slm4ie/tokenizers/backends/hf_bpe.py:40`}
\Changed \State write every piece as its byte symbols
\ForAll{pieces $p$}
  \State $s \gets$ the byte symbols of $p$
  \While{some adjacent pair of $s$ is in $M$}
    \State join the adjacent pair that comes earliest in $M$
  \EndWhile
\EndFor
\Return every $s$ in order, each with the span of $t$ it covers \Comment{`slm4ie/tokenizers/backends/_hf_base.py:54-55`}
```
