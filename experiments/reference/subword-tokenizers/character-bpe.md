---
title: Character BPE
kind: algorithm
status: checked
summary: Joins the most frequent pair of adjacent characters inside words, again and again, until the vocabulary is full.
---

## Facts

- **Base unit**: Unicode characters
- **Chunk while training**: whole word
- **Picks next token by**: highest pair count — a tie going to the pair whose symbols entered the vocabulary first
- **Encoding**: standard BPE merges — no lexicon
- **Needs lexicon**: no
- **Setting**: vocabulary size, which includes the special tokens; the characters seen in training are always kept in full, even when they alone exceed it
- **Repeatable**: yes, training has no random step
- **Export**: a standard `tokenizer.json`, loaded as a fast tokenizer
- **Registry key**: `charbpe`

## Sources

- **Paper**: Neural Machine Translation of Rare Words with Subword Units, arXiv:1508.07909
- **Code**:
  - `slm4ie/tokenizers/backends/char_bpe.py`
  - `slm4ie/tokenizers/backends/_hf_base.py`
- **Paper vs code**:
  - The paper ends every word with a marker `</w>`, so a piece at the end of a word is a different symbol from the same letters inside a word. The code adds no marker, so one piece serves both positions.
  - The paper's listing breaks a tie between equally frequent pairs by whichever the dictionary yields first, which it does not fix. The code takes the pair whose symbols entered the vocabulary first. The example script checks this on three ties.
  - The paper counts words split on whitespace. The code first normalises the text and separates runs of punctuation from words.
  - The paper has no special tokens. The code counts them toward the vocabulary size, and it keeps every character seen in training even when the characters alone exceed the size.
  - The merge loop itself runs inside the HuggingFace `tokenizers` library. The code sets its inputs and reads its output, so the loop lines cite no project code, and the example script checks each learned merge against a replay of the pair counts.

## Algorithm

```algorithm
\caption{Character BPE training}
\Require corpus $D$, vocabulary size $B$, special tokens $S$
\Ensure vocabulary $V$, ordered merges $M$
\State $f(w) \gets$ count of each word $w$ in $D$, after normalising $D$ and splitting it into words and runs of punctuation \Comment{`slm4ie/tokenizers/backends/char_bpe.py:39-40`}
\ForAll{words $w$}
  \State $(c_1) \gets (w)$
  \State add $f(w)$ to $f(c_1)$
\EndFor
\State $V \gets S$ followed by the sorted characters of all chunks, $M \gets ()$ \Comment{`slm4ie/tokenizers/backends/char_bpe.py:43`}
\State $n(a, b) \gets \sum_c f(c)$ times the places where $a$ is followed by $b$ inside $c$
\While{$|V| < B$ and some pair has a count} \Comment{`slm4ie/tokenizers/backends/char_bpe.py:42`}
  \State $(a^*, b^*) \gets$ the pair with the highest $n$, a tie going to the pair whose symbols entered $V$ first
  \State join $a^* b^*$ in every chunk that holds it, and update $n$
  \State append $(a^*, b^*)$ to $M$, add the joined symbol to $V$
\EndWhile
\Return a standard BPE model holding $S$, $V$ and $M$ \Comment{`slm4ie/tokenizers/backends/char_bpe.py:46-47`}
```

```algorithm
\caption{BPE encoding}
\Require text $t$, vocabulary $V$, ordered merges $M$
\Ensure the tokens of $t$
\State normalise $t$ to the composed Unicode form \Comment{`slm4ie/tokenizers/backends/char_bpe.py:39`}
\State split $t$ into words and runs of punctuation \Comment{`slm4ie/tokenizers/backends/char_bpe.py:40`}
\ForAll{pieces $p$}
  \State $s \gets$ characters of $p$, a character outside $V$ becoming the unknown token
  \While{some adjacent pair of $s$ is in $M$}
    \State join the adjacent pair that comes earliest in $M$
  \EndWhile
\EndFor
\Return every $s$ in order \Comment{`slm4ie/tokenizers/backends/_hf_base.py:42`}
```
