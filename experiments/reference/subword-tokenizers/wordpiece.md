---
title: WordPiece
kind: algorithm
status: checked
summary: Character BPE training with a marker on every character inside a word, keeping only the vocabulary; a new word is cut by taking the longest piece in the vocabulary from each position.
variant_of: subword-tokenizers/character-bpe
---

## Facts

- **Base unit**: Unicode characters — a character inside a word being a different symbol from the same character at its start
- **Chunk while training**: whole word
- **Picks next token by**: highest pair count — a tie going to the pair whose symbols entered the vocabulary first
- **Encoding**: longest piece in the vocabulary — from each position, no merges, no lexicon
- **Needs lexicon**: no
- **Setting**: vocabulary size, which includes the special tokens; every character seen in training is kept, once as a word start and once more with the prefix when it also occurs inside a word
- **Unknown token**: one for the whole word when any part of it is not in the vocabulary, or when the word has more than 100 characters
- **Punctuation**: every mark is its own word, so `...` is three words
- **Repeatable**: the vocabulary is the same on each run of the toy corpus; the prefixed characters are numbered in a different order each run, so a tie between two pairs of prefixed characters may fall differently
- **Export**: a standard `tokenizer.json`, loaded as a fast tokenizer
- **Registry key**: `wordpiece`

## Sources

- **Paper**: Japanese and Korean Voice Search, Schuster and Nakajima, ICASSP 2012, doi:10.1109/ICASSP.2012.6289079, which introduces the method and its likelihood rule
- **Paper**: BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding, arXiv:1810.04805, section 3, whose released code fixes the greedy encoder, the `##` prefix and the 100-character limit
- **Paper**: Google's Neural Machine Translation System, arXiv:1609.08144, section 4.1, which describes the model between the two
- **Code**:
  - `slm4ie/tokenizers/backends/hf_wordpiece.py`
  - `slm4ie/tokenizers/backends/_hf_base.py`
- **Paper vs code**:
  - The 2012 paper joins the pair whose join most raises the likelihood of the corpus under a unigram model. The code's trainer is the BPE trainer of the HuggingFace `tokenizers` library with the `##` prefix set, so it joins the most frequent pair and only then turns the result into a WordPiece vocabulary. The example script computes the paper's pick at every step: on the toy corpus the two rules agree at three merges, tie at two, and differ at the last.
  - The paper does not say how a tie between equally likely pairs is broken. The code takes the pair whose symbols entered the vocabulary first, and the prefixed characters enter in an order that changes from run to run.
  - BERT's code removes control characters, puts a space around every Chinese character, and in its uncased model lowercases the text and strips accents. The code only puts the text into the composed Unicode form, so `Š` and `š` stay different pieces and every accent is kept.
  - BERT's code cuts every punctuation character on its own and gives up on a word longer than 100 characters. The code does both, through the BERT pre-tokenizer of the library and the library's default limit.
  - BERT has five special tokens of its own. The code adds the sweep's five and counts them toward the vocabulary size.
  - The merge loop and the greedy encoder run inside the library. The code sets their inputs and reads their output, so those lines cite no project code. The example script checks each learned merge against a replay of the pair counts, and each encoding against a replay of the longest-match walk.

## Difference from predecessor

- **Line**: 1, 5, 9 and 11 of training, and the whole encoder
- **Predecessor**: the symbols are the characters of a word, and the trained model is the vocabulary with its merges, replayed to cut a new word
- **Here**: a character inside a word carries `##`, only the vocabulary leaves training, and a new word is cut by taking the longest piece in the vocabulary from each position
- **Change**: a position-marked alphabet, and a greedy longest-match encoder in place of merge replay.
- **Effect**: One piece cannot serve both the start of a word and its inside, and a word with any part the vocabulary cannot spell becomes one unknown token.

## Algorithm

```algorithm
\caption{WordPiece training}
\Require corpus $D$, vocabulary size $B$, special tokens $S$
\Ensure vocabulary $V$
\Changed \State $f(w) \gets$ count of each word $w$ in $D$, after normalising $D$ and splitting it into words and single punctuation marks, each word written as its first character followed by its other characters with `##` in front \Comment{`slm4ie/tokenizers/backends/hf_wordpiece.py:39-40`}
\ForAll{words $w$}
  \State $(c_1) \gets (w)$
  \State add $f(w)$ to $f(c_1)$
\EndFor
\Changed \State $V \gets S$ followed by the sorted word-start characters, then the prefixed characters in no fixed order, $M \gets ()$ \Comment{`slm4ie/tokenizers/backends/hf_wordpiece.py:44-45`}
\State $n(a, b) \gets \sum_c f(c)$ times the places where $a$ is followed by $b$ inside $c$
\While{$|V| < B$ and some pair has a count} \Comment{`slm4ie/tokenizers/backends/hf_wordpiece.py:43`}
  \State $(a^*, b^*) \gets$ the pair with the highest $n$, a tie going to the pair whose symbols entered $V$ first
  \Changed \State join $a^* b^*$ in every chunk that holds it, written as $a^*$ followed by $b^*$ without its `##`, and update $n$
  \State append $(a^*, b^*)$ to $M$, add the joined symbol to $V$
\EndWhile
\Changed \Return a WordPiece model holding $S$ and $V$; $M$ is discarded \Comment{`slm4ie/tokenizers/backends/hf_wordpiece.py:38-48`}
```

```algorithm
\caption{WordPiece encoding}
\Require text $t$, vocabulary $V$
\Ensure the tokens of $t$, each with the span of $t$ it covers
\State normalise $t$ to the composed Unicode form \Comment{`slm4ie/tokenizers/backends/hf_wordpiece.py:39`}
\Changed \State split $t$ into words, every punctuation mark on its own \Comment{`slm4ie/tokenizers/backends/hf_wordpiece.py:40`}
\ForAll{words $p$}
  \Changed \State $s \gets ()$, $i \gets 0$; if $p$ has more than 100 characters, $s \gets$ (the unknown token) and $i \gets |p|$
  \Changed \While{$i < |p|$}
    \Changed \State $j \gets$ the largest end such that the characters $i$ to $j$ of $p$, with `##` in front when $i > 0$, are one piece in $V$
    \Changed \If{no such $j$ exists}
      \Changed \State $s \gets$ (the unknown token), $i \gets |p|$
    \Changed \Else
      \Changed \State append that piece to $s$, $i \gets j$
    \EndIf
  \EndWhile
\EndFor
\Return every $s$ in order, each with the span of $t$ it covers \Comment{`slm4ie/tokenizers/backends/_hf_base.py:54-55`}
```
