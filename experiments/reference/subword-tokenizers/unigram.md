---
title: Unigram
kind: algorithm
status: checked
summary: Starts from a large set of frequent substrings, gives each a probability, and prunes the set down to the vocabulary size; a new word is cut into its most probable sequence of pieces.
---

## Facts

- **Base unit**: Unicode characters — after compatibility normalisation, with `▁` for the space before a word
- **Chunk while training**: whole word — with the space before it; a piece also never crosses between letters and digits or between two writing systems
- **Picks next token by**: nothing is joined — the pieces whose removal costs the corpus likelihood least are dropped, a quarter of them per round
- **Encoding**: the most probable sequence of pieces — under the piece probabilities, no lexicon
- **Needs lexicon**: no
- **Setting**: vocabulary size, which includes the three control pieces and the special tokens; the model may hold fewer pieces than asked, since a piece the corpus does not use is dropped
- **Longest piece**: 16 characters
- **Unknown token**: a run of unseen characters is one unknown token, whose characters the encoder still returns
- **Repeatable**: yes, training has no random step when every sentence of the corpus is used, which is the setting here
- **Export**: a SentencePiece `spm.model`, rebuilt as a HuggingFace Unigram tokenizer at export
- **Registry key**: `unigram`

## Sources

- **Paper**: Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates, arXiv:1804.10959, section 3, which defines the model, the training and the encoding
- **Paper**: SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing, arXiv:1808.06226, which describes the library's normalisation and space handling
- **Code**:
  - `slm4ie/tokenizers/backends/sp_unigram.py`
  - `slm4ie/tokenizers/base.py`
  - `slm4ie/tokenizers/hf_export.py`
- **Paper vs code**:
  - The paper fits piece probabilities by maximum likelihood. The library's trainer sets a piece's log probability to the digamma function of its expected count minus the digamma of the total, a Bayesian variant that discounts rare pieces. The example script reproduces every learned score from the piece counts with this rule.
  - The paper says the seed vocabulary is the frequent substrings of the corpus. The library takes the substrings found through a suffix array, ranked by count times length, at most one million of them and none longer than 16 characters, and always every character.
  - The paper drops a fixed share of pieces per round and does not say what else is dropped. The library also drops, at every fit, a piece whose expected count falls below one half, so the vocabulary can end smaller than asked. The code accepts that instead of failing.
  - The paper does not say what an unseen character becomes. The library makes a run of them one unknown token and still returns the characters as its surface, so the metrics see them as pieces.
  - The paper draws a segmentation at random during model training. The code encodes with the single best segmentation only.
  - The library reserves the unknown, start and end pieces itself. The code passes the sweep's other special tokens as user-defined symbols, which are matched before segmentation, and keeps every character of the sample where the library's default drops the rarest.
  - The seed, the fit, the pruning and the search for the best segmentation run inside the SentencePiece library. The code sets their inputs and reads their output, so those lines cite no project code. The example script checks the scores and reproduces every encoding by scoring all segmentations of the word.

## Algorithm

```algorithm
\caption{Unigram training}
\Require corpus $D$, vocabulary size $B$, special tokens $S$
\Ensure pieces $V$, each with a log probability $\log p(x)$
\State normalise every sentence of $D$, put $▁$ before it and in place of every space \Comment{`slm4ie/tokenizers/backends/sp_unigram.py:63-64`}
\State $V \gets$ every character of $D$, and the most frequent substrings that cross no space, no change of writing system and no letter-digit boundary, at most 16 characters long, ranked by count times length \Comment{`slm4ie/tokenizers/backends/sp_unigram.py:68`}
\While{$|V| > 1.1\,B$}
  \For{two rounds}
    \State $c(x) \gets$ expected count of each piece $x$ over every segmentation of $D$, each weighted by its probability under the current $\log p$
    \State $\log p(x) \gets \psi(c(x)) - \psi(\sum_y c(y))$, dropping every $x$ with $c(x) < 1/2$
  \EndFor
  \State $\ell(x) \gets$ the fall in the corpus log-likelihood when $x$ is removed and the words that used it take their next best segmentation
  \State keep every single character, and of the other pieces the three quarters with the largest $\ell$
\EndWhile
\State keep every character and the highest-scoring other pieces so that, with the control pieces and $S$, there are $B$ \Comment{`slm4ie/tokenizers/backends/sp_unigram.py:66-71`}
\Return $V$ with $\log p$ \Comment{`slm4ie/tokenizers/backends/sp_unigram.py:74-75`}
```

```algorithm
\caption{Unigram encoding}
\Require text $t$, pieces $V$ with $\log p$
\Ensure the tokens of $t$, each with the span of $t$ it covers
\State normalise $t$, put $▁$ before it and in place of every space \Comment{`slm4ie/tokenizers/backends/sp_unigram.py:87`}
\State build the lattice of $t$: an edge from position $i$ to $j$ for every piece equal to the characters $i$ to $j$, and one edge over every run of characters no piece covers, scored as the unknown token
\State $s \gets$ the path from the start of $t$ to its end with the largest sum of $\log p$ \Comment{`slm4ie/tokenizers/backends/sp_unigram.py:87`}
\State write every unknown edge of $s$ as the characters it covers, with the id of the unknown token
\Return every piece of $s$ in order, each aligned to the characters of $t$ it spells, with $▁$ left out \Comment{`slm4ie/tokenizers/base.py:245-255`}
```
