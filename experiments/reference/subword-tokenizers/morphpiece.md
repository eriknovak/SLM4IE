---
title: MorphPiece
kind: algorithm
status: checked
summary: Byte-level BPE whose encoder first looks every word up in a morpheme table and emits the table's morphemes when the word is there; only a word outside the table reaches the merges.
variant_of: subword-tokenizers/byte-level-bpe
---

## Facts

- **Base unit**: UTF-8 bytes — on the BPE path, each shown as one printable character; Unicode characters for a morpheme token
- **Chunk while training**: whole word — with the space before it, on the BPE path; the table does not train
- **Picks next token by**: highest pair count — on the BPE path
- **Encoding**: table lookup — for every word, byte-level BPE merges for a word not in the table
- **Needs lexicon**: training and encoding — the table is saved with the model
- **Setting**: vocabulary size; half of the budget left after the special tokens is offered to morphemes, ranked by how often the words using them occur
- **Unknown token**: none on the BPE path; a morpheme outside the vocabulary cannot occur, since a table entry needs every morpheme kept
- **Round trip**: not guaranteed; two table words in a row cannot be told apart in the token stream
- **Repeatable**: yes, training has no random step
- **Export**: a custom slow tokenizer; on disk a `tokenizer.json` for the BPE path, the table in `morpheme_table.jsonl.gz` and the combined vocabulary in `morphpiece.json`
- **Registry key**: `morphpiece`

## Sources

- **Paper**: MorphPiece: A Linguistic Tokenizer for Large Language Models, arXiv:2307.07262
- **Code**:
  - `slm4ie/tokenizers/backends/morph_piece.py`
  - `slm4ie/tokenizers/hf_morph_piece.py`
  - `slm4ie/tokenizers/base.py`
- **Lexicon**: `slm4ie/tokenizers/morphology.py`
- **Paper vs code**:
  - The paper removes every table word from the text before training the BPE path. The code trains it on the whole text.
  - The paper adds every affix and stem of the trimmed table to the vocabulary. The code offers half the budget and keeps the most frequent morphemes; a table entry that uses a dropped morpheme is dropped too.
  - The paper marks a prefix or suffix with `#` and separates the parts of a compound with a `#` token. The code emits bare morphemes with no marker, so a morpheme spelled like a BPE token shares its id.
  - The paper's table comes from MorphyNet and holds derivational and inflectional cuts of English. The code's comes from Sloleks and holds stem and ending, with derivational cuts only when the second source is configured.
  - The paper's detokenizer classifies each token by its surface marks and reverses the table to rebuild words. The code's wrapper treats each run of morpheme tokens as one word with a space in front, and cannot split two table words that follow each other.
  - The paper reaches its target vocabulary size. The code falls short of it by the number of morphemes that are already BPE tokens.
  - The paper does not say what happens to a word whose table cut is a single morpheme. The code leaves such words to the BPE path.

## Difference from predecessor

- **Line**: Algorithm 2, line 5
- **Predecessor**: $s \gets$ the byte symbols of $p$, then the merges of $M$
- **Here**: $s \gets T(p)$ when $p$ is in the table $T$, otherwise the BPE tokens of $p$
- **Change**: a word in the morpheme table is cut by the table, not by the merges.
- **Effect**: A known word is always cut at its morpheme boundaries, and the vocabulary gains the morphemes as tokens of their own.

## Algorithm

```algorithm
\caption{MorphPiece training}
\Require corpus $D$, morpheme lexicon $L$, vocabulary size $B$, special tokens $S$
\Ensure morpheme table $T$, byte-level BPE $(V_b, M)$, vocabulary $V$
\State $f(w) \gets$ count of each word $w$ in $D$, words split from punctuation \Comment{`slm4ie/tokenizers/backends/morph_piece.py:84-86`}
\State $g(m) \gets \sum f(w)$ over every word $w$ in $L$ whose cut $L(w)$ holds the morpheme $m$ \Comment{`slm4ie/tokenizers/backends/morph_piece.py:87-92`}
\State $K \gets$ the $\lfloor (B - |S|) / 2 \rfloor$ morphemes with the highest $g$ \Comment{`slm4ie/tokenizers/backends/morph_piece.py:96-97`}
\State $T \gets \{w \mapsto L(w)\}$ for every $w$ in $L$ with two or more morphemes, all of them in $K$ \Comment{`slm4ie/tokenizers/backends/morph_piece.py:99-103`}
\State $(V_b, M) \gets$ byte-level BPE trained on $D$ with vocabulary size $\max(|S| + 256,\ B - |K|)$ \Comment{`slm4ie/tokenizers/backends/morph_piece.py:106-116`}
\State $V \gets V_b$, then every $m$ in $K$ not already in $V_b$, each with the next free id \Comment{`slm4ie/tokenizers/backends/morph_piece.py:120`}
\Return $T$, $(V_b, M)$ and $V$ \Comment{`slm4ie/tokenizers/backends/morph_piece.py:119-121`}
```

```algorithm
\caption{MorphPiece encoding}
\Require text $t$, table $T$, byte-level BPE $(V_b, M)$
\Ensure the tokens of $t$, each with the span of $t$ it covers
\State encode $t$ with the byte-level BPE, keeping each token's span and which word it belongs to \Comment{`slm4ie/tokenizers/hf_morph_piece.py:73-74`}
\ForAll{words $p$ of $t$, as runs of tokens with the same word} \Comment{`slm4ie/tokenizers/hf_morph_piece.py:79-88`}
  \State $u \gets$ the characters of $t$ that the run covers, the space before the word left out \Comment{`slm4ie/tokenizers/hf_morph_piece.py:88-89`}
  \If{$u$ is in $T$}
    \Changed \State emit the morphemes $T(u)$, each spanning its own characters of $t$ \Comment{`slm4ie/tokenizers/hf_morph_piece.py:90-94`}
  \Else
    \State emit the run's BPE tokens unchanged \Comment{`slm4ie/tokenizers/hf_morph_piece.py:95-96`}
  \EndIf
\EndFor
\Return the emitted tokens in order \Comment{`slm4ie/tokenizers/hf_morph_piece.py:98`}
```

```algorithm
\caption{Decoding a token stream back to text}
\Require tokens $s_1, \dots, s_n$, the set $K'$ of morpheme tokens that are not BPE tokens
\Ensure the text
\ForAll{tokens $s_i$}
  \If{$s_i$ is in $K'$}
    \State if the previous token was not in $K'$, decode the pending BPE tokens and start a new word with a space \Comment{`slm4ie/tokenizers/hf_morph_piece.py:332-335`}
    \State append $s_i$ as it is \Comment{`slm4ie/tokenizers/hf_morph_piece.py:336`}
  \Else
    \State hold $s_i$ for the byte-level decoder \Comment{`slm4ie/tokenizers/hf_morph_piece.py:338-339`}
  \EndIf
\EndFor
\Return the parts joined, with the pending BPE tokens decoded \Comment{`slm4ie/tokenizers/hf_morph_piece.py:341-342`}
```
