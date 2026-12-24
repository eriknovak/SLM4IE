---
title: Whether the Sloleks 3.2 stem-ending split ranks Slovene tokenizers as the lemma-alignment gold does
slug: morph-gold-slovenian  # MLflow experiment: slm4ie/validation/morph-gold-slovenian
short: Sloleks morph gold
category: validation
branch: exp/morph-gold-slovenian
base_commit: 3dc0921
status: concluded
ticket: "#32"
pr: "#33"
mlflow: http://localhost:5555/#/experiments/16
builds_on: []
varies:
  - subword-tokenizers/byte-level-bpe
  - subword-tokenizers/character-bpe
  - subword-tokenizers/wordpiece
  - subword-tokenizers/unigram
  - subword-tokenizers/morphbpe
  - subword-tokenizers/morphpiece
uses: []
tests: []
evidence: {}
types: [metric-validity]
concluded: 2026-10-25
---

# Whether the Sloleks 3.2 stem-ending split ranks Slovene tokenizers as the lemma-alignment gold does

How it was built and measured (rounds, design, datasets, methods, decisions,
reproduce) is in [DESIGN.md](DESIGN.md).

## Hypothesis

- **Question**: Does the Sloleks 3.2 stem-ending split rank Slovene tokenizers on morpheme-boundary F1 as the corrected lemma-alignment gold does?
- **Statement**: the tokenizers rank the same on morpheme-boundary F1 whether the gold is the project's lemma-alignment heuristic, with its word-class tags corrected, or the stem-ending split that the Sloleks 3.2 authors released. Scoring on the manually checked forms alone gives the same ranking as scoring on all forms.
- **Rationale**:
  - **The morph metrics so far rest on a heuristic gold.** The heuristic aligns each inflected form to its lemma (dictionary form) and cuts where they first differ, with rules for the usual stem changes. The June sweep notes call it silver gold and read its scores only as relative comparators between tokenizers.
  - **That heuristic never split a noun.** It keeps a form whole when the form's morphosyntactic tag starts with a letter it takes for an invariant word class. Those letters follow the English tag set, where `S` is a preposition, but Sloleks uses the Slovene tag set, where `S` is a noun. The June scores therefore measured mostly verbs and adjectives, and the morpheme table that MorphBPE and MorphPiece train on held no noun splits.
  - **Sloleks 3.2 gives a split from the lexicon's own authors.** Each inflected form is cut into the stem shared by its whole paradigm and the ending, from the inflection patterns of the lexicon. About 30% of the forms are manually checked, and the rest are generated automatically. It covers inflection only, not derivation or compounding.
  - **The two golds cut differently even where the heuristic does cut.** The heuristic stops at the first difference from the lemma, so a fleeting vowel or an augment moves the cut: the heuristic gives *binokularn·a*, Sloleks 3.2 gives *binokular·na*. If such cuts reorder the tokenizers, the June morph conclusions do not hold.
  - **The data can carry the bars, by the counts on disk.** Sloleks 3.2 holds 2.89 million distinct forms in nouns, adjectives, verbs and adverbs, 0.86 million of them on manually checked lexemes. Of the 2.80 million forms both golds cover, the uncorrected heuristic agrees on the cut in 23%, mostly verbs and adjectives, and leaves 91% of nouns unsplit. Holding out a fifth of the lexemes leaves about half a million scored forms. Counts in [forms per word class and checking status](tables/scoping-gold-by-pos.csv).
- **Predictions**: every clause is read on the 24 tokenizers (six algorithms at 16k, 32k, 64k and 128k vocabulary), trained on the training side of the corpus split ([D2], [D3]). Each is scored on the same held-out forms under each gold, from lexemes no morpheme table saw ([D1], [D4]). Rank agreement is Kendall's τ over the 24 tokenizers on morpheme-boundary F1, with a 95% bootstrap interval over lexemes ([D6]).
  - **H1 — The heuristic gold and the Sloleks 3.2 gold rank the tokenizers alike**: confirmed if τ between the two rankings is at least 0.8; refuted if it is below 0.8 — the heuristic's cut placement then decides which tokenizer looks morphologically best, and only the authors' split can serve as gold ([D6]; measured by [M8]).
  - **H2 — The manually checked forms rank the tokenizers as all forms do**: confirmed if τ between the manual-only and the all-forms ranking under Sloleks 3.2 is at least 0.9; refuted if it is below 0.9 — errors in the automatic rows then move the ranking, and the manual-only score becomes the primary one ([D6], [D1]; measured by [M8]).
  - **Q1 — Which metrics still improve as the vocabulary grows, and which have levelled off by 128k?**: read on the curves of every metric against vocabulary size per algorithm (fertility, compression, Rényi efficiency, and the three morph metrics under Sloleks 3.2). A metric has levelled off for an algorithm when its gain from 64k to 128k is under a quarter of its gain from 16k to 32k. Robust if each morph metric's reading is the same on the manual-only and the all-forms score — the answer sets the vocabulary sizes the later tokenizer experiments train ([D15]; measured by [M8]).
  - **Read beside the clauses, not as clauses**: forms scored per gold and slice; τ for H1 and H2 on the 16 tokenizers that train without a morpheme table ([D5]); morpheme-boundary F1 on multi-token forms only ([D7]), without forms that have no ending ([D8]) and weighted by corpus frequency ([D9]); τ against the MorphScore v2 Slovene ranking ([D10]); the share of each vocabulary that occurs rarely in the training and evaluation samples ([D12]); the uncorrected June heuristic's scores, as the size of the tag bug; training time and peak memory of the 128k tokenizers.

## Answer

- **Answer**: The Sloleks 3.2 split ranks the tokenizers as the corrected heuristic does, but which forms are scored matters more than which gold cuts them. The golds agree on the top and bottom groups and disagree mainly on MorphBPE, which the Sloleks gold ranks higher ([F1]). Scoring the manually checked forms alone reorders the tokenizers ([F2]), so the first bar holds and the second fails: the automatic-rows reading the Verdict rule named.
- **Limitations**:
  - Both golds cover inflection only; derivation and compounding are unscored, so a tokenizer that cuts prefixes well gets no credit.
  - Rank agreement is over 24 tokenizers, so τ moves in steps of about 0.007 and its point estimate can sit at the edge of its bootstrap interval.
  - The morpheme table of MorphBPE and MorphPiece comes from the corrected heuristic, so their scores under the Sloleks gold may understate what a table from the Sloleks split would give.
  - Morpheme-boundary F1 is pooled over forms with one count each; the frequency-weighted score was read beside the clauses only.

## Findings

### F1 — The heuristic gold and the Sloleks gold rank the tokenizers alike · key

- **Summary**: The two golds rank the tokenizers with a Kendall's τ of 0.86, and the whole bootstrap interval sits above the 0.8 bar.
- **Key number**: 0.86 — Kendall's τ between the heuristic-gold and Sloleks-gold rankings of the 24 tokenizers
- **Runs**: 73b5a885e4bf4f2994b285573dab10ee (the sweep's parent run, 24 child runs), scored by `analysis.py` at 8f408e8 on the scored-form golds
- **Result**: ![Rank of every tokenizer by morpheme-boundary F1 under the heuristic gold and under the Sloleks gold. Both golds place Unigram 32k to 128k on top and BPE, character BPE and MorphPiece at the bottom. Under the Sloleks gold MorphBPE climbs from ranks 7, 8, 9 and 11 to 6, 5, 4 and 7, past WordPiece 64k and 128k and Unigram 16k. Two crossings rest on ties at four decimals, so the chart draws 20 crossings for the 19 swapped pairs behind τ.](figures/sweep-boundary-f1-by-gold.svg)
- **Reading**:
  - **Both golds put the same tokenizers at the top and the same at the bottom.** Under either gold Unigram from 32k up ranks first, and a gap separates the top group from character BPE, BPE and MorphPiece. The disagreement is MorphBPE's: the Sloleks gold lifts its four sizes past WordPiece 64k and 128k and Unigram 16k, and at least 16 of the 19 swapped pairs behind τ involve it. On the tokenizers that train without a morpheme table the agreement rises to 0.95. The frequency-weighted and the multi-token readings agree with the main one, while the manual-only reading and the forms with an ending have intervals that cross the bar.
  - **The claim that the two golds rank the tokenizers alike ([H1]) is confirmed, since τ and its whole interval lie above the bar of 0.8.** The corrected heuristic places its cut differently from the authors' split on many forms, yet which tokenizer looks morphologically best does not depend on that placement.
  - **A vocabulary-size order that reversed between the golds beyond its intervals would overturn the reading.** MorphBPE's sizes do reverse order, but by about 0.001, inside their intervals of about ±0.002, so the gold moves MorphBPE as a block rather than reordering it.
- **Implication**: The tokenizer sweep of June 2026, written up in `docs/notes/`, rests on the uncorrected gold, whose ranking agrees with the Sloleks one at only τ 0.64. The later experiments score on the Sloleks gold and reread the June comparisons on it.
- **History**:
  - 2026-10-25 first result, run 73b5a885e4bf4f2994b285573dab10ee, analysis commit 8f408e8.
  - 2026-11-18 Reading corrected and figure redrawn as a rank chart after a figure review: the golds disagree on MorphBPE across algorithms, not within one; τ and the verdict stand. The Verdict's Discussion amended to match, with the user's approval.

### F2 — The manually checked forms rank the tokenizers differently from all forms · key

- **Summary**: Ranking the tokenizers on the manually checked forms alone agrees with the all-forms ranking at τ 0.69, below the 0.9 bar.
- **Key number**: 0.69 — Kendall's τ between the manual-forms and all-forms rankings of the 24 tokenizers
- **Runs**: 73b5a885e4bf4f2994b285573dab10ee, scored by `analysis.py` at 8f408e8 on the scored-form golds
- **Result**: ![Kendall's τ with its bootstrap interval for every pair of tokenizer rankings. The two golds agree at 0.86 (0.82 to 0.87), wholly above the 0.8 bar; manual against all forms agree at 0.69 (0.68 to 0.72), wholly under the 0.9 bar. Grey rows are readings beside the clauses.](figures/sweep-rank-agreement-by-ranking-pair.svg)
- **Reading**:
  - **On the manual forms MorphBPE overtakes Unigram at every size but the largest, and four of the six algorithms score lower with a larger vocabulary.** On all forms Unigram leads from 32k upwards and BPE, character BPE and MorphPiece improve as the vocabulary grows. On the manual forms BPE, character BPE, MorphPiece and MorphBPE score lower at 128k than at 16k, while WordPiece and Unigram score higher ([F3] draws both slices).
  - **The claim that the manual slice ranks the tokenizers as all forms do ([H2]) is refuted, since the whole interval ends below the bar of 0.9.** By the verdict rule this is the automatic-rows reading: the golds agree, but the morph score is reported on the manual forms first.
  - **A manual slice drawn at random from all forms would have to agree with them, and only noise could then separate the rankings.** The slice is not random: its word-class mix differs from the whole, which is where the disagreement comes from ([F4]).
- **Implication**: Every morph score of the later tokenizer experiments is reported on the manually checked forms first, with the all-forms score beside it, since the automatic rows move the ranking.
- **History**:
  - 2026-10-25 first result, run 73b5a885e4bf4f2994b285573dab10ee, analysis commit 8f408e8.
  - 2026-11-18 Reading corrected after a figure review: WordPiece and Unigram score higher at 128k on the manual forms, not lower; the verdict stands. Figure redrawn with the clause rows marked and the bars named.

### F3 — On all forms only Unigram's morpheme-boundary F1 still rises at the largest vocabulary, while compression and Morph-Edit-Distance keep improving for every algorithm · key

- **Summary**: From 64k to 128k every algorithm still gains on fertility and Morph-Edit-Distance, but on all forms morpheme-boundary F1 rises beyond its interval for Unigram alone.
- **Key number**: 0.93 — Unigram's morpheme-boundary F1 gain from 64k to 128k as a share of its 16k-to-32k gain, on all forms
- **Runs**: 73b5a885e4bf4f2994b285573dab10ee, scored by `analysis.py` at 8f408e8 on the scored-form golds and the evaluation sample
- **Result**: ![Morpheme-boundary F1 with its bootstrap band, Morph-Edit-Distance and Morph-Consistency against vocabulary size per algorithm, on all forms and on manual forms. On all forms only Unigram's boundary F1 rises clearly from 64k to 128k, 0.240 to 0.251, well past its band; edit distance falls and consistency rises at every step for every algorithm on both slices.](figures/sweep-morph-metrics-by-vocab.svg)
- **Reading**:
  - **Compression and edit distance have not levelled off for any algorithm, and Rényi efficiency falls at every step.** Over the last size step, fertility still gains half to three quarters of what it gained over the first, for all six algorithms, and the two compression metrics are fertility rescaled ([fertility and Rényi efficiency fall at every step](figures/sweep-corpus-metrics-by-vocab.svg)). Morph-Edit-Distance gains as much over the last step as the first. Rényi efficiency, how evenly the tokens are used, falls at every step. Morpheme-boundary F1 rises at the largest size for Unigram on both slices and for WordPiece on the manual forms only. On all forms it falls for WordPiece, character BPE and MorphBPE. BPE and MorphPiece gain less than their interval, which the quarter rule counts as improving. Each reading is in `sweep-levelling-by-algorithm.csv`.
  - **The question which metrics still improve as the vocabulary grows ([Q1]) is partial: compression and Morph-Edit-Distance improve for every algorithm on both slices, but the other two morph metrics do not read alike.** Morpheme-boundary F1 or Morph-Consistency reads differently on the manual and the all-forms score for every algorithm but Unigram.
  - **A larger vocabulary that bent Unigram's curve down, or a band rule in place of the quarter rule, would overturn the reading.** A band rule reads a change narrower than its bootstrap interval as flat. The other algorithms' changes at the largest size are that narrow, so a band would call them flat, not falls.
- **Implication**: The later tokenizer experiments keep 128k in the sweep for Unigram and for compression, and read a morpheme-boundary F1 change narrower than its interval as flat rather than by the quarter rule.
- **History**:
  - 2026-10-25 first result, run 73b5a885e4bf4f2994b285573dab10ee, analysis commit 8f408e8.
  - 2026-11-18 Summary and Reading qualified after a figure review: BPE and MorphPiece still gain on all forms, but by less than their interval. Figure redrawn with the boundary F1 band and one y range per metric.

### F4 — The manual slice reorders the tokenizers through its word-class mix · supporting F2

- **Summary**: Within a word class the manual and the all-forms rankings agree at τ above 0.9 for adjectives and verbs, but the classes disagree.
- **Runs**: 73b5a885e4bf4f2994b285573dab10ee, scored by `analysis.py` at 8f408e8 on the scored-form golds
- **Result**: [Kendall's τ, its interval and its bar for every pair of rankings, the word-class pairs included](tables/sweep-rank-agreement-by-ranking-pair.csv)
- **Reading**:
  - **The disagreement lies between word classes, not between the checked and the unchecked rows of one class.** The manual and the all-forms rankings agree for adjectives and verbs and less for nouns, where τ is 0.74. The verbs alone rank the tokenizers far from the all-forms order, τ 0.41, so the pooled ranking is mostly the nouns' ranking.
  - **For the manual slice's disagreement with all forms ([F2]) this means the slice disagrees because nouns are nearly three quarters of all scored forms but under half of the manual ones.** The all-forms ranking follows the nouns, and the manual ranking gives adjectives and verbs more weight.
  - **A within-class agreement as low as the cross-slice one would overturn the reading, since the automatic rows themselves would then move the ranking.** Nouns come closest, so an audit of the automatic noun rows is the one check left.
- **Implication**: A later gold reports the morph score per word class beside the pooled one, since the pooled ranking follows the class mix of whichever slice is scored.
- **History**:
  - 2026-10-25 first result, run 73b5a885e4bf4f2994b285573dab10ee, analysis commit 8f408e8.

### F5 — The vocabularies trained with a morpheme table carry the most rarely used tokens · minor

- **Summary**: At the largest vocabulary, tokens seen fewer than ten times in the training sample are about 1% of BPE's vocabulary and 27% of MorphPiece's.
- **Runs**: 73b5a885e4bf4f2994b285573dab10ee, scored by `analysis.py` at 8f408e8 on both corpus samples
- **Result**: ![Share of each vocabulary that is rare, against vocabulary size: seen under 10 times in the training sample, and never seen in the evaluation sample, a count ten times lower on a sample about ten times smaller, so about the same rate. At 128k both give about 27% for MorphPiece, 8% for MorphBPE and 1% for BPE.](figures/sweep-rare-vocabulary-share-by-vocab.svg)
- **Reading**: A vocabulary trained on a morpheme table spends tokens on morphemes the corpus rarely uses, and a small model learns little for those embeddings, so this share ([D12]) weighs against MorphBPE and MorphPiece.
- **History**:
  - 2026-10-25 first result, run 73b5a885e4bf4f2994b285573dab10ee, analysis commit 8f408e8.
  - 2026-11-18 figure redrawn after a figure review: the evaluation panel counts tokens never seen, matching the training panel's rate.

### F6 — The capped alphabet touches almost no text and does not move the rankings · minor

- **Summary**: The capped alphabet turns under 0.05% of the sample's tokens into unknown tokens, and dropping the affected forms leaves τ unchanged.
- **Runs**: 73b5a885e4bf4f2994b285573dab10ee, scored by `analysis.py` at 8f408e8 on the scored-form golds and both samples
- **Result**: [Unknown-token share of tokens and of words per tokenizer and sample](tables/sweep-unknown-tokens-by-tokenizer.csv)
- **Reading**: The alphabet cap that keeps the character-level vocabularies from filling up with single characters ([D14]) changes neither τ nor the order of the tokenizers, so it stays in the later sweeps.
- **History**:
  - 2026-10-25 first result, run 73b5a885e4bf4f2994b285573dab10ee, analysis commit 8f408e8.
