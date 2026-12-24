---
title: Whether new morph metrics separate Slovene tokenizers that morpheme-boundary F1 cannot tell apart
slug: morph-metrics-slovenian  # analysis-only: no MLflow experiment
short: New morph metrics
category: validation
branch: exp/morph-metrics-slovenian
base_commit: 258df65
status: concluded
kind:
ticket: "#89"
pr: https://github.com/eriknovak/SLM4IE/pull/92
mlflow:
builds_on: [morph-gold-slovenian]
varies:
  - subword-tokenizers/byte-level-bpe
  - subword-tokenizers/character-bpe
  - subword-tokenizers/wordpiece
  - subword-tokenizers/unigram
  - subword-tokenizers/morphbpe
  - subword-tokenizers/morphpiece
  - subword-tokenizers/vocabulary-size
uses: []
tests: []
evidence: {}
types: [metric-validity]
concluded: 2026-12-01
---

# Whether new morph metrics separate Slovene tokenizers that morpheme-boundary F1 cannot tell apart

How it was built and measured (rounds, design, datasets, methods, decisions,
reproduce) is in [DESIGN.md](DESIGN.md).

## Hypothesis

- **Question**: Do paradigm consistency, stem integrity, ending integrity, frequency weighting and lexemes unseen in training separate Slovene tokenizers that morpheme-boundary F1 scores alike?
- **Builds on**:
  - `morph-gold-slovenian`: it fixed the Sloleks 3.2 gold, scored on the manually checked forms first, and left open whether metrics beyond boundary F1 separate tokenizers that it ranks alike. It also asked for a levelling rule built on the bootstrap intervals.
- **Disclosure**: numbers seen: the parent's tables were read before the bars were set. Its frequency-weighted boundary F1 on all forms, with unpaired intervals, separates 31 of the 40 pairs that unweighted boundary F1 ties. MorphPiece at each vocabulary size scores as byte-level BPE at half that size. The tie margin of 0.005 F1 and the 99.9% share behind merging were set after [M5] counted the ties under the paired rule alone: 4 of 276 comparisons.
- **Statement**: each of four candidate metrics separates at least a quarter of the tokenizer comparisons that morpheme-boundary F1 ties. It also ranks the tokenizers differently enough from both boundary F1 and tokens per form that it copies neither.
- **Rationale**:
  - **Boundary F1 scores many tokenizer pairs alike on the score the project reads first.** On the manually checked forms, 40 of the 276 pairs among the 24 tokenizers have overlapping 95% intervals. That count uses two separate intervals. All tokenizers share the same bootstrap draws, so a paired interval on each difference is far narrower. It separates all but 4 pairs, often by differences of a few thousandths of F1 that change no choice of tokenizer. A tie is therefore a paired interval that lies inside ±0.005 F1. That holds for 10 of the 210 comparisons left once tokenizers that cut alike are merged. Eight of the 10 are one algorithm at two vocabulary sizes, mostly byte-level and character BPE ([tied pairs](tables/scoping-tied-pairs.csv), [D3]).
  - **A metric that only follows vocabulary size would pass a bare pair count.** Most tied pairs are one algorithm at two sizes, and tokens per form changes at every size step for every algorithm. A candidate must therefore also differ from tokens per form ([D8]).
  - **Boundary F1 counts cut points and ignores where in the word they fall.** A tokenizer that cuts the stem into pieces and one that keeps it whole can score alike if their extra cuts balance. Stem integrity and ending integrity ask about the two parts separately. Paradigm consistency asks whether a lexeme's stem is cut the same way in all of its inflected forms, which a model needs to share what it learns across forms.
  - **Rare forms and unseen words weigh differently in use than in the lexicon.** Boundary F1 counts every distinct form once, whatever its frequency in text. Weighting by corpus count scores the cuts a model meets most. Lexemes the tokenizer never saw in training show whether it cuts morphemes by rule or by memory.
  - **MorphPiece at each size cuts held-out forms as byte-level BPE does at half that size.** MorphPiece at 32k scores 0.0849 on manual-form boundary F1, as BPE at 16k does, and the same holds for 64k against 32k and 128k against 64k. Half of MorphPiece's vocabulary is reserved for morphemes from its table, and held-out forms are not in the table. They cut all but 101 to 148 of the 166,782 manual held-out forms alike. Tokenizers that cut nearly every form alike are one comparison, not two ([D7]).
  - **The data can carry the bars, but not a pair count on unseen lexemes.** The manually checked held-out forms number 166,782. Among the held-out lexemes, 1,625 manually checked ones with 15,269 forms never occur in the 2 GB training sample. That is about a tenth of the lexemes, so their intervals are about three times wider than on all manual lexemes, and wider than the gaps between tied pairs. The unseen score is therefore read as a measured gap, not against the bar ([Q2]). Counts at scoping are in [held-out lexemes by presence in the training sample, a snapshot not regenerated](tables/scoping-unseen-lexemes.csv); the final word rule gives the counts of `## Datasets`. No tokenizer is retrained, so the cost is scoring time alone.
- **Predictions**: every clause is read on the 24 tokenizers of morph-gold-slovenian, six algorithms at 16k, 32k, 64k and 128k vocabulary ([D1]). Tokenizers that cut at least 99.9% of the manual held-out forms alike count as one ([D7]). Each metric is scored on the manually checked held-out forms of the Sloleks 3.2 gold ([D2]), with a 95% interval from a bootstrap over lexemes. A metric separates two tokenizers when the paired interval of their difference excludes zero. The tied comparisons are those whose paired interval of the boundary F1 difference lies inside ±0.005 F1 ([D3]).
  - **H1–H4 — The metric separates tokenizers that boundary F1 ties, without copying boundary F1 or tokens per form**: confirmed if it separates at least a quarter of the tied comparisons, and its Kendall's τ-b interval lies below 0.9 against boundary F1 and below 0.9 in absolute value against tokens per form. Refuted if it separates fewer than a quarter, or either τ interval lies at or above 0.9 — the metric then adds nothing those two do not show, and is dropped. Inconclusive if it separates a quarter or more and a τ interval straddles 0.9 ([D4], [D8]; measured by [M4]).
    - H1 — paradigm consistency
    - H2 — stem integrity
    - H3 — ending integrity
    - H4 — boundary F1 weighted by corpus frequency
  - **Q2 · measured — How much worse does each tokenizer cut lexemes it never saw in training?**: read on the per-tokenizer gap, boundary F1 on seen held-out lexemes minus on unseen ones, on manual forms, reweighted to one word-class mix. Reported as the gap with its paired 95% interval per tokenizer. The answer says whether an unseen-lexeme score belongs in the sweep report ([D5]; measured by [M4]).
  - **Q1 · measured — Where does each candidate metric stop changing as the vocabulary grows?**: read on each metric against vocabulary size per algorithm. Reported per size step as the paired difference with its interval, read as rises, falls or within its interval. The answer feeds the vocabulary sizes later tokenizer experiments train ([D6]; measured by [M4]).
  - **Read beside the clauses, not as clauses**: each metric on all held-out forms and per word class (noun, adjective, verb); the tied comparisons separated within one algorithm and across algorithms; each candidate's τ with Morph-Edit-Distance and Morph-Consistency; for H4, the share of weight on forms kept as one token and weighted F1 on multi-token forms; Q2 on the 16 tokenizers that train without a morpheme table; the count of comparisons boundary F1 leaves unseparated under the paired rule and under the unpaired one; forms and lexemes scored per metric and slice.

## Answer

- **Answer**: Yes by the pre-registered test: paradigm consistency, stem integrity, ending integrity and frequency-weighted boundary F1 all separate tokenizers that boundary F1 scores alike without copying it or tokens per form [F1]. They do so by following tokens per form within an algorithm and boundary F1 across algorithms [F2], so what each adds beyond those two is small.
- **Caveat**: Passing shows that no candidate copies boundary F1 or tokens per form alone, not that it adds information beyond them, since each follows boundary F1 across algorithms and size within one [F2].
- **Limitations**:
  - Separation half — the pair-count bar cannot fail for a metric that moves with vocabulary size, since 8 of the 10 ties pair one algorithm at two sizes ([D4])
  - Margin set late — the tie margin and the merge share were set after the paired-rule tie count was seen ([D3], [D7])
  - Inflectional gold — the Sloleks stem-ending split cuts each form only into stem and ending, and the clauses read its manually checked forms ([D2])
  - One population — the 24 tokenizers of morph-gold-slovenian, trained on one 2 GB sample ([D1])
  - Unseen means absent — a lexeme counts as unseen when none of the forms the gold assigns it occurs in the 2 GB sample, which also selects rare words cut into more tokens, and a lexeme seen only through a form another lexeme shares counts as unseen ([D5])

## Findings

### F1 — All four candidate metrics clear the pre-registered bars · key

- **Summary**: Every candidate separates every comparison boundary F1 ties, and none ranks the 21 tokenizers left after merging like boundary F1 or tokens per form.
- **Key number**: 0.80 — the highest upper bound of any candidate's τ-b interval, ending integrity against boundary F1
- **Runs**: analysis.py at bd3f412 on the Held-out Sloleks 3.2 forms, the Held-out form counts and the Held-out lexeme presence
- **Result**: ![Kendall's τ-b of each candidate with boundary F1 and with tokens per form, one block per candidate, over the 21 tokenizers left after merging, with 95% intervals from 2,000 lexeme resamples; the value column gives each τ-b and its interval. Every interval lies below the 0.9 bar; the closest is ending integrity with boundary F1 at 0.75, from 0.74 to 0.80, its draws leaning above the point. The τ-b with tokens per form is read in absolute value, so the dotted line at −0.9 is its bar on the negative side; stem integrity runs against tokens per form at −0.43. The other half of each clause is not drawn: all four candidates separate 10 of the 10 tied comparisons.](figures/rank-agreement-by-metric.svg)
- **Reading**:
  - **Every candidate clears both halves of its bar by a wide margin.** Each separates all 10 tied comparisons, pairs whose boundary F1, on a range of 0.08 to 0.23 across the tokenizers, differs by under 0.005, where the bar asks for 3. Against boundary F1 the τ-b runs from 0.46 for frequency-weighted boundary F1 to 0.75 for ending integrity, and against tokens per form it stays at or below 0.46 in absolute value ([clause readings](tables/clause-readings.csv)).
  - **[H1], [H2], [H3] and [H4] are all confirmed by the pre-registered rule, but the separation half tests little.** Tokens per form, the control, also separates all 10 tied comparisons, and 8 of them pair one algorithm at two neighbouring vocabulary sizes, where any metric that moves with size tells them apart ([F2]). Confirmed therefore shows that no candidate copies either reference across all 21 tokenizers, not that it adds information inside an algorithm.
  - **A τ-b interval reaching 0.9 against either reference would overturn the reading.** Ending integrity comes closest, and among tokenizers of one vocabulary size its fixed-size τ with boundary F1 reaches 0.90, the bar's level ([F2]).
- **Implication**: The verdict rule adopts all four, though each largely follows boundary F1 across algorithms and size within one ([F2]).
  - [H1]: clears; falls with size
  - [H2]: clears; at most 17% of forms
  - [H3]: clears; nearest boundary F1
  - [H4]: clears; tracks whole forms ([F3])
- **History**:
  - 2026-12-01 first result, analysis commit bd3f412. No candidate value was read before pre-registration at 31f39c4; while the code was built, only the forms and lexemes each metric scores were printed.

### F2 — Within an algorithm the candidates follow vocabulary size, and across algorithms they follow boundary F1 · supporting F1

- **Summary**: Three candidates move one way at all 18 vocabulary steps, as tokens per form does, and at one size rank algorithms like boundary F1.
- **Runs**: analysis.py at bd3f412 on the Held-out Sloleks 3.2 forms, the Held-out form counts and the Held-out lexeme presence
- **Result**: [Each candidate's fixed-size τ with boundary F1 and with tokens per form, over the 60 pairs of the 24 tokenizers that share a vocabulary size, merged ones kept since at one size they differ](tables/fixed-size-agreement-by-metric.csv)
- **Reading**:
  - **Inside each algorithm, paradigm consistency, stem integrity and frequency-weighted boundary F1 order the four sizes exactly as tokens per form does.** The first and last fall and stem integrity rises at every one of the 18 steps, three per algorithm; ending integrity falls at 15 of 18 and stays within its interval at 3 ([vocabulary steps](tables/size-step-by-metric.csv)). Only boundary F1 changes direction with the algorithm.
  - **This qualifies [F1]: the low τ-b over all 21 tokenizers at once mixes a copy of boundary F1 across algorithms with a copy of tokens per form across sizes.** Over pairs of one size the fixed-size τ with boundary F1 runs from 0.63 for paradigm consistency to 0.90 for ending integrity, while with tokens per form it stays within ±0.25. This reading was set after the results were seen and decides no clause.
  - **A candidate that reordered the algorithms at one size would overturn this.** Paradigm consistency does so most: at 128k it puts WordPiece above MorphBPE, which boundary F1 orders the other way.
- **History**:
  - 2026-12-01 first result, analysis commit bd3f412, read after an independent review of the results showed the τ-b over all tokenizers mixes algorithm and size.

### F3 — Frequency-weighted boundary F1 mostly measures which frequent forms stay one token · supporting F1

- **Summary**: As the vocabulary grows, the weight on forms kept as one token rises from 53% to 87% for BPE, and weighted F1 falls with it.
- **Runs**: analysis.py at bd3f412 on the Held-out Sloleks 3.2 forms, the Held-out form counts and the Held-out lexeme presence
- **Result**: [Each metric per tokenizer and slice, with the weight on one-token forms and weighted F1 on multi-token forms](tables/metrics-by-tokenizer.csv)
- **Reading**:
  - **A form kept whole has no predicted boundary, so its whole weight counts as missed cuts.** Frequent forms are the first to become single tokens, so the share of weight on them rises for every algorithm, from 56% to 87% for Unigram.
  - **This qualifies [F1] on [H4]: the confirmed metric ranks tokenizers by how many frequent forms they keep whole as much as by where they cut.** On multi-token forms alone weighted F1 no longer falls for Unigram and rises for WordPiece.
  - **Weighted F1 on multi-token forms falling as steeply as on all forms would overturn this.** It falls for BPE, from 0.103 to 0.078, far less steeply than on all forms, from 0.075 to 0.023, so most of the fall comes from forms kept whole.
- **History**:
  - 2026-12-01 first result, analysis commit bd3f412.

### F4 — No candidate levels off by 128k, and they disagree on which direction is better · key

- **Summary**: Every candidate still changes between 64k and 128k for most algorithms; stem integrity improves with vocabulary while the other three get worse.
- **Runs**: analysis.py at bd3f412 on the Held-out Sloleks 3.2 forms, the Held-out form counts and the Held-out lexeme presence
- **Result**: ![Tokens per form, the control, and the four candidates against vocabulary size on the manually checked forms, one line per algorithm, with 95% bands from lexeme resamples. Each panel has its own y range. Tokens per form, paradigm consistency and frequency-weighted boundary F1 fall at every step and stem integrity rises at every step; ending integrity is flat for WordPiece from 32k and for Unigram from 64k to 128k. MorphPiece's line is byte-level BPE's shifted one size up, and BPE's line is hidden behind character BPE's in the paradigm-consistency panel.](figures/candidate-metrics-by-vocab.svg)
- **Reading**:
  - **Three candidates and the control change at all 18 steps, and only ending integrity stops for two algorithms.** It stays within its interval for WordPiece from 32k and for Unigram from 64k to 128k, and moves at the other 15 steps ([vocabulary steps](tables/size-step-by-metric.csv)).
  - **[Q1] is answered: no candidate marks a vocabulary size where its change stops, so none points later experiments to a size.** The directions also conflict, so a report carrying all four would favour the smallest vocabulary on three and the largest on one. The clause is diagnostic: it explains [F2] and does not move the verdict.
  - **Steps whose intervals contain zero for most algorithms at 64k to 128k would overturn the reading.** Only 3 of the 72 candidate steps do.
- **Implication**: The vocabulary size of later tokenizer experiments cannot be set from these metrics; it needs the downstream model scores of tokenizer-downstream-slovenian.
- **History**:
  - 2026-12-01 first result, analysis commit bd3f412.

### F5 — Every tokenizer cuts lexemes unseen in training worse, partly because they are cut into more tokens · key

- **Summary**: Boundary F1 drops by 0.00 to 0.07 on lexemes unseen in the training sample, and the drop grows with vocabulary only for Unigram and MorphBPE.
- **Runs**: analysis.py at bd3f412 on the Held-out Sloleks 3.2 forms, the Held-out form counts and the Held-out lexeme presence
- **Result**: ![Boundary F1 on seen minus unseen held-out lexemes for each tokenizer, both reweighted to one word-class mix, with paired 95% intervals from lexeme resamples. The left panel holds the tokenizers trained without a morpheme table, the right MorphBPE and MorphPiece; MorphPiece at 32k to 128k is left out, since it repeats byte-level BPE at half that size. Gaps run from 0.00 to 0.07 F1; only WordPiece 32k and 64k have intervals that include zero. Unigram's gap grows from 0.01 at 16k to 0.07 at 128k.](figures/unseen-gap-by-tokenizer.svg)
- **Reading**:
  - **Every gap is positive and 22 of 24 intervals lie above zero.** The gap stays near 0.023 for BPE and MorphPiece and near 0.028 for character BPE at every size, grows for Unigram and MorphBPE, and is smallest for WordPiece ([gaps](tables/unseen-gap-by-tokenizer.csv)).
  - **[Q2] is answered, but the gap cannot yet be read as cutting by rule against cutting by memory.** Unseen lexemes are cut into about 0.6 more tokens per form under every tokenizer, 3.94 against 3.29 for BPE at 16k, and boundary F1 changes with the number of tokens whatever the cut quality ([metrics per slice](tables/metrics-by-tokenizer.csv)). The clause is diagnostic and does not move the verdict.
  - **A gap that vanished once seen and unseen forms are matched on length would overturn the memory reading.** No such control was pre-registered.
- **Implication**: An unseen-lexeme score belongs in the sweep report only with a control for form length or token count, which a follow-up would add.
- **History**:
  - 2026-12-01 first result, analysis commit bd3f412; tokens per form on seen and unseen lexemes added after an independent review of the results named the confound.

### F6 — Paradigm consistency and Morph-Consistency rank the tokenizers in opposite directions · minor

- **Summary**: Their Kendall's τ-b over the 21 tokenizers is −0.30: paradigm consistency falls with vocabulary while Morph-Consistency rises.
- **Runs**: analysis.py at bd3f412 on the Held-out Sloleks 3.2 forms, the Held-out form counts and the Held-out lexeme presence
- **Result**: [Each candidate's τ-b with boundary F1, tokens per form, Morph-Edit-Distance and Morph-Consistency](tables/rank-agreement-by-metric.csv)
- **Reading**: Both ask whether a paradigm keeps its stem token, but Morph-Consistency counts shared tokens between word pairs while paradigm consistency counts identical stem cuts, so a report carrying both must say which question each answers.
- **History**:
  - 2026-12-01 first result, analysis commit bd3f412.
  - 2026-12-01 rerun at the conclusion: Morph-Consistency moved in the fourth decimal, since the shared function's pair sampling depends on Python's string hashing; the τ-b is unchanged.
