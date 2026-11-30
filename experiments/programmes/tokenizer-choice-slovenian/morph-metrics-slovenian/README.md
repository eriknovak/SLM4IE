---
title: Whether new morph metrics separate Slovene tokenizers that morpheme-boundary F1 cannot tell apart
slug: morph-metrics-slovenian  # analysis-only: no MLflow experiment
short: New morph metrics
category: validation
branch: exp/morph-metrics-slovenian
base_commit: 258df65
status: draft
kind:
ticket: "#89"
pr:
mlflow:
builds_on: [morph-gold-slovenian]
varies: []
uses:
  - subword-tokenizers/byte-level-bpe
  - subword-tokenizers/character-bpe
  - subword-tokenizers/wordpiece
  - subword-tokenizers/unigram
  - subword-tokenizers/morphbpe
  - subword-tokenizers/morphpiece
tests: []
evidence: {}
types: [metric-validity]
concluded:
---

# Whether new morph metrics separate Slovene tokenizers that morpheme-boundary F1 cannot tell apart

## Hypothesis

- **Question**: Do paradigm consistency, stem integrity, ending integrity, frequency weighting and lexemes unseen in training separate Slovene tokenizers that morpheme-boundary F1 scores alike?
- **Decision it informs**: Which morph metrics the shared tokenizer sweep report carries, and which join the tokenizer metrics that tokenizer-downstream-slovenian tests against model scores. A confirmed clause adopts its metric in both places; a refuted one drops it from both.
- **Builds on**:
  - `morph-gold-slovenian`: it fixed the Sloleks 3.2 gold, scored on the manually checked forms first, and left open whether metrics beyond boundary F1 separate tokenizers that it ranks alike. It also asked for a levelling rule built on the bootstrap intervals.
- **Disclosure**: numbers seen: the parent's tables were read before the bars were set. Its frequency-weighted boundary F1 on all forms, with unpaired intervals, separates 31 of the 40 pairs that unweighted boundary F1 ties. MorphPiece at each vocabulary size scores as byte-level BPE at half that size. The tie margin of 0.005 F1 and the 99.9% share behind merging were set after [M5] counted the ties under the paired rule alone: 4 of 276 comparisons.
- **Statement**: each of four candidate metrics separates at least a quarter of the tokenizer comparisons that morpheme-boundary F1 ties. It also ranks the tokenizers differently enough from both boundary F1 and tokens per form that it copies neither.
- **Rationale**:
  - **Boundary F1 scores many tokenizer pairs alike on the score the project reads first.** On the manually checked forms, 40 of the 276 pairs among the 24 tokenizers have overlapping 95% intervals. That count uses two separate intervals. All tokenizers share the same bootstrap draws, so a paired interval on each difference is far narrower. It separates all but 4 pairs, often by differences of a few thousandths of F1 that change no choice of tokenizer. A tie is therefore a paired interval that lies inside ±0.005 F1. That holds for 10 of the 210 comparisons left once tokenizers that cut alike are merged. Eight of the 10 are one algorithm at two vocabulary sizes, mostly byte-level and character BPE ([tied pairs](tables/scoping-tied-pairs.csv), [D3]).
  - **A metric that only follows vocabulary size would pass a bare pair count.** Most tied pairs are one algorithm at two sizes, and tokens per form changes at every size step for every algorithm. A candidate must therefore also differ from tokens per form ([D8]).
  - **Boundary F1 counts cut points and ignores where in the word they fall.** A tokenizer that cuts the stem into pieces and one that keeps it whole can score alike if their extra cuts balance. Stem integrity and ending integrity ask about the two parts separately. Paradigm consistency asks whether a lexeme's stem is cut the same way in all of its inflected forms, which a model needs to share what it learns across forms.
  - **Rare forms and unseen words weigh differently in use than in the lexicon.** Boundary F1 counts every distinct form once, whatever its frequency in text. Weighting by corpus count scores the cuts a model meets most. Lexemes the tokenizer never saw in training show whether it cuts morphemes by rule or by memory.
  - **MorphPiece at each size cuts held-out forms as byte-level BPE does at half that size.** MorphPiece at 32k scores 0.0849 on manual-form boundary F1, as BPE at 16k does, and the same holds one size up twice. Half of MorphPiece's vocabulary is reserved for morphemes from its table, and held-out forms are not in the table. They cut all but 101 to 148 of the 166,782 manual held-out forms alike. Tokenizers that cut nearly every form alike are one comparison, not two ([D7]).
  - **The data can carry the bars, but not a pair count on unseen lexemes.** The manually checked held-out forms number 166,782. Among the held-out lexemes, 1,625 manually checked ones with 15,269 forms never occur in the 2 GB training sample. That is about a tenth of the lexemes, so their intervals are about three times wider than the gaps between tied pairs. The unseen score is therefore read as a measured gap, not against the bar ([Q2]). Counts are in [held-out lexemes by presence in the training sample](tables/scoping-unseen-lexemes.csv). No tokenizer is retrained, so the cost is scoring time alone.
- **Predictions**: every clause is read on the 24 tokenizers of morph-gold-slovenian, six algorithms at 16k, 32k, 64k and 128k vocabulary ([D1]). Tokenizers that cut at least 99.9% of the manual held-out forms alike count as one ([D7]). Each metric is scored on the manually checked held-out forms of the Sloleks 3.2 gold ([D2]), with a 95% interval from a bootstrap over lexemes. A metric separates two tokenizers when the paired interval of their difference excludes zero. The tied comparisons are those whose paired interval of the boundary F1 difference lies inside ±0.005 F1 ([D3]).
  - **H1–H4 — The metric separates tokenizers that boundary F1 ties, without copying boundary F1 or tokens per form**: confirmed if it separates at least a quarter of the tied comparisons, and its Kendall's τ-b interval lies below 0.9 against boundary F1 and below 0.9 in absolute value against tokens per form. Refuted if it separates fewer than a quarter, or either τ interval lies at or above 0.9 — the metric then adds nothing those two do not show, and is dropped. Inconclusive if it separates a quarter or more and a τ interval straddles 0.9 ([D4], [D8]; measured by [M4]).
    - H1 — paradigm consistency
    - H2 — stem integrity
    - H3 — ending integrity
    - H4 — boundary F1 weighted by corpus frequency
  - **Q2 · diagnostic · measured — How much worse does each tokenizer cut lexemes it never saw in training?**: read on the per-tokenizer gap, boundary F1 on seen held-out lexemes minus on unseen ones, on manual forms, reweighted to one word-class mix. Reported as the gap with its paired 95% interval per tokenizer. The answer says whether an unseen-lexeme score belongs in the sweep report ([D5]; measured by [M4]).
  - **Q1 · diagnostic · measured — Where does each candidate metric stop changing as the vocabulary grows?**: read on each metric against vocabulary size per algorithm. Reported per size step as the paired difference with its interval, read as rises, falls or within its interval. The answer feeds the vocabulary sizes later tokenizer experiments train ([D6]; measured by [M4]).
  - **Verdict rule**: confirmed when H1 to H4 are all confirmed; refuted when all four are refuted. Some confirmed with the rest refuted or inconclusive is partial, the adopted-subset reading: the confirmed metrics are adopted and the others dropped. Inconclusive when none is confirmed and at least one is inconclusive.
  - **Read beside the clauses, not as clauses**: each metric on all held-out forms and per word class (noun, adjective, verb); the tied comparisons separated within one algorithm and across algorithms; each candidate's τ with Morph-Edit-Distance and Morph-Consistency; for H4, the share of weight on forms kept as one token and weighted F1 on multi-token forms; Q2 on the 16 tokenizers that train without a morpheme table; the count of comparisons boundary F1 leaves unseparated under the paired rule and under the unpaired one; forms and lexemes scored per metric and slice.
- **Outcome**: open

## Rounds

### R1 — five candidate metrics on the existing 24 tokenizers

- **Opened**: 2026-11-30
- **Tests**: whether any metric beyond boundary F1 earns a place in the sweep report before the tokenizer-to-model study fixes its metric set.
- **Clauses**: H1, H2, H3, H4, Q1, Q2
- **Budget**: analysis only, a few hours of local CPU for scoring; ends early if a metric cannot be computed on the gold's cuts.
- **Pre-registered at**: 31f39c4
- **Closed**:

## Design

- **What counts as separating**: two tokenizers are separated by a metric when the 95% bootstrap interval of their difference, computed on the same resampled lexemes, excludes zero. Counting: unigram at 128k against MorphBPE at 16k on boundary F1, whose difference stays positive in every resample. Not counting: byte-level BPE at 64k against MorphPiece at 128k, which cut 99.9% of the manual held-out forms alike and count as one tokenizer.
- **What counts as tied**: boundary F1 ties two tokenizers when the paired 95% interval of their difference lies inside ±0.005 F1. Tied: byte-level BPE at 16k against 32k, interval 0.0020 to 0.0032. Not tied: WordPiece at 32k against 64k, interval −0.0129 to −0.0062, past the margin.
- **Inputs**: the 24 tokenizers, the held-out Sloleks 3.2 gold forms, and the training and evaluation samples of morph-gold-slovenian, described in `## Datasets`.
- **Method / factors**: one pass from the parent's tokenizers to four clause readings and two measured gaps.
  - Fix the tied comparisons of boundary F1 under the paired rule, merging tokenizers that cut alike ([M5])
  - Mark each held-out lexeme as seen or unseen in the training sample ([M1])
  - Score every tokenizer on the three new metrics and on tokens per form, form by form ([M2])
  - Score boundary F1 weighted by frequency and split by seen and unseen lexemes ([M3])
  - Bootstrap every metric over lexemes, count separated tied comparisons and compute τ ([M4])
  - Factors: the metric is scientific. The algorithm and the vocabulary size span the population being ranked. The gold, the slice and the samples are fixed by the parent ([D1], [D2]).
- **Metrics**: primary the share of tied comparisons a metric separates, and its Kendall's τ-b with boundary F1 and with tokens per form; secondary paradigm consistency, stem integrity, ending integrity, frequency-weighted boundary F1 and the seen-minus-unseen gap — each defined in `experiments/GLOSSARY.md`.
- **Protocol**: analysis-only: no runs; `analysis.py` recomputes every result from the tokenizer files, the gold and the samples.
- **Compute**: local CPU — scoring 24 tokenizers on about 540,000 held-out forms, and one counting pass over the 2 GB training sample, take a few hours on four workers.
- **People**: none — the experiment needs no annotation or review hours.
- **Data access**: Sloleks 3.2 — an unreleased file the lexicon's author shared directly, already on disk from the parent.
- **External dependency**: none — the analysis calls no hosted model, API or service.

## Datasets

- **Held-out Sloleks 3.2 forms** (derived from Sloleks stem-ending split; silver labels): one item is one inflected form of a held-out lexeme, cut into stem and ending, with its lexeme id and its manual or automatic status. It is morph-gold-slovenian's frozen gold, `final/morph-golds-heldout-forms/sloleks.jsonl.gz` in that experiment's data folder, built 2026-10-22 and read unchanged ([D1], [D2]). [Size and slices](tables/dataset-heldout-forms-summary.csv) [Lexemes and forms per word class, status and presence in the training sample](tables/dataset-heldout-forms-statistics.csv)
- **Held-out form counts** (derived from Curated corpus split; none labels): one item is one held-out form with its count in morph-gold-slovenian's evaluation sample, `final/heldout-form-counts/eval-sample.jsonl.gz` there, read unchanged. The count plus one weights each form in [H4]. The occurrences per word class, status and presence sit in the held-out forms table. [Lexemes and forms per word class, status and presence in the training sample](tables/dataset-heldout-forms-statistics.csv)
- **Training sample** (split of Curated corpus split; none labels): one item is one document of the 2 GB sample all 24 tokenizers trained on, `final/sweep-vocab-size/corpus_sample.txt.gz` in morph-gold-slovenian's data folder, drawn 2026-10-22. It is searched once for the held-out forms ([M1]); its documents, words and bytes per source are tabled in morph-gold-slovenian.
- **Held-out lexeme presence** (derived from Held-out Sloleks 3.2 forms and Training sample; none labels): one item is one held-out lexeme with a flag, seen when any of its forms occurs as a word in the training sample ([M1], [D5]). It is written as `final/heldout-lexeme-presence/train-sample.jsonl.gz` in this experiment's data folder. [Lexemes and forms per word class, status and presence in the training sample](tables/dataset-heldout-forms-statistics.csv)

## Methods

### M1 — Mark each held-out lexeme as seen or unseen in the training sample

- **Input**: the held-out Sloleks 3.2 forms, one row per distinct form with its lexeme id, and the 2 GB training sample of morph-gold-slovenian.
- **Output**: one flag per held-out lexeme id, written to a data file the scoring reads.
- **How**: a word in the sample is a maximal run of letters, digits and hyphens, lowercased. A lexeme is unseen when none of its held-out forms, lowercased, occurs as such a word. The lexeme id is the gold's own, the one the parent's bootstrap resamples. The flags go to `final/heldout-lexeme-presence/train-sample.jsonl.gz` in the experiment's data folder (key `paths.lexeme_presence`).
- **Code**: `analysis.py::find_forms_in_sample` searches the sample in chunks of 5,000 documents, `analysis.py::lexeme_presence` sets the flags; run as `analysis.py data`.

### M2 — Score every tokenizer on the three new metrics and on tokens per form

- **Input**: each of the 24 tokenizers and the held-out gold forms, each cut into a stem and an ending, which may be empty.
- **Output**: per form, tokens per form, stem integrity and ending integrity; per lexeme, paradigm consistency. Each tokenizer's per-form values are cached under `interim/tokenizer-form-scores/` in the experiment's data folder, the stem cut kept as a 64-bit digest of its pieces.
- **How**:
  1. Tokenize each form and map every token to its character span. A form that any tokenizer does not tile with spans is left out of every metric for all tokenizers, so all are scored on the same forms; every held-out form is tiled by all 24.
  2. Tokens per form is the number of tokens.
  3. Stem integrity is 1 when no token boundary falls strictly inside the stem and, for a form with an ending, a boundary falls at the stem's end. Otherwise 0. A one-token form with an ending therefore scores 0.
  4. Ending integrity is scored on forms with a non-empty ending: 1 when a boundary falls at the ending's start and none inside it, else 0.
  5. The stem cut of a form is the tuple of tokens that overlap the stem, so a token straddling stem and ending differs between forms. Paradigm consistency is, per lexeme with at least two scored forms, the share of its forms whose stem cut equals the lexeme's most common one.
- **Code**: `slm4ie/tokenizers/metrics.py::morph_part_stats` scores each form, `metrics.py::paradigm_consistency` each lexeme.

### M3 — Score boundary F1 weighted by frequency and split by seen and unseen lexemes

- **Input**: the per-form boundary counts of each tokenizer, the evaluation-sample count of each form, and the flags of [M1].
- **Output**: per-form boundary counts with a weight, the count plus one, and the seen or unseen flag, for the bootstrap of [M4].
- **How**:
  1. Every metric is a ratio of two sums over forms, so one bootstrap over lexemes serves all of them. Boundary F1 is $2\,TP / (P + G)$; the weighted form multiplies each form's $TP$, $P$ and $G$ by $w = n + 1$, with $n$ the form's count in the evaluation sample.
  2. Stem integrity and tokens per form divide by the number of forms; ending integrity by the forms with an ending.
  3. Paradigm consistency gives each form of a lexeme with $k \ge 2$ forms the value $c / k$ over $1 / k$, $c$ being the lexeme's consistency, so the ratio of sums is the mean over lexemes.
  4. Boundary F1 on seen and on unseen lexemes weights each form of a word class $j$ by $s_j / s_j^{g}$: $s_j$ is the class's share of all forms in the slice, $s_j^{g}$ its share within the group. Both groups then carry one word-class mix.
- **Code**: `analysis.py::form_table` collects the weights and flags, `analysis.py::metric_ratios` builds the ratios, `analysis.py::class_mix_weights` reweights the groups.

### M4 — Bootstrap every metric over lexemes, count separated tied comparisons and compute τ

- **Input**: the per-form and per-lexeme values of [M2] and [M3] for all tokenizers, and the tied comparisons of [M5].
- **Output**: per metric and tokenizer a value with its 95% interval; per metric the tied comparisons it separates under the paired rule, and its τ-b with boundary F1 and with tokens per form, each with an interval, in `tables/clause-readings.csv`. The seen-minus-unseen gaps of [Q2] and the size-step differences of [Q1] with paired intervals.
- **How**:
  1. Bootstrap every metric of [M3] on five slices: the manual forms, all forms, and the manual nouns, adjectives and verbs. Each slice draws 2,000 resamples of its own lexemes, shared by every metric and tokenizer (`analysis.py::bootstrap_slice`).
  2. For each tied comparison of [M5] and each candidate, take the 2.5th and 97.5th percentiles of the per-draw difference. The candidate separates the pair when that interval excludes zero (`separation_rows`).
  3. Over the 21 tokenizers left after merging ([D7]), compute Kendall's τ-b between the candidate and boundary F1, and between the candidate and tokens per form, at the point and on each draw. The interval is the 2.5th and 97.5th percentiles of the draws; for tokens per form, of $|\tau|$ (`clause_rows`).
  4. Read each clause by its rule: refuted when the candidate separates fewer than $\lceil 0.25\,T \rceil$ of the $T$ tied comparisons, or a τ interval lies at or above 0.9; confirmed when it separates enough and both intervals lie below 0.9; inconclusive otherwise (`bar_outcome`, keys `clauses.separated_share`, `clauses.tau_bar`).
  5. For [Q1], take the paired difference between neighbouring vocabulary sizes of one algorithm and read it as rises, falls or within its interval ([D6], `size_step_rows`). For [Q2], take boundary F1 on seen minus unseen lexemes per tokenizer with its paired interval (`unseen_gap_rows`).
  6. Beside the clauses, τ-b with Morph-Edit-Distance (bootstrapped as a mean over forms) and with Morph-Consistency (a point estimate per tokenizer, so no interval) (`rank_agreement_rows`).
- **Code**: `experiments/programmes/tokenizer-choice-slovenian/morph-metrics-slovenian/analysis.py`, run as `analysis.py scores`.

### M5 — Fix the tied comparisons of boundary F1 under the paired rule

- **Input**: the parent's 24 tokenizers and the 166,782 manual held-out forms of the Sloleks 3.2 gold, every one of which all 24 tokenizers tile. The parent's cached per-form counts are no longer on disk, so each tokenizer is scored again.
- **Output**: `tables/scoping-tied-pairs.csv`, one row per tied comparison, and `tables/scoping-merged-tokenizers.csv`, the tokenizer each one is compared as ([D7]).
- **How**:
  1. Tokenize each form and record its true positive, predicted and gold boundaries, and the set of offsets where its tokens meet (`analysis.py::score_tokenizer`).
  2. Merge tokenizers, in table order, into the first group whose first member meets at the same offsets on at least 99.9% of the forms (`merge_alike`, key `ties.alike_share`).
  3. Draw 2,000 resamples of the 16,978 manual lexemes, the same draws for every tokenizer, and compute boundary F1 $= 2\,TP / (P + G)$ per draw from the per-lexeme sums: $TP$ true positive boundaries, $P$ predicted and $G$ gold ones (`bootstrap_ratios`, keys `stats.*`).
  4. For each pair of group representatives, take the 2.5th and 97.5th percentiles of the per-draw difference. The pair is tied when both lie inside ±0.005 (`paired_comparisons`, `is_tied`, key `ties.margin`).
- **Code**: `experiments/programmes/tokenizer-choice-slovenian/morph-metrics-slovenian/analysis.py` — written by labflow:build.

## Decisions

### D1 — Score the parent's 24 tokenizers without retraining any

- **Decision**: the population is the 24 tokenizers morph-gold-slovenian trained, read from its data folder. No tokenizer is retrained.
- **Why**: the tied pairs are defined on these tokenizers, so the new metrics must be read on the same ones. Retraining would also cost the 31 hours MorphBPE needs at 128k.
- **History**:
  - 2026-11-30 (before runs) first version.

### D2 — Read every metric on the manually checked forms first

- **Decision**: each clause is read on the manually checked held-out forms. All forms and each word class are reported beside it.
- **Why**: the parent found that the manual forms rank the tokenizers differently from all forms, and made the manual-forms score the primary one ([morph-gold-slovenian:F2]).
- **History**:
  - 2026-11-30 (before runs) first version, as the parent's Next asked.

### D3 — Tie and separate tokenizers by the paired interval of their difference

- **Decision**: two tokenizers are separated on a metric when the 95% interval of their difference, over lexeme resamples shared by all tokenizers, excludes zero. Boundary F1 ties them when that interval lies inside ±0.005 F1. The tied comparisons are fixed by [M5] on the manual forms before the clauses are pre-registered.
- **Why**: all tokenizers are scored on the same lexemes, so their scores move together across resamples, and two separate intervals call real differences ties. The paired interval, though, separates all but 4 of 276 pairs, often by a few thousandths of F1. A tie should mean a difference too small to change a choice, which a margin states.
- **Alternatives**:
  - Non-overlap of two separate intervals: the scoping rule, 24 overlapping pairs among the 21 compared tokenizers; kept beside the clauses as the unpaired count.
  - A paired interval that contains zero: 4 tied comparisons, so the quarter bar would confirm on one pair.
  - Overlapping separate intervals for the ties with the paired rule for separation: boundary F1 already separates most of those pairs by the paired rule.
- **History**:
  - 2026-11-30 (before runs) first version with non-overlapping intervals.
  - 2026-11-30 (before runs; user) changed to the paired interval after the design review showed shared resamples make separate intervals too wide.
  - 2026-11-30 (before runs; user) ties set by a ±0.005 F1 margin after [M5] found 4 paired-rule ties. The choice was made on a count of 21 over the unmerged 276 pairs; merging per [D7] leaves 10 of 210.

### D4 — Adopt a metric that separates a quarter of the tied comparisons and stays below τ 0.9

- **Decision**: a metric is adopted when it separates at least a quarter of the tied comparisons, rounded up, and its τ-b interval lies below 0.9 against boundary F1 and below 0.9 in absolute value against tokens per form ([D8]).
- **Why**: a quarter of the ties is enough to change which tokenizer a study picks within an algorithm. τ at 0.9 or above means the metric reorders almost nothing and only repeats the other score.
- **Alternatives**:
  - Measured with no bar: leaves adoption to judgement after the numbers are seen.
  - A fixed count of 10 of 40: tied to the unpaired scoping count, which the paired rule replaces ([D3]).
- **History**:
  - 2026-11-30 (before runs; user) 10 of 40 tied pairs and τ below 0.9 with boundary F1, chosen at planning.
  - 2026-11-30 (before runs; user) restated as a quarter of the paired-rule ties, with the tokens-per-form ceiling added after the design review.
  - 2026-11-30 (before runs; user) the ties now follow the margin rule of [D3], so the bar is 3 of 10.

### D5 — Call a lexeme unseen when none of its forms occurs in the training sample

- **Decision**: a held-out lexeme is unseen when none of its forms occurs as a word in the 2 GB training sample, matched case-insensitively with the word rule of [M1]. The unseen score is read as a measured gap, seen minus unseen, reweighted to one word-class mix ([Q2]).
- **Why**: the parent's holdout hides lexemes from the morpheme table only, and a hidden lexeme may still appear in the corpus. Only absence from the training text tests whether a tokenizer cuts words it never met. The slice holds a tenth of the lexemes, too few for a pair count.
- **Alternatives**:
  - The parent's table holdout: it repeats the existing protocol and tests nothing new.
  - A fifth clause against the pair-count bar: a refutation would only mean the slice is small.
- **History**:
  - 2026-11-30 (before runs; user) chosen at planning.
  - 2026-11-30 (before runs; user) moved from a bar to a measured gap after the design review. The morpheme table of MorphBPE and MorphPiece may hold an unseen lexeme's stem, so [Q2] is also read on the 16 tokenizers without a table.

### D6 — Read each vocabulary step as rises, falls or within its interval

- **Decision**: for each metric, algorithm and step between neighbouring vocabulary sizes, the paired difference with its 95% interval reads rises when the interval lies above zero, falls when below, and within its interval otherwise.
- **Why**: the parent's quarter rule read changes narrower than their intervals as gains or falls ([morph-gold-slovenian:F3]). The paired rule uses the same test as the clauses and names the direction.
- **History**:
  - 2026-11-30 (before runs) first version, as the parent's Next asked.
  - 2026-11-30 (before runs; user) given a direction and the paired interval after the design review.

### D7 — Count tokenizers that cut nearly every held-out form alike as one

- **Decision**: tokenizers whose token boundaries agree on at least 99.9% of the manual held-out forms are merged into one before comparisons are formed. The group is compared as its first member in table order. Three pairs merge: MorphPiece at 32k, 64k and 128k with byte-level BPE at 16k, 32k and 64k.
- **Why**: MorphPiece at each size cuts held-out forms as byte-level BPE at half that size, since its reserved table vocabulary never applies to them. Their metrics differ only through the 101 to 148 forms they cut apart. Counting such pairs would make the bar unreachable for reasons unrelated to the metric.
- **History**:
  - 2026-11-30 (before runs; user) added after the design review.
  - 2026-11-30 (before runs; user) loosened from every form to 99.9% of forms, since no two tokenizers cut every manual form alike.

### D8 — Score tokens per form as a control a candidate must not copy

- **Decision**: tokens per form on the same manual forms is scored through the same pipeline, and a candidate's τ-b with it must lie below 0.9 in absolute value ([D4]).
- **Why**: most tied comparisons are one algorithm at two sizes, and tokens per form changes at every size step. Without the control, a metric that only follows vocabulary size would pass the bar.
- **Alternatives**:
  - Reading the control beside the clauses only: leaves a fertility copy adoptable.
- **History**:
  - 2026-11-30 (before runs; user) added after the design review.

## Findings

## Verdict

## Reproduce
