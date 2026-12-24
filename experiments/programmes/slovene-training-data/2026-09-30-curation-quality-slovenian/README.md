---
title: Curation pipeline quality — Slovenian
slug: curation-quality-slovenian        # MLflow experiment: slm4ie/data/curation-quality-slovenian
short: Curation quality
category: data
line: main-line
branch: exp/curation-quality-slovenian
base_commit: a0b3306
status: concluded
ticket: "#2"
pr: "#11"
mlflow: http://localhost:5555/#/experiments/11
builds_on: []
varies: []
uses: []
tests: []
evidence: {}
types: [assessment]
concluded: 2026-09-30
---

# Curation pipeline quality — Slovenian

How it was built and measured (rounds, design, datasets, methods, decisions,
reproduce) is in [DESIGN.md](DESIGN.md).

## Hypothesis

- **Question**: Does the eight-stage curation pipeline remove low-quality Slovene text without discarding valid domain-specific text?
- **Statement**: The eight-stage curation pipeline removes low-quality records without discarding valid domain-specific text; each stage's drop rate is explained by its intended filter, not by domain or source artefacts.
- **Rationale**: the pipeline's filters were built for English web text, and nobody had checked its drops against labels.
  - **The stages were tuned on English web crawls.** They are Gopher-style heuristics and cross-corpus dedup, both designed for English web text.
  - **An earlier build already lost most of its documents.** The first build lost 30 M of 54 M documents in sentence dedup alone. The quality filter's cap on lines ending in an ellipsis dropped Slovene news articles wholesale, showing one default already misfiring on Slovene prose.
  - **No label had checked the drops.** Whether the rest of the drops are correct had only been judged by intuition.
- **Predictions**: each clause is tested on the stratified sample against the calibrated judge. The thresholds are unchanged since first written.
  - **H1 — Each stage mostly drops bad text**: confirmed if every stage's precision of drops is at least 0.8; refuted if any stage drops mostly good text (precision below 0.6 overall) — the filters would be removing what they should keep ([D8]; measured by [M5]).
  - **H2 — No source is mistreated by a stage**: confirmed if no source has a stage precision below 0.6; refuted otherwise — the filters would suit some sources and not others ([D8]; measured by [M5]).
  - **H3 — What survives is clean**: confirmed if the residual bad rate among kept documents is below 0.1 on every judged dimension; refuted otherwise — bad text would pass the filters ([D8]; measured by [M5]).
  - **H4 — Curated domain text survives**: confirmed if no curated domain source (medical, scientific, legal) loses more than half its documents to a stage whose drops the judge does not confirm; refuted otherwise — domain text would be lost to filters not built for it ([D8]; measured by [M9], [M5]).

## Answer

- **Answer**: What the pipeline keeps can be used as is ([F3]); what it drops cannot be discarded unchecked. Most of what it drops is good Slovene text ([F1]). The loss falls hardest on the curated domain sources the hypothesis set out to protect ([F7]).
- **Limitations**:
  - The judge run behind every judged number agrees with the person at κ 0.43, below the record's own gate ([F12]).
  - The calibration labels reach only web-derived sources, and the adjudication covers 29 documents ([F5]).
  - Pooled rates weigh every source equally, not by size.
  - Stale output files doubled five sources, inflating their dedup drops.
  - Filter timings survive for one group of sources only ([F11]).
  - Only each dedup drop's best twin is checked for survival ([F6]).
  - The judge script logs no token use per request.
  - The near-duplicate rate among kept documents and sentence-dedup drops by reason were not measured.

## Findings

### F1 — Every content filter drops mostly text worth keeping · key

- **Summary**: More than half of what each content filter drops is text the judge would keep.
- **Key number**: 0.44 — drop precision of the language filter, the highest of the four content filters, at the lenient bar
- **Runs**: no runs; `analysis.py` at daeba94 over the judged stratified sample (Sonnet 5 rubric verdicts)
- **Result**: ![At every content filter under half of the dropped documents are bad text, from 44% at the language filter down to 11% at the repetition filter, all left of the 60% line under which the clause is refuted. Purple dots are dropped documents, grey dots kept ones; the solid line is 60% and the dashed line the 80% confirmation bar.](figures/judge-rubric-drop-precision-by-stage.svg) Both rates are at the lenient bar. The dedup stages, read by whether a copy survives, and the intervals and the strict bar are in the stage table under the finding on kept text.
- **Reading**:
  - **Drop precision is low at every content filter.** It falls from under half of drops at the language filter, where text in other languages counts as a correct drop, to about a tenth at the repetition filter. The strict bar, one coherence point stricter, raises every stage but leaves each short of the clause's bar.
  - **[H1] is refuted.** The clause fails if any stage's drop precision, pooled over sources, is below 0.6, and every content filter is below it at both bars. The dedup stages are lower still, but they remove copies rather than bad text, so they are read by whether a copy survives ([F6]).
  - **Only a judge that calls bad text good would overturn this.** The run behind these numbers agrees with the person less closely than the calibration run did. Even correcting for its errors at their worst, three of the four filters stay below the clause's bar ([F12], the two judge runs).
- **Implication**: Both the thresholds and the filters' design need changing: the spam filter's counting rule is a design fault ([F2]). The planned threshold experiment, curation-thresholds-slovenian, tests the changes and confirms them on a fresh, held-back draw ([D10]).
- **History**:
  - 2026-09-29 first result, rubric pass over 8,930 documents at both bars
  - 2026-09-30 language filter rescored with other languages counted as a correct drop ([D8]), raising its drop precision from 33% to 44%
  - 2026-11-18 figure redrawn after a figure review: dedup stages left out, both bars drawn; caption names the right dot colours.

### F2 — A filter's precision depends heavily on the source · key

- **Summary**: The spam filter drops mostly real spam on the fineweb2 web crawl and almost nothing but good text on every curated source.
- **Key number**: 0.90 — spam-filter drop precision on the fineweb2 web crawl, over 40 judged drops
- **Runs**: no runs; `analysis.py` at daeba94 over the judged stratified sample
- **Result**: ![Drop precision is high only on raw web crawls: c4 reaches 93% at the language filter and fineweb2 90% at the spam filter. At the spam, quality and repetition filters every curated source is at 15% or below. Rows run from the highest mean precision down.](figures/judge-rubric-drop-precision-by-source.svg) Blank cells have fewer than 20 judged drops. Most coloured cells rest on 40 dropped documents, so a cell's 95% interval spans about fifteen points either way.
- **Reading**:
  - **Raw web crawls get their drops right far more often than curated sources.** The high cells sit on crawls such as c4, cc100, hplt and fineweb2. At the spam, quality and repetition filters every curated source is at or below 15%. At the language filter the scientific theses (oss) and one legal source (legal_mc4) reach 100% and 80% over 40 drops each.
  - **[H2] is refuted.** The clause needs every source to reach 0.6 at every stage, and most sources fall below it at most stages. The spam filter shows why: it counts every occurrence of a lexicon word, so a repeated ordinary word triggers it. One such word is *replika*, a rebuttal in parliamentary debate.
  - **Neither sampling noise nor the judge run explains the zeros.** Forty drops with no bad text among them put the true rate under about 9%. The judge run sits below the agreement gate ([F12]), but its errors would have to fall on curated sources alone to erase the gap. The cells of coleslaw, a collection of Slovene legal texts, undercount its drops, because that source repeats document ids and the sampler recovers drops by id.
- **Implication**: A per-source switch for each stage would let curated sources skip filters built for web crawls. The pipeline already groups sources by their settings, so the switch is small.
- **History**:
  - 2026-09-29 first result; spam-lexicon mechanism read from the sampled clean drops the same day
  - 2026-09-30 language column rescored under the language rule of the bad-text bar ([D8]); raw crawls such as c4 and fineweb2 rise above 0.6 there, curated sources stay near zero
  - 2026-11-18 Reading corrected after a figure review: at the language filter oss and legal_mc4 reach 100% and 80%, so curated sources are not near zero there; the verdict stands.
  - 2026-11-18 figure redrawn after a figure review: cells under 20 judged drops left blank, rows ordered by mean precision.

### F3 — What the stages keep is clean · key

- **Summary**: Fewer than one in ten documents that any stage keeps is bad text at the lenient bar.
- **Key number**: 0.088 — residual bad rate among the language filter's kept documents, the highest of any stage, at the lenient bar
- **Runs**: no runs; `analysis.py` at daeba94 over the judged stratified sample
- **Result**: [Drop precision and residual bad rate per stage at both bars, with 95% Wilson intervals](tables/stage-decisions.csv)
- **Reading**:
  - **Every stage's kept documents are mostly clean.** The residual bad rate runs from under a twentieth at the quality and repetition filters to under a tenth at the language filter.
  - **[H3] is confirmed at the lenient bar, fixed as primary before any result ([D8]).** The rubric's properties collapse to that one call, as the labelling decision set out ([D4]). At the strict bar up to a quarter of kept text counts as bad. Per source, one crawl's language filter keeps more (c4, 27.5%), a question for [H2].
  - **The rate is likely an overestimate on curated sources.** Where the judge calls kept text bad there, a person agrees less than half the time ([F5], the adjudication). The judge run behind it also sits below the agreement gate ([F12]).
- **History**:
  - 2026-09-29 first result at both bars

### F4 — Asked to choose, the judge prefers the dropped document most often at the spam filter · supporting F1

- **Summary**: Shown one kept and one dropped document side by side, the judge prefers the dropped one in nearly a third of all spam-filter pairs.
- **Runs**: no runs; `analysis.py` at daeba94 over the pairwise pass (Opus 5)
- **Result**: ![The judge prefers the dropped document in 31% of spam-filter pairs, about twice the share at any other filter (7% language, 15% quality, 16% repetition). Grey parts are ties, pairs whose two orders disagree, and pairs where the kept document is better.](figures/judge-pairwise-outcome-by-stage.svg) A pair counts for one side only when the judge gives the same answer with the two documents in both orders. Per-source counts are in `tables/pairwise-outcomes.csv`.
- **Reading**:
  - **The forced choice agrees with the rubric that the language filter is the most accurate, and ranks the spam filter last.** By drop precision the rubric orders the content filters language, spam, quality, repetition ([F1]). By how rarely the dropped document wins, the forced choice orders them language, quality, repetition, spam. The two differ on spam because a forced choice asks whether the dropped text is better, not only whether it is bad.
  - **Dropped text is often as good as kept text, which supports the drop-precision result ([F1]) from a second angle.** A forced choice needs no shared 1-5 scale, the weakest part of the rubric. A different model gave it, so the reading does not rest on one judge's calibration.
  - **Position bias would overturn it, and there is little.** Swapping the two documents changes the answer in under one pair in twenty, so the outcome reflects the documents rather than their order.
- **History**:
  - 2026-09-29 first result, 1,549 pairs asked in both orders
  - 2026-11-18 figure redrawn after a figure review: the dropped-better share starts each bar; caption says what to see.

### F5 — A person confirms the judge on drops but not on keeps · supporting F1

- **Summary**: On sources the calibration never reached, a person sides with the judge on most conflicting drops but on only 5 of 11 conflicting keeps.
- **Runs**: no runs; `analysis.py` at daeba94 over the adjudication labels
- **Result**: [Share of judge and pipeline conflicts where a person sides with the judge](tables/adjudication.csv)
- **Reading**:
  - **The drops the judge calls good text are good text.** Labelling blind to both judge and pipeline, the person sided with the judge on 14 of 18 such drops. Agreement beyond chance cannot be computed here, since every document was drawn because the two disagree.
  - **It extends the calibration behind the drop-precision result ([F1]) to curated sources.** It also qualifies the clean-keeps result ([F3]). There the judge called a parliamentary floor formula, thesis metadata and study notes bad text, where the person kept them.
  - **Twenty-nine documents bound this loosely.** Each interval spans about thirty points either way. Most of the conflicting drops would have to reverse before the judge's reading of the drops could be doubted.
- **History**:
  - 2026-09-30 first result, 29 of 30 drawn conflicts labelled by the project lead

### F6 — Dedup removes real copies, yet some text leaves no copy behind · supporting F1

- **Summary**: Nearly every document the dedup stages drop has a copy, but two in five sentence-dedup drops leave no surviving document holding half their text.
- **Runs**: no runs; `curate_pretraining_corpus.py duplication` at 48d129d, then `analysis.py` at daeba94
- **Result**: [Dropped documents with a twin, and with a twin that reaches the finished corpus, per dedup stage](tables/dedup-twins.csv)
- **Reading**:
  - **The two dedup stages compound.** Exact dedup drops byte-identical copies, but sentence dedup later removes some of the copies it kept. A document dropped as a duplicate can so end with no copy at all, which neither stage's own counts show.
  - **The lost text is good text, so dedup adds to the loss behind [F1].** Of the 369 sampled dedup drops with no surviving twin, from both stages, almost all pass the judge's bar. They fall hardest on the parliamentary sources, where speeches legitimately repeat procedural phrases.
  - **Two effects may overstate the loss.** Only each drop's best twin is checked for survival, so a drop whose other copies survive counts as lost. Also, five sources left the language filter doubled (kzb, legal_mc4, oss, povejmo_vemo_med, solar), because a rerun left old output files beside new ones. Some of their exact-dedup drops are copies the pipeline made, which inflates the share of drops with a twin.
- **Implication**: The two dedup stages must be assessed together. A threshold experiment that tunes one alone misses the text the other removes afterwards.
- **History**:
  - 2026-09-30 first result, all 1,178 sampled dedup drops matched against the corpus

### F7 — Curated domain sources lose most of their text to a filter the judge does not confirm · key

- **Summary**: The quality filter removes most of the medical source, and the judge calls none of the sampled drops bad text.
- **Key number**: 0.83 — share of the medical source's language-filter output that the quality filter removes
- **Runs**: no runs; `analysis.py` at daeba94 over the stage sentinels and the judged sample
- **Result**: ![Two of the five domain sources lose more than half their documents to one stage, both at the quality filter: the medical source 0.83 and the scientific theses (oss) 0.69. The other three stay below the line: coleslaw 0.48, legal_mc4 0.35 at exact dedup, and kas 0.29.](figures/curate-largest-stage-loss-by-domain-source.svg)
- **Reading**:
  - **The quality filter is the largest single loss for most sources** ([every source's losses, stage by stage; asterisked sources reached the language filter doubled by stale output files, so their shares are of that filter's output](figures/curate-losses-by-source.svg)). It removes about four in five of the medical source's documents that reach it. After every stage 1.5% of its converted documents remain; the doubling it carried from the language filter is removed again by dedup. The scientific theses (oss) also lose most of theirs at that filter, and one in ten of their sampled quality drops is bad text.
  - **[H4] is refuted.** The clause fails when a medical, scientific or legal source loses more than half its documents to a stage whose drops the judge does not confirm. The medical source does so at the quality filter, where none of its 40 sampled drops is bad text ([F2], the per-source precision). The scientific theses (oss) lose 0.6883 at the quality filter, and the judge confirms only 4 of 40 sampled drops (0.10, 0.04–0.23), so oss also meets the refutation (the oss row of [H4] in `clause-readings.csv`).
  - **A judge blind to what makes medical text bad would overturn it.** The person-checked conflicts give no sign of that ([F5]), but they include only two medical documents, and the judge run sits below the agreement gate ([F12]).
- **Implication**: Curated domain sources need their own quality settings or a way to skip the quality filter. Both are testable in the planned threshold experiment.
- **History**:
  - 2026-09-30 first result from the stage sentinels
  - 2026-11-18 Result moved to a figure of each domain source's largest single-stage loss against one half; the losses figure stays as an overview.

### F8 — Surviving text reads as ordinary Slovene · minor

- **Summary**: Every source's surviving text is identified as Slovene with full confidence, and a Slovene lexicon recognises at least nineteen in twenty of its words.
- **Runs**: no runs; `curate_pretraining_corpus.py describe` at daeba94 over 2,000 finished documents per source
- **Result**: [Length, type-token ratio, out-of-vocabulary rate and language-identification confidence per source](tables/corpus-profile.csv)
- **Reading**: The surviving text is Slovene throughout, so no source carries a hidden share of foreign-language text into the corpus.
- **History**:
  - 2026-09-30 first result

### F9 — Medical text all but vanishes from the finished corpus · minor

- **Summary**: Web text makes up over three quarters of the finished corpus's words, and medical text about one in ten thousand.
- **Runs**: no runs; `analysis.py` at daeba94 over the statistics stage
- **Result**: [Documents and words per domain before and after curation](tables/domain-mix.csv)
- **Reading**: The curated domains were small to begin with, and curation cuts the medical one hardest ([F7], the per-source losses).
- **History**:
  - 2026-09-30 first result

### F10 — Licence-restricted sources hold about a fifth of the corpus · minor

- **Summary**: The four sources whose licences bar redistribution hold about a fifth of the finished corpus's words.
- **Runs**: no runs; `analysis.py` at daeba94 over the statistics stage and `configs/data/extract.yaml`
- **Result**: [Documents and words from open and gated sources](tables/gated-totals.csv)
- **Reading**: A public release of this corpus would hold about 5.6 billion words rather than 7.2 billion.
- **History**:
  - 2026-09-30 first result

### F11 — Sentence dedup takes most of the compute of the corpus-wide stages · minor

- **Summary**: Sentence deduplication uses about three quarters of the processor time of the stages that run once over the whole corpus.
- **Runs**: no runs; `analysis.py` at daeba94 over the executor logs of the tracked build (MLflow 90765f34b34a45d080507c7150b2a454)
- **Result**: ![Sentence dedup takes 390 of the 529 processor hours spent on the stages that run once over the whole corpus, 74%; statistics takes 134 hours and exact dedup 5.](figures/curate-cpu-hours-by-stage.svg) The four content filters run once per group of sources that share settings, and every group writes its logs to the same folder, so only the last group, the news source, left timings, from a June run. They are in `tables/throughput.csv`.
- **Reading**: On the one source whose filter timings survive, the spam filter costs far less per document than any other filter, so the case for changing it rests on the text it drops ([F2]).
- **History**:
  - 2026-09-30 first result, checked within 3% against the build log's stage times
  - 2026-11-18 figure redrawn after a figure review: one bar per corpus-wide stage; the June filter timings stay in the table.

### F12 — Two runs of the same judge agree with each other more than with the person · supporting F1

- **Summary**: The judge run behind the findings agrees with the person at κ 0.43, short of the calibration run's 0.66.
- **Runs**: no runs; `analysis.py` at daeba94 over the calibration labels and both judge runs
- **Result**: [Agreement of each judge run with the person, and of the two runs with each other](tables/calibration-agreement.csv) Both runs used the same model and rubric; the calibration run went through the Batch API and the full-sample run, judged later, through the command line.
- **Reading**:
  - **The gate was passed by one run and the findings use another.** Only the calibration run meets the κ gate against the person's labels ([D5], the calibration gate). The two runs still agree with each other on the keep-or-drop call for most of the calibration set.
  - **This weakens, but does not reverse, the drop-precision result ([F1]).** Against the person, the run errs about as often toward bad as toward good. Suppose every drop it calls bad is truly bad, and the person's bad-text rate among its clean drops sits at the top of its interval ([F5]). The spam, quality and repetition filters still stay below the clause's bar.
  - **Re-judging the sample the calibration run's way would settle it.** The reading would reverse only if far more of the drops the judge calls clean were bad text than the person found.
- **Implication**: The tuning experiment should read its gate on the same judge run its findings use, with the backend and settings fixed for both.
- **History**:
  - 2026-09-30 first result, found while writing the agreement table; kept as a stated limitation rather than re-judging, at the project lead's call
