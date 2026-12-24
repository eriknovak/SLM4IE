---
title: KPI coverage of the curated Slovene corpus under source and document-level domain labels
slug: kpi-coverage-slovenian  # MLflow experiment: slm4ie/data/kpi-coverage-slovenian
short: KPI coverage check
category: data
branch: exp/kpi-coverage-slovenian
base_commit: bb8c5ad
status: concluded
ticket: "#3"
pr: "#31"
mlflow: http://localhost:5555/#/experiments/15
builds_on:
  - curation-thresholds-slovenian
  - curation-quality-slovenian
  - data-landscape-slovenian
varies: []
uses: []
tests: []
evidence: {}
types: [assessment]
concluded: 2026-10-21
---

# KPI coverage of the curated Slovene corpus under source and document-level domain labels

How it was built and measured (rounds, design, datasets, methods, decisions,
reproduce) is in [DESIGN.md](DESIGN.md).

## Hypothesis

- **Question**: Does the curated Slovene corpus meet the project's four data targets, under source labels and under document-level domain labels?
- **Builds on**:
  - `curation-thresholds-slovenian`: the curation-thresholds experiment found that per-source filter settings keep about a quarter more good text than the shared pipeline, and left the per-domain volumes of that loosened build untabled.
  - `curation-quality-slovenian`: the curation-quality experiment's judge gave every sampled document a domain, kept as gold for a planned domain classifier, and read four in a hundred kept web documents as medical. This experiment builds that classifier and counts the medical documents inside the web crawls.
  - `data-landscape-slovenian`: the data-landscape survey found open native Slovene text covers science on both targets and medicine only on tokens. That survey counted what exists; this experiment reads the corpus the project actually built, and asks whether medical text hidden inside the web crawls changes the medical verdict.
- **Statement**: the curated Slovene corpus meets all four data targets, and medicine clears the examples target only once each document carries its own domain label rather than its source's.
- **Rationale**:
  - **Every document currently carries its source's domain, so medical text inside the web crawls is invisible.** The web crawls hold more than three quarters of the corpus. In the judged sample of the curation-quality experiment, four in a hundred kept web documents were read as medical by the judge, which projects to about a million web documents on the baseline build. Even at a precision of 0.8 that is far past the ten thousand documents the examples target asks for.
  - **Under source labels the targets split cleanly.** The statistics stage already shows science past both targets and medicine past the token target but far short of the document target on both builds, so only the medical document count can change its verdict.
  - **A shortfall has two possible causes that call for different follow-ups.** A domain that had the material before curation and lost it points at a filter to tune. A domain that never had it points at the open datasets the landscape survey catalogued, or at building examples.
  - **The data can carry the bars, by the counts on disk.** Both builds, baseline and loosened, have a finished statistics stage with per-domain documents and words, and clear the corpus-wide and per-domain token targets even with the four gated sources removed. The judged sample holds 637 documents the judge called medical, 196 of them outside the medical source, and the judge agrees with a person on medical-or-not in 142 of 145 hand-labelled documents. The classifier pass over the roughly 41 million documents of the loosened build is one tracked run of a few CPU hours. Counts in [the per-domain totals of both builds](tables/scoping-domains-by-build.csv) and [the judged gold per domain](tables/scoping-gold-by-domain.csv).
- **Predictions**: every clause is read on the final corpus of the validated build ([D1]), with a token counted as a word times two, a document as one example, and a domain assigned by source label or by the document-level classifier ([D2]); a pass is a total above its target.
  - **H1 — The corpus holds enough Slovene text as a whole**: confirmed if the final corpus exceeds five billion estimated tokens both with every source and with the gated sources removed; refuted if either count falls short — the public release would then need more open text before any domain question matters ([D1]; measured by [M6]).
  - **H2 — Science and medicine each hold enough text to pretrain on**: confirmed if the scientific-plus-academic domain and the medical domain each exceed half a million estimated tokens under source labels; refuted if either falls short — that domain's text would then be a source gap or a curation loss to attribute ([D1]; measured by [M6]).
  - **H3 — Medicine reaches the examples target only when documents are labelled individually**: confirmed if medical documents stay below ten thousand under source labels and exceed ten thousand under document labels; refuted if the document-level count also stays below ten thousand — medical examples would then have to be built, not found, even inside the web crawls ([D1], [D2]; measured by [M6]).
  - **H4 — Science reaches the examples target under both labelling rules**: confirmed if scientific-plus-academic documents exceed ten thousand under source labels and under document labels; refuted if either count falls short — the per-document reading would then show that the source label over-credits science ([D1], [D2]; measured by [M6]).
  - **Q1 — Where does each shortfall arise, before curation or at a filter stage?**: read on the table of documents per domain at every curation stage of both builds ([M1], [M7]), where a domain that had the material at the converted stage and lost it is a curation loss naming the stage, and one that never had it is a source gap; robust if the stage or gap named is the same on the loosened and the baseline build — the answer feeds the follow-up, a filter to tune or the catalogue datasets that would close the gap ([D1]; measured by [M7]). Added 2026-10-20 at the data phase.
  - **Read beside the clauses, not as clauses**: the classifier's macro-F1 and per-domain precision on the judged gold; the second reading of the examples target, annotated extraction examples per domain from the landscape catalogue; the same per-domain totals on the baseline build.

## Answer

- **Answer**: Yes, the curated corpus meets all four data targets once each document carries its own domain label ([F1]). Tokens clear by wide margins under either labelling rule. Only the medical examples target depends on the rule, and it clears only when the web crawls' medical pages are counted ([F3]).
- **Caveat**: the classifier's medical precision off the medical source sits exactly on its floor of 0.8, but the medical count stays above target at any precision of 0.01 or more ([F1]).
- **Limitations**:
  - Under source labels the medical source counts about three copies per distinct leaflet after conversion ([F2]).
  - The gate is read on the judged gold, which over-represents dropped text, and its medical precision sits exactly on the floor ([D3]).
  - Every count is in documents, not distinct texts, and the classifier reads only each document's first 2,000 characters ([M4]).
  - Tokens are estimated as two per word, never counted with a tokenizer ([M1]).
  - The baseline build is read beside the loosened build, never as the verdict ([D1]).

## Findings

### F1 — Every data target clears under document-level labels, and under source labels only the medical examples target misses · key

- **Summary**: Medical documents miss the examples target under source labels and clear it a hundredfold under document labels, while every other count clears under both.
- **Key number**: 1,057,731 — medical documents under document-level labels in the loosened build's final corpus, against a target of 10,000
- **Runs**: c90d350793274d64b766a2cf089bc49b, the classifier pass over the loosened build, and 355409bfde9e42029c96f3d2be95b6a1, the same pass over the baseline build, both under `slm4ie/data/kpi-coverage-slovenian` ([M5]); `analysis.py` at 024330f over their totals and the statistics stage of both builds ([M6]).
- **Result**: ![Each data target's count as a multiple of its target, on a log scale, one panel per build; grey dots are source labels, violet dots document-level labels, and the dashed line is the target itself, a multiple of one. The corpus rows show one dot, since the corpus total does not depend on the labelling rule. On the loosened build the medical document count sits at 0.59 of its target under source labels and at 106 times it under document labels, and science documents move from 17 to 96 times. On the loosened build every token count sits past a thousand times its target except medical tokens under source labels, at 44 times, and the whole corpus, at 4.5 times its five billion with every source and 3.5 times on the open sources alone. The baseline build passes and misses the same counts, with medical documents under source labels at 0.04 of the target and medical tokens under source labels at 3.4 times. The target table linked from the Reading holds twenty-eight counts per build: the corpus in tokens and in words, with and without the gated sources, and science and medicine in tokens, words and documents under both labelling rules and both source sets.](figures/kpi-target-multiple-by-rule.svg)
- **Reading**:
  - **All but four of the fifty-six counts sit above their target, and the four misses are the medical document count under source labels.** The misses fall on both builds, with and without the gated sources. Under source labels the medical count is the one medical leaflet source after both dedup stages. Under document labels it is what the TF-IDF classifier that passed the gate ([D3]) assigned medical, mostly from the web crawls ([F3]). [The table of every count against its target](tables/kpi-pass-by-rule.csv) also reads each target counting one token per word instead of two; no pass changes.
  - **[H1], [H2], [H3] and [H4] are each confirmed on the loosened build.** The corpus holds over four times the tokens H1 asks for, over three times without the gated sources, and science and medicine each far exceed H2's tokens. Medicine misses the examples target under source labels and clears it under document labels, as H3 predicts; science clears it under both, as H4 predicts. The medical count under document labels stays above its target as long as at least one in a hundred documents labelled medical truly is medical. The gate measured 0.80 off the medical source. The baseline build gives the same four verdicts.
  - **A classifier whose precision collapsed on the corpus would overturn the document-label reads.** The gate is read on the judged gold, which over-represents dropped text, not on the corpus itself.
- **Implication**: The verdict can be written on the loosened build, since all four bars hold. What remains is where the source-label medical shortfall comes from ([F2]), which decides whether the follow-up is a filter to tune or a dataset to add.
- **History**:
  - 2026-10-21 first result, from the two classifier passes and the statistics stage of both builds, read on the twelve merged labels ([D2]) with the TF-IDF classifier that passed the gate ([D3])
  - 2026-11-18 figure redrawn after a figure review: one panel per build, the two cited multiples printed, the target dashed.

### F2 — The medical shortfall under source labels is a source gap, since the medical source never held enough distinct texts · key

- **Summary**: The medical source falls below the examples target at exact dedup, which removes only copies, so only a new dataset can close the gap.
- **Key number**: 5,941 — medical-source documents left in the loosened build's final corpus, against a target of 10,000
- **Runs**: no run; `analysis.py` at 024330f over the per-stage document counts of both builds ([M1], [M7]) and the landscape catalogue's row for the medical source.
- **Result**: ![The medical source's documents after every curation stage, as grouped bars per build on a linear axis from zero, with the dashed line at the examples target of ten thousand. Both builds start from 23,542 converted documents. The loosened build keeps 23,181 through the four content filters, then exact dedup removes two thirds and sentence dedup a quarter of what is left, down to 5,941. The baseline build's quality filter cuts the source to 3,599 and the stages after it to 367. The converted count is about three times the source's 7,924 byte-distinct texts, since the release ships each leaflet in two files and repeats it per medicine. The publisher's own deduplicated file holds 5,841 texts, since many texts differ only in quote marks. Either way the source holds under ten thousand distinct texts. The loosened final count sits a hundred above 5,841 because the quote-mark variants survive exact dedup. The attribution rows are in the table linked from the Reading.](figures/funnel-medical-documents-by-stage.svg)
- **Reading**:
  - **Both builds start with more than twice the target and end below it, at different stages.** The attribution rule ([M7]) names the first stage after which the medical source holds no more than the target. That is exact dedup on the loosened build and the quality filter on the baseline. [The attribution table](tables/gap-attribution-by-stage.csv) reads the same without the gated sources, since the medical source is open.
  - **[Q1] is partial: each build's shortfall is attributed, but the builds name different stages, so the clause's robustness test, the same cause on both builds, fails.** The source's release ships every leaflet twice, as an original and a deduplicated file, and the original repeats a leaflet per medicine. The curation-thresholds experiment traced every medical drop at exact dedup to such a copy. The publisher's deduplicated file holds 5,841 texts, so the source never had ten thousand distinct documents. The rule calls this a curation loss at exact dedup, but that stage removes only copies. The baseline's quality filter does remove medical text, yet the loosened build keeps the source through that filter and still ends below the target. Repairing a filter therefore cannot close the gap, so the cause is a source gap.
  - **A medical source with more than ten thousand distinct texts before curation, lost at a filter, would overturn this reading.** The loosened build keeps the source through the quality filter, and its distinct texts still fall short.
- **Implication**: Closing the medical examples gap under source labels means adding a dataset, not tuning a filter. The [open catalogue datasets in the medical domain](tables/gap-catalogue-datasets.csv) show the native ones are small, each medical journal archive under three thousand documents, and the large ones translated or machine-written.
- **History**:
  - 2026-10-21 first result, from the per-stage counts of both builds ([M1]) and the attribution rule ([M7]); the copy origin follows finding F6 of the curation-thresholds experiment, which traced the medical source's exact-dedup drops to copies inside the source
  - 2026-11-18 figure redrawn after a figure review as grouped bars on a linear axis.

### F3 — Medical documents under document labels come almost entirely from the web crawls · supporting F1

- **Summary**: The web crawls supply nineteen in twenty of the documents the classifier labels medical, and the medical leaflet source fewer than one in a hundred.
- **Runs**: c90d350793274d64b766a2cf089bc49b and 355409bfde9e42029c96f3d2be95b6a1, the classifier passes over the loosened and the baseline build ([M5]); `analysis.py` at 024330f over their per-source totals ([M6]).
- **Result**: ![Documents the classifier labels medical in each source, per build, each source named with its kind and the largest at the top; sources under 3,000 documents in both builds are summed as other sources. On the loosened build the five largest are web crawls: culturax with 276,533, fineweb2 with 272,639, hplt with 145,553, c4 with 129,554 and classla_web_sl with 73,341. The medical leaflet source povejmo_vemo_med keeps 5,919 of its 5,941 documents under the medical label, and the news source holds 26,836; web crawls hold 1,016,973 of the 1,057,731 medical documents, 96%. The per-source rows are in the source table linked from the Reading.](figures/corpus-medical-documents-by-source.svg)
- **Reading**:
  - **The medical count is spread over eight web crawls rather than resting on one.** The largest single source, the gated culturax crawl, holds about a quarter of the medical documents, and removing all four gated sources leaves three quarters, as the open-source rows of the [per-source table](tables/corpus-documents-by-source.csv) show. The medical leaflet source keeps nearly every one of its documents under the medical label, so the classifier agrees with the source label where one exists.
  - **This is the mechanism the pass under document labels ([F1]) rests on: the medical examples sit inside general web text, not in a medical dataset.** It also means the count's precision is the classifier's precision on web documents, the off-source read the gate measures ([D3]), and not its precision on leaflets, which is near one.
  - **Finding that the web documents labelled medical are mostly one site's boilerplate or copies of one leaflet would overturn the reading that these are about a million distinct medical examples.** The classifier reads each document's first 2,000 characters alone, and the pass counts documents, not distinct texts.
- **History**:
  - 2026-10-21 first result, from the two classifier passes
  - 2026-11-18 figure redrawn after a figure review: each source named with its kind, small sources summed.

### F4 — The classifier's medical precision holds on the gold documents each final corpus still keeps · supporting F1

- **Summary**: On the test gold each final corpus still holds, off-source medical precision stays above its floor on both builds while macro-F1 slips below 0.7.
- **Runs**: c90d350793274d64b766a2cf089bc49b and 355409bfde9e42029c96f3d2be95b6a1, which recorded the gold ids each final corpus holds ([M5]); `analysis.py` at 024330f over the frozen TF-IDF fit ([M4], [M6]).
- **Result**: [The gate's metrics read again on the test-side gold documents found in each final corpus: documents, macro-F1, medical precision over all of them and off the medical source, and medical recall off the source.](tables/classifier-tfidf-gate-by-final-corpus.csv)
- **Reading**:
  - **The documents the corpus keeps are easier for the classifier on medicine and harder on average.** The gold was drawn with up to forty kept and forty dropped documents per source and stage, so the test side holds many documents the pipeline removed. Just over half of it survives in the loosened final corpus and about a third in the baseline's. On the survivors, off-source medical precision is 0.82 on the loosened build and 0.85 on the baseline. Macro-F1 falls below its floor on each, by about two hundredths.
  - **This supports the medical count under document labels ([F1]) and leaves the gate's verdict as it stands.** The gate is read once on the whole test side ([D3]), where the classifier passed. This second read describes the corpus the count was taken on, where the medical precision is at least as high. The lower macro-F1 falls on the other eleven labels, whose counts bear on no target except science. Science's document count is about a hundred times its target, so it holds at any precision above one in a hundred.
  - **An off-source medical precision below the floor on the kept documents would overturn the support.** The read rests on a few dozen medical assignments off the source, so a handful of mislabels would move it.
- **History**:
  - 2026-10-21 first result, from the gold ids the two classifier passes found

### F5 — Annotated extraction examples exist for science but not for medicine in native Slovene · minor

- **Summary**: The catalogue holds one native science dataset with extraction spans above ten thousand documents and no native medical one above a hundred.
- **Runs**: no run; `analysis.py` at 024330f over the landscape catalogue ([M7]).
- **Result**: [Catalogue datasets annotated with extraction spans, per domain, with their access, provenance, document count and whether the count clears the examples target.](tables/catalogue-ie-examples-by-domain.csv)
- **Reading**: Read as annotated examples, the examples target holds for science on the native KAS-term dataset alone and for medicine only through the machine-translated HUMADEX dataset, so native medical extraction examples must still be built.
- **History**:
  - 2026-10-21 first result, from the landscape catalogue
