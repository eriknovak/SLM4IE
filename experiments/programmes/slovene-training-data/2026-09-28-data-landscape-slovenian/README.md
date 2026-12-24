---
title: Open Slovene data landscape — KPI coverage
slug: data-landscape-slovenian             # MLflow experiment: slm4ie/data/data-landscape-slovenian
short: Open Slovene data survey
category: data
line: main-line
branch: exp/data-landscape-slovenian
base_commit: a0b3306
status: concluded
ticket: "#1"
pr: "#7"
mlflow: http://localhost:5555/#/experiments/12
builds_on: []
types: [lineage]
concluded: 2026-09-28
---

# Open Slovene data landscape — KPI coverage

How it was built and measured (rounds, design, datasets, methods, decisions,
reproduce) is in [DESIGN.md](DESIGN.md).

## Hypothesis

- **Question**: Do open Slovene text sources hold enough native medical and scientific text and documents to meet KPI 2 and KPI 4 without synthetic data?
- **Statement**: Open-access Slovene text sources, catalogued by domain, size, annotation and document length, contain enough medical and scientific material to meet KPI 2 and KPI 4 without synthetic data.
- **Rationale**: Nobody had written down what Slovene text exists openly beyond what the project already downloads.
  - **The project downloads 22 Slovene sources and knows little else.** Nobody has recorded what else exists openly, under what licence, in what domain, and whether it is annotated.
  - **Earlier survey work left an intuition that medicine is the gap, and no notes.** The project's pretraining corpus build, the pipeline that downloads, filters and deduplicates its sources and counts words per source, makes it concrete. Medicine finished at 352 documents and 808,176 words, a hundred times smaller than the next smallest domain.
  - **Only a search outside the repo can tell the two readings apart.** The gap is either a fact about Slovene or a fact about which sources were picked.
- **Predictions**: Each clause counts openly downloadable Slovene datasets outside the download registry, written in Slovene rather than translated or machine-generated ([D11]), with tokens estimated at two per word ([D6]). An example is one document.
  - **H1 — Medicine has enough native text to pretrain on**: confirmed if it reaches 500,000 estimated tokens (KPI 4); refuted if it falls short under every access filter — medical pretraining then needs the multilingual fallback or synthetic data ([D6], [D11]; measured by [M5]).
  - **H2 — Medicine has enough native examples**: confirmed if it reaches 10,000 documents (KPI 2); refuted if it falls short under every access filter — medical examples then have to be built or synthesised ([D7], [D11]; measured by [M5]).
  - **H3 — Science has enough native text to pretrain on**: confirmed if scientific plus academic datasets reach 500,000 estimated tokens; refuted if they fall short under every access filter ([D6], [D11]; measured by [M5]).
  - **H4 — Science has enough native examples**: confirmed if scientific plus academic datasets reach 10,000 documents; refuted if they fall short under every access filter ([D7], [D11]; measured by [M5]).
  - **Read beside the clauses, not as clauses**: annotated information-extraction examples per domain, the second reading of KPI 2 ([D7]), are reported but decide no clause.

## Answer

- **Answer**: Open native Slovene text covers science on both KPIs ([F3]) and medicine on tokens, but not medicine on examples. Medicine has plenty of native words and too few native documents to count as examples ([F2]).
- **Limitations**:
  - Under open access, medicine's document total reads `unknown` by the missing-size rule ([D9]) only because of one sentence collection with no document unit. The verdict reads it as a miss.
  - Tokens are estimated at two per word until the project tokenizer exists.
  - The journal's word count is extrapolated from a sample of about forty articles.
  - Only rows the keyword reading marked non-native were checked against their sources; a native row it misread stays native.
  - The three gated `texdata` sets are catalogued but unsized; access was never granted.
  - Source families beyond the eight searched were not covered.

## Findings

### F1 — Open Slovene medicine is mostly not written in Slovene · key

- **Summary**: Medicine holds 3.04M open documents, of which 24,757 were written in Slovene; the rest is translation and machine output.
- **Key number**: 24,757 — open medical documents written in Slovene, of 3.04M open medical documents
- **Runs**: 2a6651164b83452f9dddcb00b72a6038
- **Result**: ![Share of each domain's openly downloadable documents by how the Slovene text came to exist, native, translated or machine-generated, with the domain's total beside its name and medicine's row outlined. Six domains are fully native and general web is 97% native; academic, legal and other are 50 to 60% native. Medicine is 0.8% native, 24,757 of 3.04M documents, with the rest about half translated and half machine-generated.](figures/documents-by-domain-and-provenance.svg)
- **Reading**:
  - **Medicine is the only domain where translated and machine-written documents far outnumber native ones.** Everywhere else most documents were written in Slovene. Medicine's total is carried by instruction sets, prompt-and-answer pairs written to train chat models, and by one medical question set translated from English and annotated automatically.
  - **Medical examples reach KPI 2 only as machine output.** [H2] is refuted as the Statement meant it: open medical documents pass KPI 2's threshold only when machine output counts, and the Statement excludes it. Most of the native remainder is PoVeJMo-VeMo-Med, a corpus of Slovene medical texts the project already downloads, which the clause also excludes.
  - **A native medical corpus at scale would overturn it.** None turned up in the eight searched source families. Three Hugging Face datasets from the `texdata` account, gated so they open only on request, are no such candidate. Two are machine-translated from English, and the third is general Slovene web and Wikipedia text ([M7]).
- **Implication**: Medical examples for KPI 2 cannot be collected from open native data. They have to be built, or found beyond the source families this survey searched.
- **History**:
  - 2026-09-19 first result, from the catalogue at the second Hugging Face pass [M2]
  - 2026-09-28 access to the three gated `texdata` sets, requested 2026-09-22, still ungranted; the reading no longer names them as candidates
  - 2026-09-28 the `texdata` sets described from their checked provenance ([M7]): two machine-translated, one general native text. Lineage rerun at e32f209, replaces run 9877583f146a4ba486c42382e64087c3
  - 2026-09-28 Summary corrected to the native count after the sizing pass ([M6]); lineage rerun at b453686, replaces run e953aa30cf0948f9be2e6fcb3658bdde
  - 2026-11-18 figure redrawn after a figure review: each domain stacked into native, translated and machine-generated shares.

### F2 — Medicine's new native supply is large in words and small in documents · key

- **Summary**: The four new native medical sources counted by this experiment hold about 7.9M words, thirty times KPI 4, in under four thousand documents.
- **Key number**: 7.9M — words in the four new native medical sources this experiment counted
- **Runs**: 2a6651164b83452f9dddcb00b72a6038
- **Result**: [Items and words counted for each new native medical source](tables/native-medical-sizes.csv)
- **Reading**:
  - **The national medical journal, Zdravniški vestnik, carries almost all of the new words.** Its Slovene articles, sized from a fixed-seed sample ([M6]), hold most of the total, and the Slovene Wikipedia's medicine category most of the rest. The case reports and the guidelines list are small: the reports are few once sentences are grouped, and most guideline links are dead.
  - **Native medical text is plentiful and native medical documents are not.** [H1] is confirmed: new native text clears KPI 4 many times over, even at the rough two-tokens-per-word estimate ([D6]). [H2] is refuted: native medical documents outside the registry stay under ten thousand under every access filter, and even that count holds the journal three times ([7,056 native medical documents outside the registry when open, 9,336 counting every access filter, against KPI 2's 10,000; science passes at once; 10 of the 18 medical datasets under every filter give no document count](figures/new-native-documents-by-domain-and-access.svg)).
  - **Only a different unit of example would overturn it.** The one open native medical source left unsized, the CURLICAT corpus, is a collection of sentences with no documents to count. Counting sentences or paragraphs as examples would clear KPI 2 easily; counting documents, nothing in reach adds more than a few thousand.
- **Implication**: Medical pretraining text can be grown from open native sources, so the multilingual fallback is a choice rather than a necessity. Medical information-extraction examples have to be built.
- **History**:
  - 2026-09-19 first result, from the catalogue at the second Hugging Face pass [M2]: the domain read `unknown`, with no sized dataset at all
  - 2026-09-21 revised: registry rows take the corpus build's word count when the source reports none ([D6]); the verdict moved from `unknown` to `yes` on held data
  - 2026-09-22 revised: the four reachable new sources fetched and counted ([M6]); KPI 4 now met on new supply, title and Summary changed with it
  - 2026-09-29 Reading gives each clause its own verdict sentence; figures redrawn with the report's light-plate palette. Lineage rerun at ce19752, replaces run e3e60479801b4a339e8a38107c448ca9
  - 2026-11-18 figure of the native medical documents against the KPI 2 threshold added after a figure review.

### F3 — Science clears both KPIs on native prose alone · key

- **Summary**: Native science outside the download registry reaches 147,291 open documents and 33.6M estimated tokens, both far past their thresholds.
- **Key number**: 147,291 — open native science documents outside the download registry
- **Runs**: 2a6651164b83452f9dddcb00b72a6038
- **Result**: [Native supply outside the download registry, per Prediction domain and access filter](tables/supply-by-clause.csv)
- **Reading**:
  - **Science clears both thresholds under the open filter alone.** Science here is scientific plus academic datasets, each counted once ([D5]). Loosening access only adds to totals already past both thresholds.
  - **Both science clauses hold on native text outside the registry.** [H3] and [H4] are confirmed: the totals count only native text outside the download registry, as the clauses require. The margin is wide enough that the rough token estimate ([D6]) cannot change it, and the datasets reporting no size could only raise it.
  - **Only the annotated reading of KPI 2 falls short, and it decides no clause.** No scientific dataset carries information-extraction annotation, so under that second reading ([D7]) science supplies pretraining text but no ready-made extraction examples.
- **Implication**: Science needs no further sourcing for pretraining. Information-extraction evaluation in the scientific domain has to be built, not found.
- **History**:
  - 2026-09-19 first result, from the catalogue at the second Hugging Face pass [M2]
  - 2026-09-28 revised: decided on native supply outside the registry, each row counted once, as the clauses require; the earlier total included registry rows. Lineage rerun at b453686

### F4 — The catalogue is mostly supply the project does not use · supporting F3

- **Summary**: 266 of the 295 catalogued Slovene datasets are outside the download registry.
- **Runs**: 2a6651164b83452f9dddcb00b72a6038
- **Result**: [The catalogue, one row per dataset](tables/catalogue.csv)
- **Reading**:
  - **Nine in ten catalogued datasets are ones the project does not download.** The catalogue finds nearly every registry entry; the two it misses are not openly published.
  - **This qualifies science clearing both KPIs on native prose ([F3]).** Science clears its thresholds on new supply, not only on what is already downloaded, through its new scientific and academic datasets.
  - **The headline overstates what matters.** Most of the surplus is general-web and miscellaneous text, where every threshold is long cleared. A registry that already held the scientific datasets would undo the qualification.
- **Implication**: The new scientific and academic rows are the shortlist for the next corpus build; the general-web surplus is not worth ingesting.
- **History**:
  - 2026-09-19 first result, from the catalogue at the second Hugging Face pass [M2]

### F5 — An aggregator re-lists a twentieth of the catalogue · minor

- **Summary**: 13 CLARIN.SI datasets arrive a second time through ELG and would otherwise be counted twice.
- **Runs**: 2a6651164b83452f9dddcb00b72a6038
- **Result**: [The catalogue, one row per dataset](tables/catalogue.csv), `mirrors` column
- **Reading**: Merging on the normalised dataset name ([D10]) keeps every per-domain total free of these double counts.
- **History**:
  - 2026-09-19 first result, from the catalogue at the second Hugging Face pass [M2]
  - 2026-09-28 corrected to ELG alone: no LINDAT row merged into a CLARIN.SI one

### F6 — Machine-made Slovene is rare in the catalogue and gathers in medicine · supporting F1

- **Summary**: Of 65 checked datasets, 7 are machine-translated and 6 synthetic, against 24 human translations; five of the six synthetic sets are medical.
- **Runs**: 2a6651164b83452f9dddcb00b72a6038
- **Result**: ![Checked datasets per provenance class, each bar split into medical and other domains. Human translations lead, followed by bilingual resources and mixed sets. Medical datasets are rust and other domains grey. Synthetic sets are almost all medical (5 of 6), while human translations split about evenly (13 medical of 24). The bar of datasets found native counts rows the keyword reading had flagged wrongly.](figures/datasets-by-provenance-class.svg)
- **Reading**:
  - **Most non-native datasets are human translations or bilingual resources, not machine output.** Of the rows checked ([M7]), professional translation memories and parallel corpora outnumber machine-translated and synthetic sets together. Five rows the keyword reading flagged turned out to be native Slovene.
  - **This qualifies medicine's machine-written majority ([F1]).** Machine output is uncommon across the catalogue, but five of the six wholly synthetic sets are medical, and they hold about half of the domain's documents. Medicine's shortfall is a property of that domain's open supply, not of the catalogue as a whole.
  - **Native rows misread as native would overturn the proportion.** Only rows the keyword reading flagged were checked, so a machine-translated set described without the usual words would still count as native.
- **History**:
  - 2026-09-28 first result, from the provenance check ([M7])
  - 2026-09-29 Result drawn as a figure; the table stays under `tables/`. Lineage rerun at 918a2f0
  - 2026-11-18 Summary and caption corrected after a figure review: they now quote the figure's counts, and human translations are also mostly medical.

### F7 — Google Translate is the translation system named most often · minor

- **Summary**: Of 15 datasets involving machine translation, 10 name a system; Google Translate is named by 5 and DeepL by 2.
- **Runs**: 2a6651164b83452f9dddcb00b72a6038
- **Result**: ![Datasets involving machine translation, counted under each system their card or paper names. One dataset names three systems, so the bars sum to 17 for 15 datasets. Google Translate is behind 5 datasets and DeepL behind 2; five other systems are behind one each, and 5 datasets name none.](figures/datasets-by-translation-system.svg)
- **Reading**: The named systems range from Google Translate and DeepL to language models used as translators, so no single system's errors dominate the machine-translated Slovene.
- **History**:
  - 2026-09-28 first result, from the provenance check ([M7])
  - 2026-09-29 Result drawn as a figure; the table stays under `tables/`. Lineage rerun at 918a2f0
  - 2026-11-18 figure redrawn after a figure review, each system counted once per dataset; caption corrected, DeepL is also behind two datasets.
