---
title: Curation filter thresholds — Slovenian
slug: curation-thresholds-slovenian     # MLflow experiment: slm4ie/data/curation-thresholds-slovenian
short: Curation thresholds
category: data
branch: exp/curation-thresholds-slovenian
base_commit: 2ece205
status: concluded
ticket: "#5"
pr: "#30"
mlflow: http://localhost:5555/#/experiments/13
builds_on: [curation-quality-slovenian]
varies: []
uses: []
tests: []
evidence: {}
types: [tuning]
concluded: 2026-10-20
---

# Curation filter thresholds — Slovenian

How it was built and measured (rounds, design, datasets, methods, decisions,
reproduce) is in [DESIGN.md](DESIGN.md).

## Hypothesis

- **Question**: Do filter settings chosen per source let each content filter drop mostly the text it targets, and mostly bad text, on a fresh draw held back from tuning?
- **Builds on**:
  - `curation-quality-slovenian`: the curation-quality experiment found that every content filter drops mostly text worth keeping. It also found that how well a filter decides swings with the source. It measured the pipeline without changing it, and left the repair to this experiment.
- **Statement**: Once each source takes its own route through the content filters, with retuned thresholds, each filter mostly drops the text it is built to catch. The spam, quality and repetition filters then also mostly drop bad text, on a fresh draw held back from tuning.
- **Rationale**: the earlier audit points to settings, not to the filters themselves.
  - **The filters sort in the right direction.** In the earlier audit, kept text beat dropped text at every content filter when the judge compared them in pairs. The filters are miscalibrated, not inverted.
  - **Their failures sit on particular sources.** The spam filter drops mostly real spam on the raw web crawls and mostly clean prose on curated sources. The quality and repetition filters decide at about a coin flip on the medical and academic sources.
  - **The causes are known and fixable.** Parliamentary rebuttals hit a spam term, and patient leaflets repeat dosage lines by design. Gopher's thresholds were tuned on English web text, not on Slovene curated prose.
- **Predictions**: every clause is read on the fresh draw, judged only after the thresholds are frozen. A rate is read pooled over sources, and on each source the filter still runs on with at least 20 judged drops. Each filter is judged on its own target ([D1]): the language filter on non-Slovene text, the spam filter on spam, the quality filter on ill-formed text, the repetition filter on repeated furniture.
  - **H1 — The language filter drops text that is not Slovene**: confirmed if at least 0.6 of its drops are judged not Slovene, pooled and on every source; refuted if any rate falls below 0.5 — the filter would be removing Slovene text ([D2]; measured by [M7]).
  - **H2 — The spam filter drops spam**: confirmed if at least 0.6 of its drops are judged adult or spam, pooled and on every source it runs on; refuted if any rate falls below 0.5 — routing and the repaired term list would not have fixed it ([D2]; measured by [M7]).
  - **H3 — The quality filter drops ill-formed text**: confirmed if at least 0.6 of its drops score coherence 2 or lower or are labelled garbage, pooled and on every source; refuted if any rate falls below 0.5 — its floors would still misread Slovene prose ([D2]; measured by [M7]).
  - **H4 — The repetition filter drops repeated furniture**: confirmed if at least 0.6 of its drops are labelled boilerplate or garbage, pooled and on every source; refuted if any rate falls below 0.5 — its limits would still catch text that repeats by design ([D2]; measured by [M7]).
  - **H5 — The spam, quality and repetition filters drop bad text**: confirmed if each one's drop precision at the lenient bar is at least 0.6, pooled and on every source it runs on; refuted if any falls below 0.5 — a filter could hit its target and still discard usable text ([D2]; measured by [M7]).
  - **Q1 — Does the loosened build keep more good text without a kept corpus more than two points dirtier than the baseline's?**: read on the rise of the loosened build's volume-weighted residual bad rate above the baseline's, with its 95% interval, and on the good documents it keeps beyond the baseline's; answered yes when it keeps more and the low end of the interval is at most two points — the answer says whether the loosened settings can go into the shared corpus while no H clause can be called ([D17]; measured by [M12]). Note added 2026-10-19: the amended question, agreed on 2026-10-15, at the project lead's call.
  - **Read beside the clauses, not as clauses**: the share of bad text among kept documents per stage; retention per source, with the medical, scientific, legal and parliamentary sources called out; the corpus total against KPI 3 and the medicine and science totals against KPI 4 ([D4]); per-domain counts at every stage from the document-level domain classifier of the planned KPI coverage experiment, once it exists.

## Answer

- **Answer**: Whether each filter now drops what it targets cannot be told, but the loosened settings keep a quarter more good text. No clause is called, since every judge run sits below the agreement gate ([F9]). The amended question ([D17]) is answered yes ([F12]), and the gain landed where the per-route estimate put it ([F10]).
- **Limitations**:
  - Every judged number rests on a run below the gate ([F9]).
  - The three builds were judged in separate runs, the baseline's on the earlier audit's draw.
  - About forty judged kept documents per source leave the rise's interval ten points wide ([F12]).
  - Kept is read before the dedup stages.
  - The loosened build's tokens per domain were not tabled; it only loosens filters.
  - The third draw covers only changed filters and sources ([D13]), so the language and spam clauses rest on the fresh draw, which became tuning evidence.
  - The amended bar's interval rule came after its point estimate was seen ([D17]).
  - The medical source's count is about three times its distinct texts ([F6]).

## Findings

### F1 — Removing the double counting leaves each source's retention almost unchanged · minor

- **Summary**: Every source keeps within three points of the share it kept in the earlier audit's build, except the student-essay source solar.
- **Runs**: 6af9c1e7f8c942e08aeddef25666a9f2, the baseline rebuild under `slm4ie/data/curate`; `analysis.py` over its stage sentinels and the earlier audit's source funnel table.
- **Result**: ![Change per source in the share of converted documents that reaches the finished corpus, from the earlier audit's build to the baseline build; the band marks changes within three points. Only solar leaves it, rising 32 points from 0.55 to 0.87; the next largest change is siparl's 2.7 points. Sources marked with an asterisk were doubled in the audit's build, and the two sources only in that build are not shown.](figures/curate-retention-by-build-and-source.svg)
- **Reading**: The earlier audit's per-source picture still holds as the starting point for tuning, since solar's rise only undoes the doubled converted count its old share was computed on.
- **History**:
  - 2026-10-08 first result, from the baseline rebuild ([D5])
  - 2026-11-18 figure redrawn after a figure review as the change per source against a three-point band.

### F2 — The quality filter is still the largest single loss on every curated domain source · minor

- **Summary**: The quality filter drops four in five of the medical source's documents, the largest loss of any source at any stage.
- **Runs**: 6af9c1e7f8c942e08aeddef25666a9f2, the baseline rebuild under `slm4ie/data/curate`; `analysis.py` over its stage sentinels and the statistics stage.
- **Result**: ![Where each source's converted documents went, stage by stage, in the baseline build; grey is what reaches the finished corpus. The quality filter (orange) is the largest loss on the medical source (povejmo_vemo_med, top row, 83%) and on the scientific theses (oss, 69%).](figures/curate-losses-by-source.svg)
- **Reading**: The quality filter is the largest single loss on the curated domain sources, so the medical and academic route is where retuning its floors can win back the most text.
- **History**:
  - 2026-10-08 first result, from the baseline rebuild ([D5])
  - 2026-11-18 retitled after a figure review: the filter drops more than half of only two curated domain sources, the medical source and oss.

### F3 — The baseline corpus clears every volume target · minor

- **Summary**: About 14.8B estimated tokens remain, nearly three times the corpus target, and every domain clears the per-domain target.
- **Runs**: 6af9c1e7f8c942e08aeddef25666a9f2, the baseline rebuild under `slm4ie/data/curate`; `analysis.py` over the statistics stage.
- **Result**: [Estimated tokens per domain in the baseline corpus and in the earlier audit's build, against the KPI threshold each is held to](tables/curate-tokens-by-domain.csv)
- **Reading**: The volume rule that bounds tuning ([D4], the corpus and per-domain token floors) binds only on medicine, whose single source could lose about two thirds of what it keeps before falling under its floor.
- **History**:
  - 2026-10-08 first result, from the baseline rebuild ([D5])

### F4 — Every source keeps more of its documents under the routes · minor

- **Summary**: Every source keeps a larger share of its converted documents under the routes, and the corpus keeps 0.60 of what it converted.
- **Runs**: f7810f13462d4f089b7814b359be3feb, the candidate-routes build under `slm4ie/data/curation-thresholds-slovenian`; `analysis.py` at 4425f23 over its stage sentinels beside the baseline rebuild's.
- **Result**: ![Share of each source's converted documents that reaches the finished corpus, in the baseline build (light dot) and the candidate-routes build (dark dot), grouped and coloured by route, largest rise first. Every source keeps more. The seven largest rises are all on the medical-and-academic and curated-prose routes, such as oss from 0.21 to 0.87; the largest raw-crawl rise is c4, from 0.39 to 0.59.](figures/curation-routes-retention-by-build-and-source.svg)
- **Reading**: The largest rises sit on the medical-and-academic and curated-prose routes, where the scientific source oss goes from keeping one document in five to seven in eight. The routes win back text where the earlier audit found the filters most wrong, before any threshold is tuned.
- **History**:
  - 2026-10-12 first result, from the candidate-routes build with the committed routes as the first candidate ([M1])
  - 2026-10-14 revised from the second candidate build (run f7810f13…, replacing daca0abb…), with the curated-prose quality settings of [D9]; the corpus share rose from 0.58 to 0.60, all of it on curated prose
  - 2026-11-18 figure redrawn after a figure review: rows grouped and coloured by route, largest rise first.

### F5 — The quality filter drives the gain, through the repaired letter rule and the curated-prose floors · minor

- **Summary**: On every source the quality filter is the stage that drops less; the language, spam and repetition filters move a few points at most.
- **Runs**: f7810f13462d4f089b7814b359be3feb, the candidate-routes build under `slm4ie/data/curation-thresholds-slovenian`; `analysis.py` at 4425f23 over its stage sentinels and the baseline rebuild's.
- **Result**: [Change in the share of each source's converted documents that every stage drops, candidate-routes build minus baseline. A negative value is text the stage no longer drops.](tables/curation-routes-loss-change-by-stage-and-source.csv)
- **Reading**: The repaired letter rule ([D8], counting only tokens that are not punctuation) alone makes the quality filter drop 0.10 to 0.31 less on the raw web crawls. On curated prose, the lower letter floor and the news source's switched-off ellipsis rule ([D9]) add to that.
- **History**:
  - 2026-10-12 first result, from the candidate-routes build ([M1])
  - 2026-10-14 revised from the second candidate build (run f7810f13…, replacing daca0abb…); retitled, since the curated-prose letter floor is now a route setting ([D9]) and the repair alone no longer explains that route's gain

### F6 — Exact dedup now removes medical copies that all come from within the source · minor

- **Summary**: Every medical document exact dedup drops copies another document of the same source; none copies another source.
- **Runs**: f7810f13462d4f089b7814b359be3feb, the candidate-routes build under `slm4ie/data/curation-thresholds-slovenian`; `analysis.py` at d57739b over its exact-dedup input and output and the finished corpus ([M6]).
- **Result**: [The medical source's documents at exact dedup, by where their copies come from, with how many of each reach the finished corpus. A record is one text id of the source's release; a second text of a record differs from the first only in quote style.](tables/curation-routes-medical-exact-dedup-documents-by-copy-origin.csv)
- **Reading**: Extraction reads both the release's original and its deduplicated version, and the original files one leaflet under every registration number it carries. So every share for this source, in [F2] and [F4], rests on a starting count about three times the distinct texts it holds.
- **History**:
  - 2026-10-12 first result, from the candidate-routes build ([M1])
  - 2026-10-14 runs moved to the second candidate build (run f7810f13…, replacing daca0abb…); the medical source's route did not change, nor did its numbers
  - 2026-10-14 the open question answered by tracing each drop to its copy ([M6]); retitled from "Exact dedup now removes the medical copies the quality filter used to hide", and the result moved from the loss-change table to the copy-origin table

### F7 — The candidate corpus clears every volume target · minor

- **Summary**: About 21.0B estimated tokens remain, and every domain clears its per-domain floor.
- **Runs**: f7810f13462d4f089b7814b359be3feb, the candidate-routes build under `slm4ie/data/curation-thresholds-slovenian`; `analysis.py` at 4425f23 over its statistics stage.
- **Result**: [Estimated tokens per domain in the candidate-routes build and in the baseline rebuild, against the KPI threshold each is held to](tables/curation-routes-tokens-by-domain.csv)
- **Reading**: The volume rule that bounds tuning ([D4], the corpus and per-domain token floors) now binds on no route. Medicine, the only domain near its floor in the baseline, holds about 21M estimated tokens against a floor of 500k.
- **History**:
  - 2026-10-12 first result, from the candidate-routes build ([M1])
  - 2026-10-14 revised from the second candidate build (run f7810f13…, replacing daca0abb…); the total rose from about 20.8B to 21.0B estimated tokens

### F8 — Switching off the ellipsis rule lets one-line news teasers into the corpus · minor

- **Summary**: Against the baseline, the news source keeps a fifth more of its converted documents but barely more words: the added documents are one-line agency teasers.
- **Runs**: f7810f13462d4f089b7814b359be3feb, the candidate-routes build under `slm4ie/data/curation-thresholds-slovenian`; `analysis.py` at 4425f23 over its stage sentinels and statistics stage beside the baseline rebuild's.
- **Result**: [Share of each source's converted documents that reaches the finished corpus, and the words it keeps, in the baseline rebuild and in the candidate-routes build](tables/curation-routes-retention-by-build-and-source.csv)
- **Reading**: The quality filter now keeps these teasers, since the news source skips the rule on lines ending in "…" ([D9]), and the earlier audit judged them usable text. Sentence dedup re-checks its 50-word floor only on documents it shortens, so they reach the finished corpus. The fresh draw's verdicts decide whether the news source needs a length floor.
- **History**:
  - 2026-10-14 first result, from the second candidate build ([D9])

### F9 — The judge's agreement with the person stays below the gate on the third draw · minor

- **Summary**: On the third draw, the judge and the person agree on bad text at a Cohen's κ of 0.39, below the agreement gate.
- **Runs**: 41b6d164a0674c98b7e9104f4575e605, the loosened build under `slm4ie/data/curation-thresholds-slovenian`; `analysis.py` at 3a4e748 over the third draw's judge run and the person's 116 labels ([M7]).
- **Result**: [The judge's agreement with the person on the 116 hand-labelled documents spread through the third draw, per test: Cohen's κ, raw agreement, and how often each side says yes. Only the bad-text test carries the gate, which asks for a κ of at least 0.6.](tables/curation-routes-loosened-judge-agreement-with-person-by-test.csv)
- **Reading**: Agreement fell from 0.51 on the fresh draw to 0.39 here with the same judge, rubric and labelled documents, so no rate from either run can call a clause ([D3]).
- **History**:
  - 2026-10-19 first result, from the third draw's judge run ([D11], [D13])

### F10 — The loosened build keeps about the good text the per-route estimate predicted · supporting F12

- **Summary**: Before dedup, the good text the loosened build gains differs from the per-route estimate by under two percent of that estimate, on every route.
- **Runs**: 41b6d164a0674c98b7e9104f4575e605, the loosened build, and f7810f13462d4f089b7814b359be3feb, the frozen build, both under `slm4ie/data/curation-thresholds-slovenian`; `analysis.py` at 3a4e748 over both builds' counts and the fresh and third draws' verdicts ([M11]).
- **Result**: [Documents, bad text and good text the loosened build gains over the frozen build before dedup, per route and source, with a 95% interval on bad text and the per-route estimate beside it. A source's bad text can fall below zero by chance, since its two shares come from separate draws.](tables/curation-routes-loosened-good-and-bad-gained-by-route-and-source.csv)
- **Reading**: On every route the bad text gained lands inside its interval, around the estimate, though both rest on a judge below the agreement gate ([F9]). The gain before dedup is the text the kept-corpus comparison ([F12]) then weighs against the bad text that came with it.
- **History**:
  - 2026-10-19 first result, from the loosened build and the third draw ([D13], [D16])
  - 2026-10-20 weight raised from minor to supporting, qualifying the kept-corpus finding ([F12]) once the amended question ([D17]) was recorded

### F11 — Most of the loosened build's remaining quality drops are bad text, most repetition drops are not · minor

- **Summary**: Weighted by volume, most of what the loosened quality filter drops is bad text, and most of what its repetition filter drops is not.
- **Runs**: 41b6d164a0674c98b7e9104f4575e605, the loosened build under `slm4ie/data/curation-thresholds-slovenian`; `analysis.py` at 3a4e748 over its counts and the third draw's verdicts ([M8]).
- **Result**: [Bad text removed and good text lost by each filter of the loosened build, per source, with the call at the 1:1 rate: keep the filter on a source where at least half of its judged drops are bad text.](tables/curation-routes-loosened-bad-removed-and-good-lost-by-filter-and-source.csv)
- **Reading**: Keeping a filter only where most of its drops are bad ([D12]), the judge would switch off 16 of the 22 source-filter pairs it can call, below the gate ([F9]).
- **History**:
  - 2026-10-19 first result, from the third draw ([D13], [D16])

### F12 — The loosened build keeps more good text, and the draws cannot place its rise in bad text above the bar · key

- **Summary**: The loosened build keeps about a quarter more good documents than the baseline, and the interval on its rise in bad text spans the bar.
- **Key number**: +11.6M — good documents the loosened build keeps beyond the baseline's 41.0M, read after the repetition filter
- **Runs**: 41b6d164a0674c98b7e9104f4575e605, the loosened build, and f7810f13462d4f089b7814b359be3feb, the frozen build, both under `slm4ie/data/curation-thresholds-slovenian`; 6af9c1e7f8c942e08aeddef25666a9f2, the baseline rebuild under `slm4ie/data/curate`; `analysis.py` over the three builds' counts and the verdicts of the earlier audit's draw, the fresh draw and the third draw ([M12]).
- **Result**: ![How much more of each new build's kept documents the judge calls bad text than of the baseline's, weighted by source volume, with its 95% interval; the line is the two-point bar of the amended question. The loosened build rises 3.0 points, from 0.059 to 0.089, with an interval from −1.9 to +7.9 points, and keeps 11.6M more good documents, 52.6M against 41.0M. The frozen build, the candidate-routes build with its settings frozen, rises 2.2 points (−2.6 to +6.9). Both intervals reach below the bar. The per-source rates are in the table linked from the Reading.](figures/residual-bad-rate-rise-by-build.svg)
- **Reading**:
  - **The good documents kept grow by over a quarter while the bad share rises by about three points, within the noise of the draws.** Kept here means what leaves the repetition filter, the last stage all three draws sample, so the dedup stages are not counted. Weighted by volume, the loosened build's rate sits 3.0 points above the baseline's, and the 95% interval on that rise reaches below zero at one end and past the bar at the other. The [per-source rates](tables/residual-bad-rate-by-build-and-source.csv) rest on about forty judged kept documents each, so no source's rise is separable from chance either.
  - **The amended question, [Q1], is answered yes, while every H clause stays inconclusive.** Under the rule of reading the bar against the interval's low end ([D17]), the loosened build keeps more good text without a rise the draws can place above two points. Each of [H1], [H2], [H3], [H4] and [H5] is inconclusive, since every judge run they read sits below the agreement gate ([F9]).
  - **A tighter comparison could still fail the bar.** The point estimate already lies above it, so judging more kept documents per source could narrow the interval until it lies wholly above two points. The three builds were also judged in separate runs, all below the gate. A judge drifting between runs would move the rise as much as the settings do.
- **Implication**: The loosened settings are the ones to carry into the shared corpus at conclusion, with the rise in bad text recorded as a cost the draws could not bound. Judging a draw of the baseline rebuild in one run with the loosened build's would tighten that bound.
- **History**:
  - 2026-10-20 first result, from the three builds' kept counts and the earlier audit's, fresh and third draws ([D17], the amended question read against the interval's low end)
  - 2026-11-18 figure redrawn after a figure review as the rise per build with the interval the answer reads, in place of the rates per build.
