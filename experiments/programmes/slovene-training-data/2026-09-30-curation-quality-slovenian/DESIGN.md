# curation-quality-slovenian: design

How this experiment was built and measured. The question, the clauses, the
answer and the findings are in [README.md](README.md).

## Design

- **Inputs**: every extracted Slovene source except two benchmark corpora ([D1], the sources in the rerun), curated by `configs/data/curate.yaml`. From the curated corpus come the judged sample, the pairwise drawing and two sets of hand labels, described in `## Datasets`.
- **Method / factors**: one pass through the curated corpus and its judged sample.
  - Rebuild the corpus through the eight-stage curation pipeline ([M1]).
  - Draw kept and dropped documents for every source and deciding stage ([M2]).
  - Judge each drawn document on a seven-property rubric, blind to the stage and decision ([M3]).
  - Measure how far the judge agrees with a person on keep or drop ([M4]).
  - Score each stage's drops and keeps against the judge ([M5]).
  - Ask the judge to choose between a kept and a dropped document ([M6]).
  - Check whether each dedup drop's content survives as another copy ([M7]).
  - Have a person settle the cases where judge and pipeline conflict ([M8]).
  - Describe the corpus without a judge: survival, domains, licences, vocabulary ([M9]).
  - Read the processor time of every pipeline step ([M10]).
  - Factors: none. This is an assessment, and the repairs it motivates belong to the threshold experiment ([D6], measure rather than tune).
- **Metrics**: primary drop precision per stage and source, at the lenient bar with the strict bar beside it ([D8], the bad-text bar). Secondary: residual bad rate, kept win rate, Cohen's κ between judge and person, side-with-judge share, twin match rate, and the corpus statistics that need no judge. Throughput is CPU hours per step. Two planned metrics were not measured: the near-duplicate rate among kept documents and sentence-dedup drops by reason. Each metric is defined in `experiments/GLOSSARY.md`.
- **Protocol**: one corpus build, tracked in MLflow under `slm4ie/data/curate`. The sample seed is fixed at 20260916 and the adjudication seed at 20260930. The judge ran once over the sample, and its agreement gate was read on a separate calibration run ([D5], the calibration gate). A fresh draw stays unjudged for the tuning experiment ([D10]). Everything after the build is analysis-only: `analysis.py` recomputes every table and figure from the data files.
- **Compute**: one local machine — 40 cores, 125 GB of memory and 6.4 TB free on `/vault`. The SLING cluster stayed an unused fallback ([D7]).
- **People**: a few hours — the project lead labelled 116 calibration and 29 adjudication documents in a notebook.
- **Data access**: four licence-restricted sources — culturax, gigafida, kas and solar are used internally and counted apart from what a public release could hold ([D1]).
- **External dependency**: Anthropic's Claude models — Sonnet 5 for the rubric and Opus 5 for the pairwise pass, through the Batch API and the Claude Code command line ([D3], the judge's backends).

## Datasets

- **Curated corpus** (own; none labels): one item is one document of the pretraining corpus the pipeline builds from 20 Slovene sources. Its table holds one row per source with its domain, kind, licence and size before and after curation. Built 2026-09-16, finishing at commit a63399d. [Sources of the curated corpus, before and after curation](tables/dataset-corpus-statistics.csv)
- **Judged sample** (derived from Curated corpus; silver labels): one item is one kept or dropped document, drawn per source, stage and decision and cut to its opening characters for the judge ([D2], the judged unit). Its verdicts, with their domain labels, are frozen under `final/`. [The judged sample per stage and decision](tables/dataset-sample-statistics.csv)
- **Pairwise drawing** (derived from Judged sample; silver labels): one item is one pair of a kept and a dropped document from the same source and content filter, each asked in both orders. [The pairwise drawing per stage](tables/dataset-pairs-statistics.csv)
- **Hand labels** (derived from Judged sample; gold labels): one item is one document a person labelled on the judge's rubric. The calibration labels cover the first part of a calibration set drawn round-robin from the sample and labelled in id order. The adjudication labels cover conflicts from the sources the calibration missed. Both are frozen under `final/`. [The two sets of hand labels](tables/dataset-labels-statistics.csv)

## Methods

### M1 — Rebuild the corpus through the eight-stage curation pipeline

- **Input**: every source's extracted file under `data/extracted/`, one document per row with its text, source and domain. The two benchmark corpora are left out ([D1]).
- **Output**: the curated corpus under `data/pretrain/`, one folder per stage. Each per-source stage writes a sentinel file with the documents it read and wrote, and the build is one MLflow run.
- **How**: the eight stages run in this order. The first five, convert to repetition, run once per group of sources that share settings; the last three run once over the whole corpus.
  1. Convert each source into the pipeline's document shape.
  2. Drop documents the lingua language identifier does not call Slovene (the language filter).
  3. Drop documents that reach a count of words from the project's Slovene adult and spam word lists (the spam filter).
  4. Drop documents failing the Gopher quality heuristics (the quality filter).
  5. Drop documents failing the Gopher repetition heuristics (the repetition filter).
  6. Drop byte-identical copies across the corpus (exact dedup).
  7. Remove three-sentence windows seen elsewhere, and drop documents left too short (sentence dedup).
  8. Compute per-source statistics of the finished corpus.
- **Code**: `slm4ie/data/curate/run.py::curate`
- **Settings**: `spam.min_adult_hits` (adult-word occurrences that drop a document, 2), `spam.min_spam_hits` (spam-word occurrences that drop a document, 2), `quality.min_doc_words` (shortest document the quality filter keeps, 20 words), `sentence_dedup.n_sentences` (sentences per window, 3) and `sentence_dedup.min_doc_words` (shortest document sentence dedup keeps, 50 words), in configs/data/curate.yaml

### M2 — Draw kept and dropped documents for every source and deciding stage

- **Input**: each deciding stage's input and output shards in the curated corpus ([M1]).
- **Output**: `interim/sample.jsonl`, one row per document with its source, the stage-and-decision cells it was drawn into, and its opening characters.
- **How**:
  1. For each source and stage, read the stage's output once, keeping a seeded sample of kept documents and an index of every surviving id.
  2. Search a seeded random subset of the stage's input shards, the compressed files a stage writes its documents into, for documents the index lacks. Those are the drops, and a sample of them is kept. Drops are therefore drawn from a few files per source, not from all of them.
  3. Merge rows by document id, so a document kept by one stage and dropped by the next counts in both cells.
- **Code**: `slm4ie/data/curate/inspect/sample.py::draw_stratified_sample`
- **Settings**: `--per-cell` (documents per source, stage and decision, 40), `--shards-per-cell` (input shards searched for drops, 3), `--max-chars` (characters kept per document, 2,000), `--seed` (fixes the draw, 20260916), flags of the sample subcommand of curate_pretraining_corpus.py

### M3 — Judge each drawn document on a seven-property rubric

- **Input**: the drawn documents ([M2]) and the rubric prompt `experiments/programmes/slovene-training-data/2026-09-30-curation-quality-slovenian/configs/judge-rubric.md`.
- **Output**: `interim/verdicts-full-sonnet.jsonl`, one verdict per document: language, text type, coherence from 1 to 5, domain, and yes-or-no flags for adult or spam, machine translation and personal data.
- **How**: documents go to the judge in groups, each shown by id and text only, never with its stage or decision. Every reply is checked against a schema, and a group whose reply fails is judged again. Documents already judged are skipped on a rerun.
- **Code**: `slm4ie/data/curate/inspect/judge.py::judge_documents`
- **Settings**: `--model` (the judging model, Sonnet 5), `--backend` (Batch API or command line; the command line here), `--batch-size` (documents per request, 10), flags of scripts/judge_documents.py

### M4 — Measure how far the judge agrees with a person on keep or drop

- **Input**: the calibration set of 300 documents, drawn round-robin across the sample's cells but labelled in id order, so the person's first 116 labels reach 8 sources. Two judge runs cover it, the calibration run and the full-sample run ([M3]).
- **Output**: `tables/calibration-agreement.csv`, one row per judge run against the person and one for the runs against each other.
- **How**:
  1. The person labels documents in a notebook on the judge's rubric, seeing the judge's verdict only after saving.
  2. Both raters' labels collapse to keep or drop by the bad-text bar ([D8]).
  3. Cohen's κ and raw agreement are taken at both bars, and coherence agreement exactly and within one point.
- **Code**: `experiments/programmes/slovene-training-data/2026-09-30-curation-quality-slovenian/analysis.py::agreement_rows`
- **Settings**: `--calibration-verdicts` (the judge run the gate is read on), a flag of `analysis.py`

### M5 — Score each stage's drops and keeps against the judge

- **Input**: the drawn documents ([M2]) and their verdicts ([M3]).
- **Output**: `tables/stage-decisions.csv` pooled over sources and `tables/source-stage-decisions.csv` per source.
- **How**:
  1. Group the verdicts by source, stage and decision; a document drawn into two cells counts in both.
  2. For each stage, pooled and per source, take drop precision as the share of dropped documents that are bad text, and the residual bad rate as that share among kept documents. Pooling adds up the equal-sized cells, so every source weighs the same whatever its size.
  3. Score both at the lenient and the strict bar; at the language filter, text the judge does not call Slovene also counts as bad ([D8]).
  4. Attach a 95% Wilson interval to each share, and leave blank a cell the sample never reached.
- **Code**: `experiments/programmes/slovene-training-data/2026-09-30-curation-quality-slovenian/analysis.py::stage_rows`
- **Settings**: none

### M6 — Ask the judge to choose between a kept and a dropped document

- **Input**: the drawn documents ([M2]) and the pairwise prompt `experiments/programmes/slovene-training-data/2026-09-30-curation-quality-slovenian/configs/judge-pairwise.md`.
- **Output**: the drawing `interim/pairwise-opus.pairs.jsonl`, the answers `interim/pairwise-opus.jsonl`, and `tables/pairwise-outcomes.csv`.
- **How**:
  1. Pair kept and dropped documents of the same source and stage at random, with a fixed seed.
  2. Ask the judge for the better document twice, with the two swapped. The drawing records which slot held the kept document; the prompt never says.
  3. A pair counts for the kept document, the dropped one or a tie only when both orders agree; otherwise the orders differ.
- **Code**: `slm4ie/data/curate/inspect/judge.py::judge_pairs`
- **Settings**: `--pairs-per-cell` (pairs per source and stage, 20), `--stages` (stages paired, the four content filters), `--model` (the judging model, Opus 5), flags of scripts/judge_documents.py with the pairwise task

### M7 — Check whether each dedup drop's content survives as another copy

- **Input**: the sampled dedup drops ([M2]), with their full text re-read from the stage's input; the exact-dedup output and the finished corpus ([M1]).
- **Output**: `tables/dedup-twins.csv` per stage, the unmatched drops in `interim/dedup-unmatched.jsonl`, and their judged quality in `tables/dedup-lost-text.csv`.
- **How**:
  1. Hash each drop's whole text and every window of three sentences.
  2. Scan the exact-dedup output for documents sharing the text hash or any window; the best twin shares the most windows.
  3. An exact-dedup drop is matched when an identical twin exists, a sentence-dedup drop when a twin holds at least the coverage floor of its windows. Either way the twin must reach the finished corpus. Only the best twin is checked, so a drop whose other copies survive is counted as lost.
  4. Score the unmatched drops against their judge verdicts.
- **Code**: `slm4ie/data/curate/inspect/duplication.py::assess_dedup`
- **Settings**: `--coverage-floor` (share of windows a twin must hold, one half), flags of the duplication subcommand of curate_pretraining_corpus.py

### M8 — Have a person settle the cases where judge and pipeline conflict

- **Input**: the drawn documents ([M2]), their verdicts ([M3]), and the sources the calibration labels already reach.
- **Output**: the drawn conflicts `interim/adjudication.jsonl`, the person's labels frozen in `final/human-labels-adjudication.jsonl`, and `tables/adjudication.csv`.
- **How**:
  1. A conflict is a content filter dropping text the judge calls clean even at the strict bar, or keeping text it calls bad at the lenient bar. Dedup drops are left out, because a duplicate is not bad text ([D9]). The person's call is then read at the lenient bar, the one the findings use.
  2. Draw only from sources the calibration labels never reached, round-robin by source and conflict direction with a fixed seed.
  3. The person labels them blind to judge and pipeline, and the share siding with the judge is reported with a Wilson interval.
- **Code**: `experiments/programmes/slovene-training-data/2026-09-30-curation-quality-slovenian/analysis.py::draw_adjudications`
- **Settings**: `--draw-adjudications` (conflicts to draw, 30), a flag of analysis.py; the seed is fixed at 20260930

### M9 — Describe the corpus without a judge

- **Input**: the stage sentinels and the exact-dedup output of the curated corpus ([M1]), its statistics stage, `configs/data/extract.yaml` for each source's licence, and the Sloleks lexicon.
- **Output**: `tables/source-funnel.csv`, `tables/source-losses.csv`, `tables/domain-mix.csv`, `tables/gated-totals.csv` and `tables/corpus-profile.csv`.
- **How**:
  1. Count every source's documents after exact dedup, and profile a sample of every source in the finished corpus.
  2. Build each source's survival funnel from the sentinels and those counts. The share lost at each stage is taken over the converted documents. Five sources left the language filter doubled, because an earlier run's output files stayed beside the new ones; their shares are taken over the language filter's output instead.
  3. Total documents and words by domain and by licence from the statistics stage.
  4. The profile reads every tenth document of each source's first three files, up to the per-source count, and reports length percentiles, type-token ratio at a fixed token budget, out-of-vocabulary rate against Sloleks, and language-identification confidence.
- **Code**: `slm4ie/data/curate/inspect/profile.py::describe_corpus`
- **Settings**: `--per-source` (documents profiled per source, 2,000), `--sloleks` (the lexicon file), flags of the describe subcommand of curate_pretraining_corpus.py

### M10 — Read the processor time of every pipeline step

- **Input**: the executor logs of the curated corpus's build, `data/pretrain/_logs/`, one statistics file per task.
- **Output**: `tables/throughput.csv`, one row per step.
- **How**:
  1. Skip task files whose number exceeds the step's task count; an earlier, larger run in the same folder left them.
  2. Take each task's duration as its slowest pipeline block, since a block's timer stays open while later blocks consume its output.
  3. Take each task's end from its statistics file's timestamp. The step starts at the earliest of the tasks' ends minus their own durations.
  4. Mark the per-source stages as covering one group of sources, since each group overwrites the previous group's logs.
- **Code**: `experiments/programmes/slovene-training-data/2026-09-30-curation-quality-slovenian/analysis.py::throughput_rows`
- **Settings**: none

## Decisions

### D1 — Rerun every extracted source except the two benchmark corpora

- **Decision**: All extracted sources except the benchmark corpora suk and ssj500k. The four licence-restricted sources stay in, flagged by licence, so totals can be reported with and without them.
- **Why**: Benchmarks inside the pretraining corpus contaminate evaluation. Licence-restricted sources are real training material for an internal model, but a public release cannot include them, so the project's corpus-size target needs both totals.
- **Alternatives**:
  - Rerun every source as before: keeps the benchmark leak.
  - Drop the licence-restricted sources too: loses the internal-model total.
- **History**:
  - 2026-09-14 (before runs) first version, grill Q15

### D2 — Judge each document's opening, and kept-against-dropped pairs per source

- **Decision**: Two units. For the rubric, a document's first 2,000 characters, 40 per source, stage and decision, drawn with a fixed seed. For the pairwise pass, one kept against one dropped document of the same source and stage, 20 pairs per source and content filter, asked in both orders.
- **Why**: The Gopher filters decide on surface statistics, so the opening characters carry the evidence and bound the judge's tokens. Forty per cell gives about ±15 points of precision, enough to read one source at one stage. A forced choice needs no shared rating scale.
- **History**:
  - 2026-09-14 (before runs) first version, grill Q21
  - 2026-09-17 (after runs) raised from 15 to 40 per cell; the funnel from the finished build showed per-source stage drops worth reading individually (medical loses 85% at `quality`), and 10,000 documents is within the judge budget
  - 2026-09-25 (after runs) pairwise unit added, per source rather than pooled. Absolute scales proved unreliable between annotators — human and judge matched on only 39.7% of the 1-5 coherence scale — while a forced choice between two documents needs no shared scale at all. Per-source draws are what the prediction "no source below 0.6" is actually about; 20 sources × 4 stages × 20 pairs × 2 orders is roughly 3,200 comparisons, about $4 on the Batch API
  - 2026-09-29 (after runs) pairwise pass run through the command-line backend on Opus 5, a different model from the rubric pass's Sonnet 5, so the two readings are never averaged

### D3 — Run the judge as a resumable script with two backends

- **Decision**: A standalone script with two backends: the Batch API, at half price with the reply shape enforced by a schema, and the Claude Code command line, which needs no API key. Model, prompt, group size and request cap are settings, and judged documents are skipped on rerun.
- **Why**: A separate script bounds token use and resumes after a failure, which subagents inside a session cannot. Grouping documents per request spreads the rubric's cost over many verdicts. Prompt caching is not used, because the rubric is shorter than the minimum cacheable prefix.
- **Alternatives**:
  - Session subagents: no cap, no resume.
  - Local open model: weaker on Slovene, no calibration evidence.
- **History**:
  - 2026-09-14 (before runs) first version, grill Q17/Q21
  - 2026-09-18 (after runs) Batch API added as the default backend and the command line kept as the second; the whole 8,930-document run costs about $5 on Haiku 4.5 or $10 on Sonnet 5, so the model is chosen by the κ gate rather than by cost
  - 2026-09-30 (after [F1]) the full-sample run went through the command line and the calibration run through the Batch API; their agreement with the person differs ([F12])

### D4 — Label seven properties per document, blind to its stage

- **Decision**: Per document: language, text type (prose, boilerplate, list, code, garbage), adult or spam, coherence from 1 to 5, machine-translated, personal data, and domain from the catalogue's taxonomy. The judge sees the id and text only, never the stage or decision. The rubric is `experiments/programmes/slovene-training-data/2026-09-30-curation-quality-slovenian/configs/judge-rubric.md`.
- **Why**: Each stage targets one of these properties, so each stage can be scored on its own. The domain label doubles as gold for a planned domain classifier. For the stage metrics the properties collapse to keep or drop by the bad-text bar ([D8]).
- **History**:
  - 2026-09-14 (before runs) first version, grill Q12/Q16
  - 2026-09-17 (after runs) domain vocabulary aligned with `configs/data/extract.yaml` so a judged label can be compared against the source's declared domain; blindness written into the rubric

### D5 — Trust the judge once it agrees with a person on keep or drop

- **Decision**: The project lead labelled 116 calibration documents blind to the judge. The gate is Cohen's κ of at least 0.6 on the keep-or-drop decision at the lenient bar. The calibration run of the judge meets it; the full-sample run the findings use falls short ([F12], the two runs).
- **Why**: The pipeline makes one binary decision, so that is the judgement the judge must be trusted on. Agreement on the 1-5 coherence scale and the domain was far lower than on keep or drop. A κ of 0.6 is the conventional floor for substantial agreement.
- **History**:
  - 2026-09-14 (before runs) first version, grill Q22
  - 2026-09-18 (after runs) weighted κ adopted for coherence after Haiku and Sonnet agreed on only 52% of the 1-5 scale while 98% of their disagreements were a single point, and one model pairing, Sonnet 5 against Haiku 4.5, differed on 87 of the 280 documents both judged; the coherence anchors were rewritten as an ordered decision with an explicit 4/5 test
  - 2026-09-22 (after runs) briefly cut to 100 documents for the labeller's time, then restored to 300 the same evening; the smaller set would have carried a κ interval of about ±0.15 against ±0.09 on 300
  - 2026-09-25 (after runs) gate rewritten onto the collapsed decision after 116 labels showed the first gate, which required agreement on each of the seven rubric properties separately, was unreachable by construction; labelling stopped at 116 rather than 300 (grill round 1, Q4). Coherence agreed exactly on 39.7% and the domain on 69%, against 94.0% on keep or drop
  - 2026-09-25 (after runs) the 116 fell in file order and so reached only 8 of 20 sources, all web-derived; agreement on curated prose was left to the adjudications ([F5])
  - 2026-09-30 (after [F1]) the 30 adjudications drawn across the twelve unreached sources, interleaved so a partial round still covers each; 29 labelled ([F5])
  - 2026-09-30 (after [F1]; user) found that the gate was read on the calibration run (κ 0.66) while every finding uses the full-sample run (κ 0.43 on the same 116); kept as a stated limitation rather than re-judging, at the project lead's call ([F12])

### D6 — Measure the pipeline, do not tune it

- **Decision**: No stage threshold is varied.
- **Why**: The hypothesis is about whether the current pipeline is trustworthy; varying floors would turn it into a tuning study with a different hypothesis.
- **History**:
  - 2026-09-14 (before runs) first version, grill Q27; sentence-dedup drops were to be logged by reason as the tuning experiment's baseline
  - 2026-09-25 (after runs) reaffirmed once the audit showed the content filters drop mostly usable text: the repairs that finding calls for go to `curation-thresholds-slovenian`, which varies the dials and validates on a fresh draw ([D10])
  - 2026-09-30 (after [F1]) logging sentence-dedup drops by reason was never built; it moves to the tuning experiment

### D7 — Build locally, moving a stage to the SLING cluster only if it cannot fit

- **Decision**: Run locally with workers sized to the machine and resource use monitored; move a stage to the SLING cluster only if it cannot fit in memory or disk.
- **Why**: The first build completed locally; the rerun differs only by excluding two small sources. SLING is available for one year if needed.
- **History**:
  - 2026-09-14 (before runs) first version, grill Q24

### D8 — Count text as bad by coherence, shape and spam, fixed before the metrics

- **Decision**: Bad text is coherence 2 or less, garbage or boilerplate, or adult or spam: the lenient bar, primary for every metric. The strict bar adds coherence 3 and is reported beside it. At the language filter, text the judge does not call Slovene is also bad.
- **Why**: Every precision number moves with this line, so it was fixed before the results. The lenient bar is the one the person's labels calibrate best. The language rule is that filter's own purpose, which the rest of the bar never looks at.
- **History**:
  - 2026-09-25 (after runs) first version, grill round 2 Q1; κ with the person 0.66 at the lenient bar against 0.47 at the strict
  - 2026-09-30 (after [F1]; user) language rule added at the project lead's call after a cold read found the bar counted the language filter's correct drops of other languages as mistakes; it raises that filter's drop precision and changes no clause's verdict ([F1])

### D9 — Assess dedup by whether a dropped document's content survives

- **Decision**: Duplication statistics first. Every sampled dedup drop is matched against the corpus: by identical text for exact dedup, by sharing at least half its three-sentence windows for sentence dedup. It counts as matched only if that twin reaches the finished corpus. The judge reads only the drops left unmatched.
- **Why**: Judging quality cannot see a dedup stage's mistakes, since what it removes is copies of good text. Among judged documents, dedup's dropped text scored as usable as its kept text, or more so. A stage that removes duplicates can only be judged on whether what it removed was duplicated.
- **History**:
  - 2026-09-25 (after runs) first version, grill round 2 Q3; exact dedup's kept and dropped text was usable at 96.1% against 96.6%, sentence dedup's at 94.2% against 98.0%
  - 2026-09-30 (after [F1]) MinHash replaced by three-sentence windows, the unit sentence dedup itself removes, so the match asks the stage's own question; the survival check added once exact twins were found removed later by sentence dedup ([F6])

### D10 — Hold back a fresh draw for validating any tuning

- **Decision**: The tuning experiment may use the judged documents and the hand labels to choose thresholds, but no claim of improvement rests on them. It draws a fresh sample under a new seed, judged only once thresholds are frozen, and confirms with a judge from another model family.
- **Why**: Thresholds tuned against one judge's verdicts stop being neutral evidence, since the pipeline would be fitted to that judge's taste on those documents. A fresh draw controls for the documents, and a second judge controls for the judge.
- **History**:
  - 2026-09-25 (after runs) first version, grill round 2 Q4

## Reproduce

The corpus build logs to the project's MLflow server. The judge runs through the Claude Code command line on the project lead's subscription, and the calibration run through the Batch API with `ANTHROPIC_API_KEY` set. Data lives under `data/`, a symlink to `/vault/data/SLM4IE/`.

Note added 2026-11-06: the shared corpus under `data/pretrain/` was rebuilt after this record concluded, so rerunning `analysis.py` no longer reproduces five of its tables. On main, the lock file `configs/data/curate.lock.yaml` records rebuilds on 2026-10-08 (8357955), 2026-10-28 (8856e2a) and 2026-11-01 (612512c). The current stage files date from 2026-10-28 to 2026-10-31. In `source-funnel.csv`, `domain-mix.csv` and `dataset-corpus-statistics.csv`, the committed corpus has 20 sources, 63,189,839 converted documents, 28,819,405 kept documents and 7,230,371,490 kept words. The current corpus has 18 sources, 63,956,505 converted documents, 22,806,079 kept documents and 6,616,744,710 kept words. `gated-totals.csv` moves the same kept totals, with 14 open sources where it had 16. `source-losses.csv` goes from 20 sources and 63,247,434 base documents to 18 sources and 63,956,505. The current corpus no longer holds `parlamint_si` or `legal_mc4`, and no source in it is doubled by stale files. The judged-sample tables, such as `stage-decisions.csv`, are unchanged. The throughput step now stops, because `data/pretrain/_logs/` no longer exists. Every number in this record is from the committed tables of 2026-09-30.

Note added 2026-12-02: the tools this record ran to draw, judge, assess and profile its sample were removed from main (#93): `scripts/judge_documents.py`, the `sample`, `duplication` and `describe` subcommands, and `slm4ie/data/curate/inspect/`. Run those steps at the commit each names below. `analysis.py` now holds the three helpers it imported from them.

```bash
export MLFLOW_TRACKING_URI=http://localhost:5555
export CURATION=configs/data/curate.yaml
export EXP=experiments/programmes/slovene-training-data/2026-09-30-curation-quality-slovenian
export OUT=data/experiments/data/curation-quality-slovenian/interim

# Curated corpus behind every finding: exact dedup forced first, then the rest, resumed at a63399d (commit 72248eb)
uv run python scripts/curate_pretraining_corpus.py run --config $CURATION --all --force --stage exact_dedup --max-workers 12
uv run python scripts/curate_pretraining_corpus.py run --config $CURATION --all --mlflow --max-workers 32

# Judged sample for F1-F7 (commit 0bf57fd)
uv run python scripts/curate_pretraining_corpus.py sample --config $CURATION --all --out $OUT/sample.jsonl --per-cell 40 --seed 20260916 --max-workers 12

# Full-sample judge run for F1-F3, F5, F7 and F12 (commit 276be08)
uv run python scripts/judge_documents.py --source $OUT/sample.jsonl --out $OUT/verdicts-full-sonnet.jsonl --rubric $EXP/configs/judge-rubric.md --backend cli --model claude-sonnet-5 --batch-size 10

# Calibration set, a deterministic draw fixed by the sample's seed, and its judge run for F12 (commit 276be08)
uv run python -c "import json; from pathlib import Path; from slm4ie.data.curate.inspect.judge import draw_calibration_set, read_documents; out = Path('$OUT'); rows = draw_calibration_set(read_documents(out / 'sample.jsonl'), 300); (out / 'calibration.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))"
uv run python scripts/judge_documents.py --source $OUT/calibration.jsonl --out $OUT/verdicts-sonnet.jsonl --rubric $EXP/configs/judge-rubric.md --backend api --model claude-sonnet-5

# Calibration labels for F12, by hand, frozen to final/human-labels-calibration.jsonl (commit 5246ee3)
uv run marimo edit $EXP/label.py

# Pairwise pass for F4 (commit 5e0ef59)
uv run python scripts/judge_documents.py --task pairwise --source $OUT/sample.jsonl --out $OUT/pairwise-opus.jsonl --rubric $EXP/configs/judge-pairwise.md --backend cli --model claude-opus-5 --concurrency 4

# Dedup twins for F6 (commit 48d129d)
uv run python scripts/curate_pretraining_corpus.py duplication --config $CURATION --sample $OUT/sample.jsonl --out $EXP/tables/dedup-twins.csv --unmatched $OUT/dedup-unmatched.jsonl --max-workers 12

# Corpus counts and profile, JSON files that analysis.py turns into the tables of F7-F10 (commit daeba94)
uv run python scripts/curate_pretraining_corpus.py describe --config $CURATION --out-dir $OUT --sloleks data/tokenization/sloleks.jsonl.gz

# Adjudication for F5: draw, then label by hand, frozen to final/ (commit d860e3d)
uv run python $EXP/analysis.py --draw-adjudications 30
uv run marimo edit $EXP/label.py -- --set adjudication

# Every table and figure, reading the full-sample and calibration judge runs by default (commit daeba94)
uv run python $EXP/analysis.py
```
