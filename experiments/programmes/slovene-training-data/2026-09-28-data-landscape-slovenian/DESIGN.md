# data-landscape-slovenian: design

How this experiment was built and measured. The question, the clauses, the
answer and the findings are in [README.md](README.md).

## Design

- **Inputs**: The rows eight searched source families returned for Slovene datasets, and the text this experiment fetched from four native medical sources to size them, described in `## Datasets`.
- **Method / factors**: One pass from searched rows to per-domain supply. Nothing is varied; this is a survey.
  - Search the source families and keep every row with the URL it came from ([M1]), then re-read the Hugging Face harvest for rows the first pass missed ([M2]).
  - Merge datasets catalogued twice into one row ([M3]).
  - Size the reachable native medical sources by fetching and counting them ([M6]).
  - Check how the text of every row the keyword reading marks non-native came to exist, and which translation system made it ([M7]).
  - Add token estimates, provenance, registry overlap and KPI fit to every row ([M4]).
  - Total each domain under three access filters and read each total against its KPI ([M5]).
- **Metrics**: primary estimated tokens per domain against KPI 4; secondary documents per domain, native documents per domain, and annotated examples per domain against KPI 2.
- **Protocol**: A size counts only when read from official statistics or counted over downloaded text ([D6]). A total short of a threshold while datasets report no size is `unknown`, not a miss ([D9]). Search dates and families are recorded so a refresh knows what to re-check.
- **Compute**: web search and fetching — web search, polite per-item fetching for the four medical sources, and one MLflow lineage run logging the tables and figures.
- **People**: none — the survey needs no annotation or review hours.
- **Data access**: none — every counted source is openly reachable, and the three gated `texdata` sets stayed out of reach.
- **External dependency**: harvesting interfaces and search agents — the Hugging Face, Wikipedia and journal harvesting interfaces the sizing pass calls ([M6]), and the language-model agents that searched the sources and checked provenance ([M1], [M7]).

## Datasets

- **Survey rows** (own; none labels): one item is one dataset a searched source family returned, on the catalogue schema ([D4]). The rows are kept as JSON per family under `data/experiments/data/data-landscape-slovenian/raw/`, beside the provenance check of each non-native row ([M7]). [Rows each family returned, kept after merging, and already downloaded](tables/dataset-survey-rows-statistics.csv)
- **Fetched native medical text** (own; none labels): one item is one case report, Wikipedia article, journal article or guideline PDF, fetched under `data/experiments/data/data-landscape-slovenian/interim/<source>/` for counting only. [Items and words per fetched source](tables/native-medical-sizes.csv)

## Methods

### M1 — Search the source families, one evidence file per family

- **Input**: The eight source families of the language scope ([D1]) and the source list ([D2]). Four agents searched them in parallel on 2026-09-17, one per family.
- **Output**: One JSON file per family under `data/experiments/data/data-landscape-slovenian/raw/`, each a list of rows on the catalogue schema ([D4]).
- **How**: Nothing is computed here.
  1. Each agent returns, for every row, the URL it read, and leaves a field empty rather than guess.
  2. The rows are kept verbatim as the experiment's evidence, so every later number traces to a row and a URL.
  3. One file per family lets a refresh replace one family without disturbing the others.
  4. The full Hugging Face harvest the agent worked from is kept beside the rows as `huggingface-harvest.json`.
- **Code**: `analysis.py::load_rows`
- **Settings**: `FAMILY_FILES` (which family files are read, in merge order) in `analysis.py`

### M2 — Re-read the Hugging Face harvest for missed medical and science sets

- **Input**: The Hugging Face harvest kept in the evidence of the searched rows ([M1]) and the catalogue as it stood after the first pass.
- **Output**: `huggingface-recheck.json`, the rows the first pass missed, on the same schema.
- **How**: Two corpora the project already downloads were missing, so the first pass had curated the harvest too tightly.
  1. Re-read the harvest for repositories not already catalogued.
  2. Keep those naming medicine or science in the repository id or its card.
  3. Size each candidate's Slovene configuration through the Hugging Face dataset-viewer size API on 2026-09-19.
  4. Record a repository the API refuses to size as unsized rather than estimated.
- **Code**: `analysis.py::load_rows`
- **Settings**: none

### M3 — Merge datasets catalogued twice into one row

- **Input**: Every row from the searched rows ([M1]) and the second pass ([M2]), in family order.
- **Output**: One row per dataset, carrying a `mirrors` field with the addresses of the copies folded into it.
- **How**: The family order puts the publishing repository ahead of any aggregator that mirrors it ([D10]).
  1. Key each row on its dataset name with every non-alphanumeric character dropped.
  2. Keep the first row under a key.
  3. Let a later row under the same key fill only fields the kept row left empty.
  4. Append the later row's URL to `mirrors`.
- **Code**: `analysis.py::merge_duplicates`
- **Settings**: `FAMILY_FILES` (the merge order) in `analysis.py`

### M4 — Add sizes, provenance, registry overlap and KPI fit to each row

- **Input**: The merged rows ([M3]), the download registry `configs/data/download.yaml`, the corpus build's per-source counts in `pretrain/07_statistics/aggregate.json`, the counted medical sizes ([M6]) and the provenance checks ([M7]).
- **Output**: Each row gains `words_basis`, `tokens_estimated`, `provenance`, `provenance_class`, `translation_system`, `in_registry`, `registry_key`, `kpi2_fit` and `kpi4_fit`.
- **How**: Each column answers one question the KPIs ask.
  1. Match the row, and every address in `mirrors`, against the registry's CLARIN handles and Hugging Face repositories. The four corpora fetched by hand match on a fragment of their name.
  2. Take the word count the source reported. Where there is none, take this experiment's own count ([M6]), then the corpus build's count; `words_basis` says which ([D6]).
  3. Set `tokens_estimated` to the word count times two, empty when no count exists.
  4. Read `provenance` from the terms the row's name and notes use ([D11]). Where the row was checked ([M7]), its checked class decides instead, and its translation system is carried over.
  5. Where this experiment counted a source's items itself ([M6]), take that as the row's `documents`, since it counts in the catalogue's unit.
  6. Set `kpi2_fit` for medical and scientific rows on 10,000 documents, and `kpi4_fit` on 500,000 estimated tokens. Either is `unknown` when its count was never reported ([D9]).
- **Code**: `analysis.py::annotate`
- **Settings**: `TOKENS_PER_WORD` (the tokens-per-word estimate), `KPI2_EXAMPLES` (the KPI 2 threshold), `KPI4_TOKENS` (the KPI 4 threshold), `GENERATED_TERMS` (words marking machine output), `TRANSLATED_TERMS` (words marking translation) in `analysis.py`

### M5 — Total each domain under three access filters and read it against the KPIs

- **Input**: The annotated Slovene rows ([M4]). The rows sizing the other-language medical fallback are excluded and written to their own table.
- **Output**: `tables/supply-by-domain-and-access.csv`, one line per domain and access filter; `tables/supply-by-clause.csv`, the totals the Predictions are decided on; and the share of each domain written in Slovene as a figure.
- **How**: A row counts toward every domain it carries, so the domain columns do not sum to the catalogue.
  1. For each domain and each access filter ([D8]), total words, estimated tokens, documents, native documents and annotated examples.
  2. Count the datasets behind each total that reported no size.
  3. Read each total against its threshold: cleared is `yes`, short with nothing missing is `no`, short with sizes missing is `unknown` ([D9]).
  4. For medicine and for science, each row counted once, total again over native rows outside the registry only; these decide H1 to H4.
- **Code**: `analysis.py::summarise`, `analysis.py::clause_supply`
- **Settings**: `DOMAINS` (the domain taxonomy), `ACCESS_FILTERS` (which access classes each filter admits), `IE_ANNOTATIONS` (annotation types that make a row IE supply) in `analysis.py`

### M6 — Fetch and count the four reachable native medical sources

- **Input**: The four native medical rows outside the registry that can be fetched without scraping a repository that forbids bulk access ([D12]). They are the clinical case reports on Hugging Face, the Slovene Wikipedia's medicine category, the Zdravniški vestnik journal and the faculty's clinical guidelines list.
- **Output**: `tables/native-medical-sizes.csv`, one line per source with items, words, an estimate and its basis. The derived columns ([M4]) read it back as `words_basis` `counted`, `partial` or `sampled`.
- **How**: Words are whitespace tokens throughout, as in the catalogue.
  1. Case reports: read every row through the Hub rows API. A row is one sentence, so the unit reported is the case report.
  2. Wikipedia: fetch plain-text extracts of every article within two subcategory levels of `Kategorija:Medicina`.
  3. Zdravniški vestnik: harvest the journal's whole record list through OAI-PMH and keep records whose language is Slovene.
  4. Draw 40 of those with a fixed seed, fetch each PDF at one request per two seconds, and extract its text with pypdf.
  5. Estimate the journal as mean words per counted article times the Slovene record count.
  6. Guidelines: keep the count of guidelines the faculty page states as the item count, and count words over every link that resolves to a PDF. Dead links are left out, so the word count is a lower bound.
  7. On a rerun, reuse the fetched files and recount.
- **Code**: `size_medical_sources.py::main`
- **Settings**: `SAMPLE_SIZE` (journal articles drawn), `SEED` (the draw's seed), `WIKI_DEPTH` (category levels walked), `POLITE_DELAY` (seconds between requests to a site) in `size_medical_sources.py`

### M7 — Check each non-native dataset's source for how its text was made

- **Input**: Every catalogue row the keyword reading of provenance ([D11]) did not mark native, with its landing page and mirrors.
- **Output**: `provenance-check.json` beside the searched rows, one entry per row with its class, source language, translation system, generating model, evidence URL and quote, and a confidence. `tables/provenance-by-class.csv` and `tables/translation-systems.csv` total it.
- **How**: Three agents read the sources in parallel on 2026-09-28, each row's landing page first, then the paper or card it cites.
  1. Assign one class: native, human-translated, machine-translated, synthetic (written by a language model), bilingual resource, or mixed.
  2. A bilingual resource is a dictionary, term list or parallel corpus whose translation direction the source does not establish.
  3. A translation post-edited only in part counts as machine-translated.
  4. Record the translation system or generating model only where the source names it, with a verbatim quote; otherwise record it as unknown.
  5. Mark confidence high where the source states it, medium where it is strongly implied, and low where the page could not be read.
  6. Count a mixed row as machine-translated in the systems table only when machine translation is part of its mix.
- **Code**: `analysis.py::provenance_summary`
- **Settings**: `PROVENANCE_OF_CLASS` (how each checked class folds into native, translated or generated) in `analysis.py`

## Decisions

### D1 — Survey Slovene in every domain, plus a medical side table for other languages

- **Decision**: Slovene across all domains, with a medical-only side table for other European languages.
- **Why**: The project is Slovene-first, but if open Slovene medicine falls short, the fallback is medical text in a related or larger language. Sizing that fallback costs little while the search is already running.
- **History**:
  - 2026-09-14 (before runs) first version, design interview, question 6

### D2 — Search eight source families, from CLARIN.SI to Slovene medical publishers

- **Decision**: CLARIN.SI, HuggingFace Hub, Zenodo, ELG, LINDAT, OPUS (with parallel medical sets such as EMEA), and Common Crawl derivatives. Also Slovene medical publishers and institutions (Zdravniški vestnik, NIJZ, ZZZS, JAZMP, Wikipedia medical categories), plus synthetic and translated medical sets. Every hit is verified against its landing page.
- **Why**: These are where Slovene text is actually published. Naming them fixes the survey's scope, so the record can say what was covered and a refresh knows what to re-check.
- **History**:
  - 2026-09-14 (before runs) first version, design interview, question 20
  - 2026-09-17 (after runs) searched by four parallel agents, one per family, each required to return the URL it read for every row and to leave a field empty rather than guess
  - 2026-09-19 (after runs) the Hugging Face family was searched a second time [M2]. Two corpora the project already downloads, FinePDFs and Legal-mC4, were missing although the harvest held both. The harvest is now kept as evidence, so a third pass re-reads it instead of re-searching the Hub

### D3 — Catalogue every dataset found, whatever its access

- **Decision**: Every dataset found is a row, regardless of access. An `access` column (open / login / gated / not downloadable) decides what counts toward the verdict.
- **Why**: A source that exists but is not packaged — a journal archive of individual PDFs, say — is not supply today but is the answer to "what would close the gap". Excluding it would lose the most actionable finding.
- **History**:
  - 2026-09-14 (before runs) first version, design interview, question 20

### D4 — One catalogue row per dataset, one column per question the KPIs ask

- **Decision**: One row per dataset. Its columns are name, source handle or URL, licence, access, languages, domains, reported document count, and reported word or token count. The rest are size verified, annotation type, document-length class, format, already in the download registry, and KPI fit.
- **Why**: Each column answers a question the KPIs ask. Annotation type separates pretraining supply from IE fine-tuning supply; document-length class separates a sentence bank from a document corpus, which matters for pretraining.
- **History**:
  - 2026-09-14 (before runs) first version, design interview, question 19
  - 2026-09-19 (after runs) the single `KPI fit` column became `kpi2_fit` and `kpi4_fit`, because most rows report a document count but not a word count. `tokens_estimated`, `family` and `mirrors` added in the same pass
  - 2026-09-21 (after [F1]) `registry_key`, `words_corpus`, `documents_corpus` and `words_basis` added, so a size taken from the project's own build is distinguishable from one the source reported [D6]

### D5 — Eleven shared domains, with science as scientific plus academic

- **Decision**: medical, scientific, legal, news, parliamentary, academic, encyclopedic, forum/social, general-web, finance, other. A dataset may carry several. The headline science figure is scientific plus academic.
- **Why**: Shared with the project's other data experiments, so their records can be read against each other.
- **History**:
  - 2026-09-14 (before runs) first version, design interview, question 12

### D6 — Count words, estimate two tokens per word, trust only counted sizes

- **Decision**: Sizes are recorded as the words the source reports, with about 2 subword tokens per word applied for KPI comparisons. A size counts as verified only when read from a downloaded sample or an official statistics page; a publisher's prose claim is unverified.
- **Why**: Published corpus sizes are frequently rounded, stale, or measured differently from what the project would ingest. Marking the provenance of each number keeps an unverified claim from silently becoming a KPI verdict. The token factor stays an estimate until the project tokenizer exists.
- **History**:
  - 2026-09-14 (before runs) first version, design interview, question 3/Q14
  - 2026-09-21 (after [F1]) a registry source whose publisher reports no size takes the word count the corpus build measured, marked `words_basis: corpus`; that is a count over downloaded text, the stronger verification this decision admits
  - 2026-09-22 (after [F1]) a source this experiment fetched and counted itself takes that count ahead of the corpus fallback, marked `counted`, `partial` (a lower bound) or `sampled` (extrapolated from a fixed-seed sample) [M6]

### D7 — Report KPI 2 as documents and as annotated extraction examples

- **Decision**: KPI 2 is reported twice: once as pretraining documents, once as annotated IE examples.
- **Why**: "10k examples" means different things for pretraining and for information extraction, and the proposal commits to both. Reporting one number would hide which commitment is met.
- **History**:
  - 2026-09-14 (before runs) first version, design interview, question 10

### D8 — Report every total under three access filters

- **Decision**: The catalogue CSV and per-domain summary tables under `tables/`, figures via datachart, produced by `analysis.py`. Per-domain totals are reported under three access filters: open only, open plus login, and all. No MLflow runs beyond a lineage run logging the catalogue as an artifact.
- **Why**: The three filters are the honest way to state supply: what anyone can download, what a registered researcher can, and what exists at all. A single total would conflate them.
- **History**:
  - 2026-09-14 (before runs) first version
  - 2026-09-19 (after runs) a third figure, `reported-sizes-by-domain`, added, because the token figure cannot draw a domain whose datasets nobody sized, and medicine was that domain
  - 2026-09-29 (after [F1]) the two access dumbbells and `reported-sizes-by-domain` removed: no finding rests on them, and the tables carry their numbers

### D9 — Read a shortfall behind unsized datasets as unknown, not a miss

- **Decision**: A domain total that falls short of a KPI threshold while the domain still holds datasets nobody sized is reported as `unknown`, not as a miss. A total that clears the threshold is `yes` whatever is missing, since the missing datasets could only raise it. Every table carries the count of datasets behind each verdict that reported no size.
- **Why**: An unreported size is not a verified zero, as the token unit and verification rule holds ([D6]). Reporting a medical domain nobody sized as a KPI 4 miss would turn a gap in the evidence into a finding about Slovene.
- **History**:
  - 2026-09-19 (after runs) first version

### D10 — Keep the publisher's row when a dataset is catalogued twice

- **Decision**: Rows are merged on the dataset name, normalised. The publisher's row wins over an aggregator's row mirroring it. The duplicates only fill fields the winner left empty, and their addresses are kept in a `mirrors` column.
- **Why**: ELG re-lists CLARIN.SI holdings, so 13 datasets arrived twice and would have been double-counted in every per-domain total. Keeping the publisher's record keeps the licence and size as the publisher states them; the mirrors stay reachable.
- **History**:
  - 2026-09-19 (after runs) first version
  - 2026-09-28 (after [F1]) Why corrected: every merged duplicate came through ELG; LINDAT's rows matched no CLARIN.SI name

### D11 — Separate native Slovene from translated and machine-made text

- **Decision**: Every row is first read as `native`, `translated` or `generated` from the terms its name and notes use. Every row not read as native is then checked against its card or paper into six classes ([M7]), and the checked class decides. Per-domain totals carry the native document count beside the full one.
- **Why**: The Hypothesis asks whether open sources cover the KPIs *without* synthetic data, and a document count alone cannot answer that. Medicine forces it: the domain clears KPI 2 only on instruction sets and machine-translated material [F1].
- **Alternatives**:
  - Check every row by hand, native ones included — rejected: the non-native rows are where a misreading changes what the Predictions count.
  - Keep the keyword reading alone — rejected: it counted dictionaries and human translation memories as translated text and named no translation system.
- **History**:
  - 2026-09-19 (after [F1]) first version
  - 2026-09-28 (after [F1]) non-native rows checked against their sources into six classes, stored as evidence so the reading still reruns ([M7]); five rows moved to native

### D12 — Fetch only medical sources that offer an API or harvesting endpoint

- **Decision**: Sources reachable through an API or a standard harvesting endpoint are fetched whole or sampled. Sources whose repository states there is no bulk export are not fetched. Of the native medical rows, four were fetched and the University of Ljubljana repository was left out.
- **Why**: A word count over downloaded text is the only verification the token unit rule accepts ([D6]), and none of these sources publishes one. Polite per-item fetching is ordinary research use where the publisher offers an endpoint. The one source saying "no bulk export" is left alone.
- **Alternatives**:
  - Estimate from document counts alone — rejected: half the rows have none, and the units differ (a case-report row is a sentence).
- **History**:
  - 2026-09-21 (after [F1]; user) first version, approved by the project lead before anything was fetched

## Reproduce

The searched rows under `data/experiments/data/data-landscape-slovenian/raw/` are the survey's evidence and are not regenerated. The corpus build's statistics must be in place under `data/pretrain/07_statistics/`.

Note added 2026-11-06: the shared corpus under `data/pretrain/` was rebuilt after this record concluded, so rerunning `analysis.py` no longer reproduces three of its tables. On main, the lock file `configs/data/curate.lock.yaml` records rebuilds on 2026-10-08 (8357955), 2026-10-28 (8856e2a) and 2026-11-01 (612512c). The current `data/pretrain/07_statistics/` files date from 2026-10-31. `catalogue.csv` keeps its 295 rows, but its words go from 83,204,144,177 to 82,767,029,246. Its corpus-measured words go from 6,859,746,358 to 6,166,376,882, and its corpus-measured documents from 26,740,611 to 20,402,208. `provenance-by-class.csv` changes in words only: 83,204,144,177 become 82,767,029,246, and the native class's 80,985,853,460 become 80,548,738,529. In `supply-by-domain-and-access.csv`, words under the all-access filter go from 83,222,103,320 to 82,784,988,389, and estimated tokens from 166,444,206,640 to 165,569,976,778. The changed rows are medical, legal and general-web. Legal also loses its one corpus-sized dataset, which becomes a dataset without a word count. Every KPI column in that table is unchanged. Every number in this record is from the committed tables of 2026-09-28.

```bash
export MLFLOW_TRACKING_URI=http://localhost:5555
cd "$(git rev-parse --show-toplevel)"

# F2 — fetch and count the new native medical sources (commit ff303ac)
uv run --group analysis python experiments/programmes/slovene-training-data/2026-09-28-data-landscape-slovenian/size_medical_sources.py

# F1, F2, F3, F4, F5 — catalogue, tables, figures and the lineage run (commit ce19752)
uv run --group analysis python experiments/programmes/slovene-training-data/2026-09-28-data-landscape-slovenian/analysis.py --mlflow
```
