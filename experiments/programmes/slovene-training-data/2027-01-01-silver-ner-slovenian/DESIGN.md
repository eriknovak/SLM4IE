# silver-ner-slovenian: design

How this experiment was built and measured. The question, the clauses, the
answer and the findings are in [README.md](README.md).

## Rounds

### R1 — Four-model API screen on SUK validation, full SUK silver training, rare-label generation, and style check

- **Opened**: 2027-01-01
- **Tests**: Whether hosted-LLM silver annotations train a SloBERTa GLiNER model within 3.0 strict F1 points of human gold on SUK, and whether generated rare-label passages raise pooled rare-label strict F1 at matched optimizer steps without strong style drift.
- **Clauses**: Q1, C1, C2, C3, Q2
- **Budget**: 50 US dollars for OpenRouter API calls and 15 GPU-hours on the local RTX 4080. Stops early if cumulative API spend approaches 50 US dollars or if no screened model passes the 95% parse and grounding gate ([D2]).
- **Pre-registered at**:
- **Closed**:

## Design

- **What is measured**: Strict typed span F1 counts a predicted entity as correct only when its exact character start, character end, and entity label (`PER`, `LOC`, `ORG`, `MISC`, `DERIV-PER`) all match a gold span; for example, matching "Univerza v Ljubljani" as `ORG` counts, whereas matching "Ljubljani" alone or tagging it as `LOC` counts as both a false positive and a missed entity.
- **Inputs**: The locked `ner/suk` train, validation, and test splits plus 10 native medical and 10 native scientific passages drawn from the curated Slovene corpus, described in `## Datasets`.
- **Method / factors**: One two-arm silver pipeline feeds GLiNER training and a style separability check.
  - Screen four price-tiered OpenRouter models on 401 SUK validation documents with bounded reasoning, retry rules, and temperature 0 / seed where supported (omitted on Anthropic Claude models per OpenRouter), plus 20 domain spot-check passages ([M1]).
  - Annotate all 1,937 SUK training documents with the winning API model, dropping unparseable replies rather than injecting empty labels, and record provenance, token counts, and cost in the GLiNER task schema ([M2]).
  - Generate 300 synthetic Slovene passages each for `MISC` and `DERIV-PER` using few-shot examples strictly from SUK train, emitting all five SUK labels and deduplicating against validation and test ([M3]).
  - Fine-tune SloBERTa GLiNER on SUK human gold, annotated silver, and annotated-plus-generated silver at matched total optimizer steps with shuffled prompt labels across five seeds per arm, plus five extra gold seeds as the no-effect control, and score on SUK test ([M4]).
  - Train 5-fold cross-validated TF-IDF n-gram (fit strictly inside each fold) and SloBERTa binary style classifiers separating generated passages from label-matched native SUK training passages, beside a native-vs-native control ([M5]).
  - Factors: scientific, the API annotator model and the training data source (gold, annotated silver, annotated plus generated silver); nuisance, GLiNER encoder learning rate tuned once on validation per arm (with a gold-free default-rate sensitivity readout); fixed, the SloBERTa backbone, total optimizer steps, shuffled prompt labels, SUK splits, label definitions, and shared span scorer.
- **Metrics**: primary strict typed span F1 (micro for overall, pooled rare-label strict F1 for `MISC` and `DERIV-PER`); secondary relaxed containment F1, partial-overlap F1, macro and per-label precision, recall, and F1, cost per 1,000 documents, and style-classifier ROC AUC and synthetic-detection rate — defined in `experiments/GLOSSARY.md`.
- **Protocol**: Every API model run and every GLiNER seed runs as a tracked MLflow run under `slm4ie/silver-ner-slovenian` tagged for Slovene. The no-effect control compares five independent gold seeds (`gliner-gold-control`, seeds 6 to 10) against `gliner-gold` (seeds 1 to 5) in [C3], while [Q2] pairs style classification with a native-vs-native split control (expected ROC AUC near 0.50). Baseline anchor: SloBERTa GLiNER reached 95.12 strict span F1 on SUK test at validation-picked thresholds in `modernbert-gliner-slovenian` (tolerance ±2.0 points on SUK-only training). Sanity limits: 0% misaligned labels, at most 1% labels lost in windowing, at most 1% inputs cut at the 384-token GLiNER limit, and at most 0.5% unknown tokens.
- **Compute**: local GPU — one RTX 4080 (16 GB), capped at 15 GPU-hours for 20 SloBERTa GLiNER fits, learning-rate tuning, and 5-fold SloBERTa style classification (estimated 8 to 11 GPU-hours total).
- **People**: none — no human annotation or review hours in Round 1.
- **Data access**: none — SUK splits and curated medical and scientific corpus documents are already on disk.
- **External dependency**: OpenRouter — hosted API calls for four candidate models, full SUK training annotation, 600 rare-label passages, and 20 domain spot-checks, capped at 50 US dollars and verified by dry-run pricing before launch.

## Datasets

- **ner/suk** (benchmark; gold labels): one item is a Slovene document with character-level named-entity spans across five types (`PER`, `LOC`, `ORG`, `MISC`, `DERIV-PER`). Locked train, validation, and test splits live under `data/tasks/ner/suk/`. [size and splits](tables/dataset-suk-summary.csv) [fields](tables/dataset-suk-fields.csv) [counts by split](tables/dataset-suk-statistics.csv)
- **spot-check-passages** (derived from curated Slovene corpus; none labels): one item is a 100 to 250 word native Slovene prose passage drawn with seed 13 from `povejmo_vemo_med` (medical) or `kas` (scientific). Fixed at `data/experiments/silver-ner-slovenian/final/spot-check-passages/passages.jsonl`. [size and domains](tables/dataset-spot-check-passages-summary.csv) [fields](tables/dataset-spot-check-passages-fields.csv) [counts by domain](tables/dataset-spot-check-passages-statistics.csv)

## Methods

### M1 — Screen four OpenRouter models on SUK validation and spot-check domain passages

- **Input**: The 401 `ner/suk` validation documents and the 20 `spot-check-passages` (10 medical, 10 scientific), read with `configs/evaluation/ner-labels.yaml` (`unseen` examples) and `configs/models.yaml`.
- **Output**: One JSONL file of annotated silver records per screened model (`parsed`, `spans`, `unaligned`, `cost_usd`, token counts), a validation comparison summary across strict, relaxed, and partial-overlap F1 alongside cost per 1,000 documents, and the D2 winning variant name.
- **How**:
  1. Verify all four model ids against OpenRouter's model catalog and project batch spend by dry run before any paid call.
  2. Chunk each document into sentence windows up to 2,000 characters and request structured JSON mentions through `OpenRouterClient` under a hard USD spend guard.
  3. Align returned mentions to exact character offsets with `slm4ie.evaluation.scoring.align_mentions`, score against gold with `score_document` and `macro_f1`, and apply D2 (at least 95% parse and substring grounding, 99% valid labels, within 1.5 strict micro F1 and 3.0 macro F1 of the leader, lowest cost per 1,000 documents).
- **Code**: `silver_pipeline.py::annotate_documents`, `silver_pipeline.py::score_silver_vs_gold`, `silver_pipeline.py::select_winning_annotator`
- **Settings**: `experiment_usd` (hard experiment API cap, 50.0), `seed` (sampling seed, 13), `temperature` (sampling temperature, 0.0), `reasoning_effort` (reasoning level, low; high for Mistral Large 4), `max_tokens` (completion token cap, 4096) in `configs/models.yaml`.

### M2 — Annotate all SUK training documents with the winning API model

- **Input**: The 1,937 `ner/suk` training documents (`id`, `text`) and the winning OpenRouter variant selected by [M1].
- **Output**: One JSONL file of silver training records carrying `source="annotated"`, model identifier, prompt hash, token counts, reported USD cost, seed, and aligned character spans.
- **How**:
  1. Run `annotate_documents` with safe resume so interrupted runs skip completed document ids and credit prior spend.
  2. Record replies that fail schema parsing after one retry as `parsed=false` and exclude them from GLiNER training rather than injecting empty labels.
- **Code**: `silver_pipeline.py::annotate_documents`
- **Settings**: Same sampling and spend-guard settings as [M1] in `configs/models.yaml`.

### M3 — Generate rare-label Slovene passages from train-only style examples

- **Input**: Native `ner/suk` training documents containing `MISC` (295 documents) or `DERIV-PER` (170 documents), plus `ner/suk` validation and test texts solely as a near-duplicate exclusion set.
- **Output**: 300 accepted synthetic Slovene passages per rare label (600 total) emitted in the GLiNER task schema with `source="generated"`, `target_label`, provenance metadata, and all five SUK entity types annotated.
- **How**:
  1. Sample three native training snippets carrying the target label per call and ask the winning model to write an original 100 to 180 word Slovene passage with at least two occurrences of the target label and all five entity types annotated.
  2. Reject any reply that fails JSON schema validation, has fewer than 40 words, has any unaligned mention, lacks the target label, or shares a 12-word shingle with SUK validation, SUK test, or any previously accepted passage.
- **Code**: `silver_pipeline.py::generate_rare_passages`
- **Settings**: `count` (accepted passages per rare label, 300), `MIN_GENERATED_WORDS` (minimum passage length, 40), `DEDUP_SHINGLE_WORDS` (near-duplicate shingle width, 12) in `silver_pipeline.py`.

### M4 — Fine-tune SloBERTa GLiNER arms at matched optimizer steps and score on SUK test

- **Input**: Locked `ner/suk` gold train, [M2] annotated silver train, [M2]+[M3] augmented silver train, and locked `ner/suk` validation and test splits.
- **Output**: Saved validation and test span predictions down to confidence 0.05 per seed and arm, logged to MLflow under `slm4ie/silver-ner-slovenian`, feeding joint seed-and-document bootstrap comparisons for [C1], [C2], and [C3].
- **How**:
  1. Convert documents into 1,000-character sentence windows (`task_examples_to_gliner`) and shuffle each record's five Slovene prompt labels to prevent positional prompt overfitting.
  2. Sweep five encoder learning rates on seed 0 per arm on SUK validation, then train five independent seeds (1 to 5) per arm plus five extra gold control seeds (6 to 10) for exactly 2,500 optimizer steps on `EMBEDDIA/sloberta`.
  3. Score SUK test predictions at both the validation-picked threshold and the gold-free fixed 0.5 threshold, and report sensitivity excluding the known SentiCoref near-duplicate test documents.
- **Code**: `train_gliner_arm.py::train_gliner_arm`
- **Settings**: `max_steps` (fixed optimizer steps across all arms, 2500), `window_chars` (sentence window cap, 1000), `global_batch_size` (effective batch size, 8), `device_batch_size` (micro-batch size, 2), `encoder_rates` (validation sweep grid, 5e-6 to 8e-5), `prediction_floor` (saved span score floor, 0.05) in `configs/gliner.yaml`.

### M5 — Measure style separability on label-matched native training passages with a native control

- **Input**: Native `ner/suk` training documents carrying `MISC` (295) or `DERIV-PER` (170) and the generated passages from [M3].
- **Output**: Per-label 5-fold cross-validated ROC AUC with 95% document-bootstrap intervals, synthetic-detection rate at 0.5, top lexical features, and native-vs-native control ROC AUC for both TF-IDF n-grams and fine-tuned SloBERTa.
- **How**:
  1. Balance generated passages to match the exact count of native training documents carrying the target label (170 pairs for `DERIV-PER`, 295 for `MISC`).
  2. Fit word (1 to 2) and character (3 to 5) TF-IDF logistic regression strictly inside each training fold, and fine-tune `EMBEDDIA/sloberta` across the same five folds.
  3. Run the identical 5-fold TF-IDF evaluation on a random 50/50 split of the label-matched native training documents as the native-vs-native control.
- **Code**: `style_classifier.py::evaluate_style_separability`
- **Settings**: `N_FOLDS` (stratified cross-validation folds, 5), `BOOTSTRAP_DRAWS` (document bootstrap resamples, 2000), `SLOBERTA_MODEL` (neural style encoder, EMBEDDIA/sloberta) in `style_classifier.py`.

## Decisions

### D1 — Screen four price-tiered OpenRouter models on SUK validation

- **Decision**: Compare Claude Sonnet 5.5, Gemini 4 Carbon, Mistral Large 4, and Claude Haiku 5.5 through OpenRouter on the 401 SUK validation documents, then annotate all 1,937 SUK training documents only with the winning model.
- **Why**: Screening on validation spans a 20-fold output price range ($0.50 to $10 per million output tokens) across three families before committing to the full training split. Claude Opus 5.5 is excluded because annotating 1,937 training documents is estimated at $45.70 alone from `ie-benchmark-slovenian`, which would exhaust the $50 cap.
- **Alternatives**:
  - Annotate all 1,937 training documents with every model: quadruples API spend without changing the validation ranking.
  - Include Claude Opus 5.5: exceeds the $50 experiment budget if selected for full training annotation.
  - Include Gemma 4 12B locally: already shown to trail Claude by 16 to 20 macro F1 points on SUK in `ie-benchmark-slovenian`.
- **History**:
  - 2027-01-01 (before runs; user) Selected four price-tiered OpenRouter models and validation-first screening.
  - 2027-01-01 (before runs; user) Documented why Claude Opus 5.5 is excluded under the $50 cap.
  - 2027-01-02 (before runs; user) Documented provider-specific sampling exceptions: OpenRouter omits temperature and seed on Anthropic Claude models.

### D2 — Pick the cheapest qualifying annotator within 1.5 micro and 3.0 macro F1 of the leader

- **Decision**: Select the annotator for full SUK training as the lowest-cost model within 1.5 strict micro F1 and 3.0 five-label macro F1 of the leader, with at least 95% parse rate, 95% grounded mention share (`text[start:end] == span_text`), and 99% valid labels; stop if none qualifies.
- **Why**: Frequent tags make up 94.3% of SUK spans, so a micro-only rule could pick a model that collapses on rare labels; adding a macro-F1 floor protects rare-label quality while still rewarding lower cost per 1,000 documents. Distinguishing substring grounding from gold offset match keeps the 20 unannotated domain spot-checks well-defined.
- **Alternatives**:
  - Micro-F1 cutoff alone: risks selecting a cheap model that drops 10+ points on `MISC` and `DERIV-PER`.
  - Pick highest F1 regardless of cost: risks locking a 5x to 10x costlier annotator for a negligible validation difference.
- **History**:
  - 2027-01-01 (before runs; user) Set the 1.5-point cost-tradeoff rule and parse/offset quality gate.
  - 2027-01-01 (before runs; user) Added the 3.0-point macro-F1 floor and clarified substring grounding on unannotated domain passages.
  - 2027-01-02 (before runs; user) Confirmed substring grounding as the fraction of grounded mentions across the split and refused fallback outside micro/macro bounds.

### D3 — Use SloBERTa as the fixed GLiNER backbone on SUK with shuffled prompts

- **Decision**: Train all GLiNER arms on `EMBEDDIA/sloberta` using the shared SUK training setup, shuffled prompt label order, and shared span scorer, reporting both validation-tuned and gold-free (fixed 0.5 threshold, shared default learning rate) results.
- **Why**: SloBERTa led encoder backbones on SUK in `gliner-backbones-slovenian` (95.12 validation-thresholded in `modernbert-gliner-slovenian`), shuffled labels prevent positional prompt overfitting (`modernbert-corpus-length-slovenian`), and the gold-free sensitivity readout separates silver training quality from gold validation calibration.
- **Alternatives**:
  - Use our four-pass ModernBERT-base checkpoint: ties silver-data validation to an unreleased internal checkpoint.
  - Validation-tuned thresholds only: gives silver arms gold validation calibration unavailable in new domains.
- **History**:
  - 2027-01-01 (before runs; user) Fixed SloBERTa as the GLiNER backbone for Round 1.
  - 2027-01-01 (before runs; user) Added prompt shuffling and the gold-free sensitivity readout.

### D4 — Freeze a 3.0-point silver equivalence margin, rare-label strict F1, matched steps, and Bonferroni adjustment

- **Decision**: Test silver-against-gold equivalence ([C1]) with Δ = 3.0 points of strict micro F1 and test rare-label generation ([C2]) on pooled rare-label strict F1 (`MISC` and `DERIV-PER`, >0) at matched total optimizer steps across five independent seeds per arm using simultaneous 97.5% Bonferroni intervals. Tighten the five-seed gold control ([C3]) to ±1.5 points, and report sensitivity excluding the three known near-duplicate SentiCoref articles.
- **Why**: Strict F1 prevents recall gains achieved by over-predicting rare labels, matched optimizer steps remove the +31% dataset-size confound, Bonferroni adjustment holds family-wise error at 0.05 across [C1] and [C2], and a ±1.5-point control band detects moderate seed instability.
- **Alternatives**:
  - Recall-only rule for [C2]: rewards over-prediction that degrades precision and overall micro F1.
  - Unmatched epoch count across arms: confounds +31% more optimizer steps with synthetic rare-label content.
- **History**:
  - 2027-01-01 (before runs; user) Froze margins, seed counts, and split-seed control.
  - 2027-01-01 (before runs; user) Switched [C2] to pooled rare-label strict F1 at matched steps, tightened [C3] to ±1.5, and added Bonferroni adjustment and near-duplicate sensitivity.

### D5 — Generate 300 synthetic Slovene passages for each rare SUK label from train-only prompts

- **Decision**: Generate 300 synthetic passages targeting `MISC` and 300 targeting `DERIV-PER` (600 passages total) with the winning API model, using few-shot examples strictly from SUK train, emitting all five SUK entity labels per passage, and filtering any near-duplicates of SUK validation or test.
- **Why**: `MISC` (4.3% of training spans) and `DERIV-PER` (1.4%) are the two rare SUK labels; emitting all five labels preserves negative-label structure for GLiNER while train-only prompts prevent leakage.
- **Alternatives**:
  - 150 passages per label: smaller boost to `MISC`.
  - Annotate only the targeted rare label per generated passage: introduces false negatives for frequent labels present in the synthetic text.
- **History**:
  - 2027-01-01 (before runs; user) Fixed 300 generated passages per rare label.
  - 2027-01-01 (before runs; user) Restricted few-shot examples to train, required all five labels, and added val/test deduplication.

### D6 — Measure style separability on label-matched native training passages with a native-vs-native control

- **Decision**: Evaluate generated passages against native `ner/suk` training passages that carry the same target label (170 matched pairs for `DERIV-PER`, 295 for `MISC`) under 5-fold cross-validation using both an in-fold TF-IDF n-gram logistic regression classifier and fine-tuned SloBERTa, paired with a native-vs-native random split control (expected ROC AUC near 0.50) and top lexical feature inspection.
- **Why**: Matching native passages by target label prevents the classifier from simply detecting whether a rare label is present, in-fold TF-IDF prevents vocabulary leakage, and the native-vs-native control calibrates baseline SUK heterogeneity.
- **Alternatives**:
  - Balance 300 generated passages against random native SUK documents: confounds synthetic style with presence of a rare label (`DERIV-PER` occurs in only 170 native training documents).
  - TF-IDF only: misses subtle syntactic cues that SloBERTa detects.
- **History**:
  - 2027-01-01 (before runs; user) Selected both lexical and neural style classifiers.
  - 2027-01-01 (before runs; user) Restricted native texts to label-matched train documents, enforced in-fold TF-IDF fitting, and added the native-vs-native control.

## Reproduce
