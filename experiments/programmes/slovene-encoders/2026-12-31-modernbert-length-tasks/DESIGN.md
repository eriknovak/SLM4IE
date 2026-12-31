# modernbert-length-tasks: design

The [experiment record](README.md) contains the question and findings.

## Rounds

### R1 — Compare the three decayed checkpoints on supervised tasks

- **Opened**: 2026-12-31
- **Tests**: Does longer pretraining help grammatical prediction once entity scores level off?
- **Clauses**: C1, C2, C3, Q1
- **Budget**: 27 independent fine-tunes without a time cap. Stop a fit after three epochs without improvement.
- **Pre-registered at**: 64e4713
- **Closed**:

## Design

- **Inputs**: The Slovene Training Corpus (SUK 1.1), Janes-Tag 3.0 and Slovenian-SSJ 2.19, described in `## Datasets`.
- **Method / factors**:
  - Match predicted entities by both character boundaries and type. Extra surrounding words qualify only under relaxed scoring.
  - Freeze the same examples for every duration ([M1]).
  - Fine-tune independent task heads and select epochs on validation ([M2]).
  - Compare paired scores on the same documents ([M3]).
  - Factors: pretraining duration varies. Match fine-tuning seeds and fix the tokenizer, encoder architecture and recipe within each task.
- **Metrics**: primary exact typed span F1, universal part-of-speech accuracy and labeled attachment. Secondary measures include relaxed F1, partial overlap F1 (one shared character and matching type), per-tag accuracy and unlabeled attachment.
- **Protocol**: Track seeds 1, 2 and 3 separately for each task and duration. Identical predictions must produce zero paired differences and zero interval width. This arithmetic control cannot measure training noise. No previous supervised scores use these exact heads and splits. Expect 0% lost references, 0% truncated inputs and 0% unknown tokens. Count unrepresentable entity boundaries separately and retain all gold spans.
- **Compute**: One accelerator per fit — estimate completion from measured throughput without limiting runtime.
- **People**: None — labels already exist.
- **Data access**: Local copies — use the existing project datasets and exports.
- **External dependency**: None — all models load locally.

## Datasets

- **SUK** (benchmark; gold labels): one item is a document with typed character spans. Keep the registry exclusions and original document splits. Read the frozen copy in the final data directory. [Size](tables/dataset-suk-summary.csv) [Fields](tables/dataset-suk-fields.csv) [Counts](tables/dataset-suk-statistics.csv)
- **Janes-Tag** (benchmark; gold labels): one item is a social media document. Use only its test split for transfer. Read the frozen copy in the final data directory. [Size](tables/dataset-janes-tag-summary.csv) [Fields](tables/dataset-janes-tag-fields.csv) [Counts](tables/dataset-janes-tag-statistics.csv)
- **Slovenian-SSJ** (benchmark; gold labels): one item is a sentence with words, universal tags, heads and relations. Retain the published splits and document identifiers. Read the frozen copy in the final data directory. [Size](tables/dataset-ssj-ud-summary.csv) [Fields](tables/dataset-ssj-ud-fields.csv) [Counts](tables/dataset-ssj-ud-statistics.csv) [Most test documents contain fewer than 1,000 words. The longest contains about 4,000.](figures/dataset-ssj-ud-documents-by-length.svg)

## Methods

### M1 — Freeze the supervised evaluation splits

- **Input**: Named entity documents and the published Slovenian-SSJ word annotations.
- **Output**: Compressed splits and source checksums in the experiment data directory.
- **How**: Apply the registry exclusions to SUK. Keep integer word indices, punctuation and base relations on both grammar tasks.
- **Code**: `prepare_tasks.py::prepare`

### M2 — Train separate heads and score held-out documents

- **Input**: One decayed checkpoint and one training split from [M1].
- **Output**: Per-document counts, training curves and the earliest best validation checkpoint.
- **How**:
  1. Predict beginning, inside and outside labels in consecutive windows. Reassemble spans by document before scoring.
  2. Average subword vectors for each syntactic word. Train either a tag classifier or a biaffine parser scoring word pairs.
  3. Decode a maximum-scoring single-root tree. Labeled credit requires the correct head and base relation.
  4. Evaluate every epoch and stop after three consecutive misses. Transfer the selected SUK model directly to Janes-Tag.
- **Code**: `train_tasks.py::train`

### M3 — Compare matched runs by resampling documents

- **Input**: Per-document numerators and denominators from [M2].
- **Output**: All pairwise differences and validation choices.
- **How**:
  1. Draw documents with replacement 10,000 times. Recompute each pooled score per seed before averaging matched differences.
  2. Use the central 95% of differences for intervals. Repeat with matched seeds resampled too.
  3. Apply the validation rule [D3] with each estimate of uncertainty. Report seed differences and their spread separately.
  4. Divide consecutive gains by the extra corpus passes. Estimate one pass as one sixth of the longest training token count.
  5. Subtract the early rate from the late rate in each paired draw. Negative differences indicate diminishing gains.
  6. Compare seeds within a duration as a noise control. The expected signed difference is zero before observing the seeds.
  7. Omit draws without the target tag from all paired scores for that tag. Report the valid draw count.
- **Code**: `compare_scores.py::compare`

### M4 — Check model inputs and checkpoint recovery

- **Input**: The prepared splits from [M1] and the settings in `configs/ablation-duration.yaml`.
- **Output**: Input alignment, small batch fitting, throughput and checkpoint recovery checks.
- **How**: Test the checks on deliberately faulty inputs. Compare original words with grouped tokens. Fit short examples with and without words. Repeat validation before and after restoring the weights.
- **Code**: `sanity.py::run_checks`

### M5 — Verify the reported scores against tracked runs

- **Input**: Frozen split statistics, tracked model identifiers and the counts from [M2].
- **Output**: Dataset summaries, paired score tables and duration choices.
- **How**: Match each run to the registered revision, task, duration and seed. Recompute the comparisons [M3]. Check the scores against MLflow and the choices against the saved validation decisions.
- **Code**: `analysis.py::duration_readings`

## Decisions

### D1 — Reuse only the rebuilt pretraining trajectory

- **Decision**: Compare approximately 2.36, four and six passes. Three passes remain unmeasured.
- **Why**: These exports share pretraining before the learning rate decays. They isolate duration within one trajectory.
- **History**:
  - 2026-12-31 (before runs; user) Fix the three durations and existing dataset exclusions.

### D2 — Hold the recipe fixed within tasks

- **Decision**: Match seeds and fine-tuning settings across durations. Use all syntactic words and base relations.
- **Why**: Different settings could change the ordering independently of pretraining length.
- **History**:
  - 2026-12-31 (before runs; user) Keep all three task comparisons descriptive.

### D3 — Prefer the shortest competitive schedule

- **Decision**: Retain each duration within one paired standard error of each task's best validation mean. Choose the shortest common duration. Otherwise report the shortest choice for each task.
- **Why**: Longer schedules consume more tokens. This rule expresses a cost preference without claiming equivalence.
- **History**:
  - 2026-12-31 (before runs; user) Estimate standard errors across documents, then check sensitivity to seed variation.

## Reproduce

- **Prerequisites**:
  - **Data** Registry task files, raw Slovenian-SSJ 2.19 splits and the three rebuilt ModernBERT exports.
  - **Service** Use the project MLflow tracking environment for training.

```bash
python experiments/programmes/slovene-encoders/2026-12-31-modernbert-length-tasks/prepare_tasks.py
python experiments/programmes/slovene-encoders/2026-12-31-modernbert-length-tasks/analysis.py --datasets-only
python experiments/programmes/slovene-encoders/2026-12-31-modernbert-length-tasks/sanity.py plant
python experiments/programmes/slovene-encoders/2026-12-31-modernbert-length-tasks/sanity.py data
python experiments/programmes/slovene-encoders/2026-12-31-modernbert-length-tasks/sanity.py training
python experiments/programmes/slovene-encoders/2026-12-31-modernbert-length-tasks/sanity.py resources
python experiments/programmes/slovene-encoders/2026-12-31-modernbert-length-tasks/train_tasks.py --results round-one
python experiments/programmes/slovene-encoders/2026-12-31-modernbert-length-tasks/analysis.py
```
