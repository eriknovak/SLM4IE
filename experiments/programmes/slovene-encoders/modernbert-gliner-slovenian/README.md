---
title: Does the ModernBERT pilot pretrained on Slovene make as good a zero-shot GLiNER backbone as SloBERTa?
slug: modernbert-gliner-slovenian
short: Pilot as GLiNER backbone
category: methods
branch: exp/modernbert-gliner-slovenian
base_commit: 6e9a993
status: running
kind:
ticket: "#102"
pr:
mlflow: http://localhost:5555/#/experiments/21
builds_on: [gliner-backbones-slovenian, modernbert-pilot-slovenian]
varies: [encoder-transformers/modernbert]
uses: [information-extraction/gliner, subword-tokenizers/byte-level-bpe]
tests: []
evidence: {}
types: [baseline, tuning]
concluded:
---

# Does the ModernBERT pilot pretrained on Slovene make as good a zero-shot GLiNER backbone as SloBERTa?

## Hypothesis

- **Question**: Does a GLiNER model built on the project's ModernBERT-base pilot, pretrained on the curated Slovene corpus, extract Slovene named entities zero-shot as well as one built on SloBERTa?
- **Decision it informs**: Whether the pilot's pretraining recipe goes on to the architecture comparison and full-scale pretraining of this programme as it is, or is first changed. A pilot within the margin of SloBERTa or above it keeps the recipe and becomes a candidate backbone for domain fine-tuning. A pilot below the margin sends the recipe back: more training, another tokenizer or more data, before any larger run. A result too close to the margin to call opens a second round that adds SUK's Slovene training split, to tell weak transfer from English apart from a weak encoder.
- **Builds on**:
  - `gliner-backbones-slovenian`: it trained a GLiNER model on each of four existing encoders under one protocol and found SloBERTa the strongest, but could not score the project's own pilot, which was not ready when its runs froze.
  - `modernbert-pilot-slovenian`: it found the pilot trained stably and was still improving after four passes, but measured masked-token loss only, which has no comparison model and says nothing about downstream quality.
- **Statement**: after training on English Pile-NER under the protocol of the backbone experiment, with its own tuned training settings, the pilot scores within Δ = 5 points of SloBERTa's strict span F1 or above it, both trained on the same GPU host, on the pooled ssj500k and SUK test documents, zero-shot.
- **Rationale**:
  - **The pilot and SloBERTa share most of what matters for Slovene.** Both were pretrained on Slovene alone and are base-size encoders of about the same parameter count. The pilot saw 67 billion tokens of the project's curated corpus, with a newer design: rotary positions, alternating local and global attention, and a 32,000-token BPE tokenizer.
  - **The pilot's design is the one the multilingual mmBERT uses, which scored lowest of the encoders.** mmBERT-base, a ModernBERT-style encoder over 1,800 languages, trailed SloBERTa by 5.8 points in the backbone experiment ([gliner-backbones-slovenian:F1]). Comparing the pilot with mmBERT separates Slovene-only pretraining from the design itself ([C2]).
  - **Running the same code on the same data keeps the comparison fair.** The pilot trains through the backbone experiment's own training script and settings, with only the backbone changed, and its runs are scored against the stored predictions of the earlier encoders ([D1]). SloBERTa is retrained on the same GPU host as the pilot, so the main comparison holds the machine fixed; its stored runs measure how far the machine shifts scores ([D3]).
  - **The data can carry the margin, by the counts on disk.** The pooled test set holds 530 documents and 5,335 mentions. Against SloBERTa, the measured paired intervals of the three other encoders were 3.9 to 4.5 points wide, inside the 5-point margin the backbone experiment set. The pilot's study and five seeds cost about 7 GPU-hours, projected from mmBERT-base at under half its size; SloBERTa's five seeds on ijs-black bring the round to 14 ([D3]) ([scoping table](tables/scoping-gliner-runs.csv)).
- **Predictions**: every clause is read on the pooled test documents of `ner/ssj500k` and `ner/suk`, cut into sentence windows of at most 1,000 characters, prompted with the backbone experiment's fixed label strings. The pilot trains at the settings its own Optuna study picked, over five seeds. Intervals are 95% paired bootstraps over test documents, then seeds within each resample.
  - **C1 — `modernbert-pilot` against `sloberta-ijs-black` on strict span F1, zero-shot**: better if the interval of the pilot minus SloBERTa, both over five seeds on ijs-black, lies above +Δ, with Δ = 5 points; worse if it lies below −Δ — equivalent inside ±Δ, undecided when it straddles a bound. Better or equivalent keeps the recipe for the next experiments of this programme ([gliner-backbones-slovenian D11]; measured by [M4]).
  - **C2 · diagnostic · measured — How far this pilot sits from mmBERT-base, the multilingual encoder of the same design**: read on the table of pooled test strict span F1 per variant; reported as the pilot minus mmBERT-base with its paired interval, and whether that interval excludes zero. The two differ in pretraining languages, tokenizer, corpus and size, so the reading places the pilot beside its nearest design and does not isolate Slovene-only pretraining ([D1]; measured by [M4]).
  - **Verdict rule**: C1 better or equivalent is confirmed: the pilot scores as well as SloBERTa or better. C1 undecided with the interval straddling +Δ is also confirmed, since its lower bound then lies above −Δ. C1 worse is refuted. C1 undecided with the interval straddling −Δ is inconclusive, and opens round R2, which retrains the pilot and SloBERTa with the SUK training split added.
  - **Read beside the clauses, not as clauses**: the pilot's strict span F1 per test set, ssj500k and SUK apart, and on Janes-Tag and SlavicNER, beside the four earlier encoders; relaxed and per-label F1; the spread across seeds; the pilot's picked training settings beside SloBERTa's; parameters, peak inference memory and documents per second, measured on a different GPU from the earlier encoders; the pilot's validation score at steps 4,000 and 5,000, which shows whether the fixed schedule cut it short; whether its picked settings sit on a bound of the search range; windows truncated against the pilot's 1,024-token position limit, expected none; pooled test sentences found verbatim in the pilot's pretraining corpus; SloBERTa's five runs on ijs-black against its five stored runs, the shift the machine adds ([D3]).
- **Outcome**: open

## Rounds

### R1 — the pilot as a GLiNER backbone under the backbone experiment's protocol

- **Opened**: 2026-12-11
- **Tests**: whether the pilot is a competitive Slovene encoder, before the architecture comparison spends its compute on the same recipe.
- **Clauses**: C1, C2
- **Budget**: 14 GPU-hours on ijs-black, at most two GPUs at once: about 3 for the Optuna study, 4 for the pilot's five seeds and 4 for SloBERTa's five, with room for a rerun. Ends early if the pilot does not train on the GLiNER span head ([M1]).
- **Pre-registered at**: 9384e74
- **Closed**:

## Design

- **What is measured**: strict span F1 counts a predicted entity as correct only when its start, end and label all match a gold entity, as in the backbone experiment. Counting: "Ljubljana" tagged as a location where the gold has a location on the same characters. Not counting: "Univerza v Ljubljani" tagged as an organisation when the gold span adds a following word, or the right span tagged as a location.
- **Inputs**: the pilot's exported checkpoint, Pile-NER at the backbone experiment's pinned revision, and the Slovene NER validation and test splits, described in `## Datasets`.
- **Method / factors**: one pass from the pilot checkpoint to a comparison with the earlier encoders.
  - Copy the pilot's final checkpoint into the experiment's data and check it loads into GLiNER's span model ([M1])
  - Tune the pilot's training settings in its own Optuna study on validation ([M2])
  - Train the pilot at its picked settings over five seeds, and SloBERTa at its stored settings over five seeds on the same GPU host ([M3])
  - Score every model on the Slovene splits and compare with the stored predictions of the earlier encoders ([M4])
  - Factors: the backbone is scientific: the pilot, against SloBERTa retrained on ijs-black, and mmBERT-base as stored. The training settings are a nuisance, tuned with the backbone experiment's trial budget. Fixed at the backbone experiment's values: the training data, 5,000 steps, 2 records per forward pass with 4 accumulated, one GPU per run and per study, the longest span and the label strings.
- **Metrics**: primary strict span F1; secondary relaxed span F1, per-label F1, peak inference memory and documents per second — each defined in `experiments/GLOSSARY.md`.
- **Protocol**: each Optuna trial and each seeded run is a tracked MLflow run under `slm4ie/modernbert-gliner-slovenian`; trials carry the type tag tuning, seeded runs baseline. The earlier encoders are not retrained: their tracked runs and saved predictions in `slm4ie/gliner-backbones-slovenian` are read as they stand ([D1]). The pilot's settings and the outcome of [D3] are fixed before any test score is computed; scoring is recomputed by `analysis.py` from the saved predictions, tracked tier only.
- **Compute**: ijs-black, 14 GPU-hours — two RTX PRO 6000 Blackwell GPUs (96 GB each) on the shared GPU host, logging to the project's MLflow server over the network.
- **People**: none — the experiment needs no annotation or review hours.
- **Data access**: none — the pilot checkpoint is the project's own, Pile-NER is Apache-2.0 and already downloaded, and the Slovene NER splits are already built.
- **External dependency**: none — training and scoring run on the project's own hosts.

## Datasets

- **Pile-NER** (external; silver labels): one item is an English web passage split into words, with entity spans whose free-form label names a language model wrote. It is urchade/pile-mistral-v0.1 at the backbone experiment's pinned revision, copied from that experiment's download into this one's `raw/pile-ner/`, byte-identical; spans indexing past their passage are dropped. [Size and drops](tables/dataset-pile-ner-summary.csv) [Fields](tables/dataset-pile-ner-fields.csv) [Spans per frequent label](tables/dataset-pile-ner-statistics.csv)
- **Slovene NER splits** (benchmark; gold labels): one item is a whole document with character spans. The validation and test splits of `ner/ssj500k`, `ner/suk`, `ner/janes_tag` and `ner/slavicner` from the task registry, the same files the backbone experiment read, copied to ijs-black with matching hashes and read in sentence windows of at most 1,000 characters. [Documents and windows](tables/dataset-slovene-ner-summary.csv) [Fields](tables/dataset-slovene-ner-fields.csv) [Spans per entry, split and label](tables/dataset-slovene-ner-statistics.csv)

## Methods

### M1 — Copy the pilot checkpoint and check it loads into GLiNER

- **Input**: the HuggingFace export of the pilot's final checkpoint, from the run the pilot experiment reports, and Pile-NER.
- **Output**: the checkpoint under the experiment's `raw/modernbert-pilot/`, with the hash of its weights recorded; a check that every encoder weight loads and that the tokenizer GLiNER loads gives each word of a Slovene sentence its leading space; and a short training run that lowers the loss and predicts spans.
- **How**:
  1. Copy the export's weights, config and tokenizer, made from run 0e0b096c of the pilot experiment, by hand into `raw/modernbert-pilot/`, and pin the weights' sha256 in the config; a backbone whose weights differ is refused.
  2. Load the pilot's encoder alone and read the loader's report: no encoder weight may be missing or misshapen, and only the masked-language-model head may go unused. Then build GLiNER's span model on the pilot and tokenize a Slovene sentence split into words and joined by single spaces; the check passes when both give the same tokens. The natural sentence is tokenized and recorded beside them: GLiNER's word split gives every punctuation mark a leading space, which pretraining saw only after a real space.
  3. Train `smoke.steps` optimizer steps on `smoke.records` Pile-NER records at the shared training settings, then predict 50 disjoint probe records at threshold 0.5. The pilot passes when the mean of the first three logged losses exceeds that of the last three and at least one span is predicted ([D6]).
- **Code**:
  - step 1: `slm4ie/evaluation/gliner_training.py::prepare_backbone`
  - step 2: `train_gliner.py::check_tokenizer`
  - step 3: `slm4ie/evaluation/gliner_training.py::smoke`
- **Settings**: `smoke.records` (training records, 12,000), `smoke.steps` (optimizer steps, 1,500), `smoke.log_every` (steps between two logged losses, 100), `smoke.probe_records` (probe records, 50), `smoke.seed` (seed of the draw and the trainer, 0), `backbones.modernbert-pilot.sha256` (the weights' hash), in `configs/train-backbone.yaml`

### M2 — Tune the pilot's training settings in its own Optuna study

- **Input**: Pile-NER in GLiNER format and the pooled ssj500k and SUK validation splits.
- **Output**: the trial with the highest pooled validation strict span F1, and its settings.
- **How**: the backbone experiment's study, unchanged: the TPE sampler (Tree-structured Parzen Estimator, which proposes settings near those that scored well) over the two learning rates, the warm-up share and the weight decay, 8 trials of 5,000 steps with median stopping, on one GPU.
- **Code**: `slm4ie/evaluation/gliner_training.py::search`
- **Settings**: `search` (trials, pruner and search space, 8 trials), `schedule` (steps and validation interval, 5,000 and 1,000), in `configs/train-backbone.yaml`, equal to the backbone experiment's

### M3 — Train the pilot and SloBERTa over five seeds on the same GPU host

- **Input**: Pile-NER, the settings of [M2], and SloBERTa's settings from the backbone experiment's study.
- **Output**: one GLiNER model per backbone and seed, seeds 0 to 4, with its MLflow run holding its validation scores and its predictions on every validation and test split; SloBERTa's runs carry the variant `sloberta-ijs-black`.
- **Code**: `slm4ie/evaluation/gliner_training.py::train`, with `backbone_settings`, which takes SloBERTa's fixed settings from its config entry and the pilot's from its study
- **Settings**: `seeds.default` (seeds 0 to 4), `backbones.sloberta-ijs-black.settings` (the settings of SloBERTa's five earlier runs), in `configs/train-backbone.yaml`

### M4 — Score every model and compare with the stored encoders

- **Input**: the predictions of [M3], and the stored predictions of SloBERTa, XLM-R base, mDeBERTa-v3-base and mmBERT-base from the backbone experiment's runs.
- **Output**: strict and relaxed span F1 per test set and pooled, and the two-level paired bootstrap intervals of the two comparisons.
- **How**: each run predicts every split inside its training run; `analysis.py`, written at the first analysis pass, scores the saved predictions of the tracked runs of both experiments and bootstraps documents, then seeds.
- **Code**: `slm4ie/evaluation/gliner_training.py::predict_entries` for the predictions; `slm4ie/evaluation/scoring.py::seeded_paired_difference_interval` for the intervals

## Decisions

### D1 — Reuse the earlier encoders' runs and code unchanged

- **Decision**: the pilot trains through the backbone experiment's training script and settings, with only the backbone and the experiment name changed. XLM-R base, mDeBERTa-v3-base and mmBERT-base are not retrained, nor are SloBERTa's earlier runs replaced: their seeded runs and saved test predictions are read from the backbone experiment's MLflow runs.
- **Why**: the comparison is fair only if everything but the backbone is the same. Since those runs the lock has dropped and added packages GLiNER training does not use, while torch, transformers and gliner are unchanged. Retraining them would cost about 15 GPU-hours to reproduce numbers already stored.
- **Alternatives**:
  - Retrain every encoder on ijs-black: one machine for all, but about three times the compute, and the earlier runs already cover the seed spread.
- **History**:
  - 2026-12-11 (before runs) first version.
  - 2026-12-11 (before runs) the backbone experiment's training script moved into `slm4ie/evaluation/gliner_training.py`, which both experiments' scripts now call, so this one runs the same code without importing from another experiment's folder; that experiment's study names, data folder and run tags are unchanged.

### D2 — Score the pilot's final checkpoint, as exported

- **Decision**: the backbone is the HuggingFace export of the pilot's final checkpoint, after the learning-rate decay, copied into the experiment's data with the hash of its weights.
- **Why**: the final checkpoint is the model the pilot experiment reports and the one any later experiment starts from. An earlier checkpoint would test a model nobody uses.
- **History**:
  - 2026-12-11 (before runs) first version.

### D3 — Retrain SloBERTa over five seeds on the pilot's GPU host

- **Decision**: SloBERTa is retrained over seeds 0 to 4 on ijs-black at the settings stored on its earlier runs, and C1 compares the pilot with these runs. SloBERTa's five stored runs are read beside them as the shift the machine adds.
- **Why**: the earlier encoders trained on a 16 GB GPU, the pilot on another kind. A one-seed check with a 2-point tolerance would miss a 1.5-point shift about three times in four, enough to move the interval across a bound; the earlier seeds spread by 0.71 points.
- **Alternatives**:
  - One SloBERTa seed with a 2-point tolerance: about 3 GPU-hours less, but blind to shifts that can move C1.
- **History**:
  - 2026-12-11 (before runs) first version, one seed with a 2-point tolerance.
  - 2026-12-11 (before runs; user) five seeds on ijs-black, C1 read against them, after the design review.

### D4 — Train the pilot over five seeds, as the compared pair was

- **Decision**: the pilot trains five seeds at its picked settings, the count the backbone experiment gave the two backbones its comparison rested on.
- **Why**: C1 compares the pilot with five SloBERTa seeds, and the margin is close to the measured interval width, so the seed part of the interval must be as narrow as SloBERTa's.
- **History**:
  - 2026-12-11 (before runs) first version.

### D5 — Open a SUK-trained round when C1 is too close to call

- **Decision**: if C1's interval straddles −Δ, round R2 retrains the pilot and SloBERTa over five seeds each with the SUK training split added to Pile-NER, as the backbone experiment's second pass did, and reads them on the SUK test split.
- **Why**: the earlier encoders that trailed SloBERTa landed on the margin, so an unclear result is likely. Slovene training then shows whether the gap comes from transfer from English or from the encoder, which decides whether the recipe goes back.
- **Alternatives**:
  - Run the SUK pass in this round regardless: about 4 GPU-hours spent even when C1 decides.
  - Let the recipe decision wait for the task-registry baselines (#44): no runs, but no answer from this experiment.
- **History**:
  - 2026-12-11 (before runs; user) chosen after the design review.

### D6 — Smoke-test for 1,500 steps on 12,000 records

- **Decision**: the pilot's smoke test trains one pass over 12,000 Pile-NER records, 1,500 optimizer steps, before predicting the probe records.
- **Why**: at 300 steps on 2,000 records, the backbone experiment's decoder smoke test, the pilot and SloBERTa both lowered the loss but predicted no span, though SloBERTa reached 72.7% strict F1 at the full schedule. At 1,500 steps both predict spans, the pilot 231 and SloBERTa 144, so the test now separates a backbone that cannot learn from a short schedule.
- **History**:
  - 2026-12-11 (before runs) set after two scratch smoke runs per backbone on ijs-black.
