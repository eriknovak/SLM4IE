---
title: Whether a small decoder LLM or an encoder makes the better backbone for zero-shot Slovene GLiNER
slug: gliner-backbones-slovenian  # MLflow experiment: slm4ie/gliner-backbones-slovenian
short: GLiNER backbones
category: methods
branch: exp/gliner-backbones-slovenian
base_commit: 258df65
status: running
kind:
ticket: "#45"
pr:
mlflow: http://localhost:5555/#/experiments/20
builds_on: [ie-benchmark-slovenian]
varies:
  - model-families/encoder-only
  - model-families/decoder-only
  - gliner-features/streaming-span
uses:
  - information-extraction/gliner
tests: []
evidence: {}
types: [baseline, tuning]
concluded:
---

# Whether a small decoder LLM or an encoder makes the better backbone for zero-shot Slovene GLiNER

## Hypothesis

- **Question**: Does a GLiNER model built on a decoder LLM under one billion parameters extract Slovene named entities zero-shot better than one built on the best encoder?
- **Decision it informs**: Which backbone the domain fine-tuning experiment (domain-finetune-slovenian) builds its Slovene GLiNER models on. A decoder that is better by the margin is adopted; otherwise the encoder stays, since an encoder needs less memory.
- **Builds on**:
  - `ie-benchmark-slovenian`: it set the zero-shot reference scores of Claude and open LLMs on four Slovene NER test sets, and left open how close a small extraction model comes to them.
- **Statement**: after training on the same English GLiNER data, each with its own tuned training settings, the best decoder backbone under 1B parameters scores at least Δ points of strict span F1 above the best encoder backbone, with Δ = 5 points as [D11] set it from the measured interval width on Slovene NER, zero-shot.
- **Rationale**:
  - **GLiNER scores text spans against label names, so it can extract labels it never trained on.** That makes it the candidate design for the project's small extraction models, and its quality rests on the backbone that encodes the text.
  - **The backbones bring different strengths to Slovene.** SloBERTa was pretrained on Slovene alone. XLM-R, mDeBERTa-v3 and mmBERT were pretrained on many languages, Slovene among them, and a recent comparison found mmBERT the strongest multilingual GLiNER backbone. Small decoder LLMs such as Qwen3 carry more world knowledge per parameter, and the GLiNER library documents a span head on a causal decoder, its streaming span model.
  - **English training data makes the Slovene scores transfer scores.** Every backbone trains on Pile-NER, the English set behind the public multilingual GLiNER, so no Slovene label is seen in training ([D2]). Slovene validation labels steer only the choice of training settings and of backbone ([D3], [D7]). A second training pass that adds the SUK training split shows whether a zero-shot lead survives supervision ([C2]).
  - **Training settings are tuned per backbone, so the comparison is not decided by a learning rate.** Six backbones differ in tokenizer, depth and attention type, and the decoder head is new. One fixed rate per family could cost one backbone more than the margin ([D7]).
  - **The data can carry the margin only when the two test sets are pooled.** The ssj500k test split holds 88 documents and the SUK test split 442, with 1,031 and 4,304 mentions. In the LLM benchmark the paired interval of a difference was 7.0 points wide on ssj500k alone and 2.5 points on 1,453 SUK documents. Pooled, the 530 current documents should give about 4 points, which is measured before the clauses are frozen ([D4], [D11]). Counts are in [the NER splits and their roles](tables/scoping-ner-splits.csv).
- **Predictions**: every clause is read on the pooled test documents of `ner/ssj500k` and `ner/suk`, cut into the benchmark's sentence windows, with fixed label strings as prompts ([D4], [D8], [D9]). Each backbone trains with the settings its own Optuna study picked, over three seeds, five for the two backbones that enter the comparison ([D5], [D7]). The best encoder and the best decoder are picked on the pooled validation splits, among models under 1B parameters and 8 GB of inference memory ([D3]). Intervals are 95% paired bootstraps over test documents and seeds ([D5]).
  - **C1 — a decoder with the streaming span head against an encoder with the span head, on strict span F1, zero-shot**: better if the interval of the difference lies above +Δ, with Δ = 3 points unless [D11] widened it; worse if it lies below −Δ — equivalent inside ±Δ, undecided when it straddles a bound. Better adopts the decoder for domain fine-tuning ([D3], [D11]; measured by [M5]).
  - **C2 · diagnostic — the same two backbones after adding the SUK training split, read on the SUK test split**: better if the interval of the difference lies above +Δ; worse if it lies below −Δ — equivalent inside ±Δ, undecided when it straddles. It shows whether a zero-shot lead survives once Slovene labels are seen; the ssj500k test split is read beside it ([D3], [D11]; measured by [M5]).
  - **Verdict rule**: C1 better is adopted, the decoder. C1 equivalent or worse is rejected, the encoder stays. C1 undecided with the interval's upper bound below +Δ is also rejected, since the decoder cannot then be better by the margin. C1 undecided with the interval straddling +Δ is inconclusive. If no decoder passes the smoke test and the size gate, C1 is not read and the outcome is rejected, with that reason ([D6], [D3]).
  - **Read beside the clauses, not as clauses**: every backbone's strict span F1 per test set, ssj500k and SUK apart, and on Janes-Tag and SlavicNER; the untrained public multilingual GLiNER on the same splits, as a check on the pipeline ([D10]); parameters, peak inference memory and documents per second per backbone; the ie-benchmark-slovenian scores of Claude and the best local LLM on the current test documents, with the count that have a stored answer and a note that the LLMs read label descriptions; relaxed and per-label F1; the spread across seeds; windows truncated per model, expected none.
- **Outcome**: open

## Rounds

### R1 — encoder and decoder backbones on English GLiNER training data

- **Opened**: 2026-11-30
- **Tests**: which backbone family carries a Slovene GLiNER model, before domain fine-tuning commits to one.
- **Clauses**: C1, C2
- **Budget**: 90 GPU-hours on local GPUs: about 40 for the Optuna studies, 35 for the seeded runs and 10 for the SUK pass. Ends early if no decoder trains on the GLiNER decoder head.
- **Pre-registered at**: aa683cf
- **Closed**:

## Design

- **What is measured**: strict span F1 counts a predicted entity as correct only when its start, end and label all match a gold entity. Counting: "Ljubljana" tagged as a location where the gold has a location on the same characters. Not counting: "Univerza v Ljubljani" tagged as an organisation when the gold span adds a following word, or the right span tagged as a location.
- **Inputs**: Pile-NER for training, the SUK training split for the second pass, and the Slovene NER validation and test splits, described in `## Datasets`.
- **Method / factors**: one pass from a shared training set to a comparison per backbone family.
  - Smoke-test each decoder on the GLiNER decoder head and keep those that train ([M1])
  - Tune each backbone's training settings in its own Optuna study on validation ([M2])
  - Train every backbone at its picked settings, three seeds, five for the compared pair ([M3])
  - Retrain the compared pair with the SUK training split added ([M4])
  - Score every model on the Slovene splits with the shared scorer, and record memory and speed ([M5])
  - Factors: the backbone is scientific: SloBERTa, XLM-R base, mDeBERTa-v3-base, mmBERT-base, Qwen3-0.6B, Qwen3.5-0.8B and GaMS-1B. The training settings are a nuisance, tuned per backbone with one trial budget each. The training data, step count and span length cap are fixed.
- **Metrics**: primary strict span F1; secondary relaxed span F1, per-label F1, peak inference memory and documents per second — each defined in `experiments/GLOSSARY.md`.
- **Protocol**: each Optuna trial and each seeded run is a tracked MLflow run; trials carry the type tag tuning. Scoring is recomputed by `analysis.py` from the saved predictions.
- **Compute**: local GPU, 90 GPU-hours — on a 16 GB GPU; a decoder that does not fit moves to Vega or Leonardo.
- **People**: none — the experiment needs no annotation or review hours.
- **Data access**: none — Pile-NER is Apache-2.0 on HuggingFace, and the Slovene NER splits are already built.
- **External dependency**: none — training and scoring run locally; the LLM reference scores are recomputed from stored answers.

## Datasets

- **Pile-NER** (external; silver labels): one item is an English web passage split into words, with entity spans whose free-form label names a language model wrote. It is urchade/pile-mistral-v0.1, pinned to one revision, read from the experiment's `raw/pile-ner/`; spans indexing past their passage are dropped ([D2]). [Size and drops](tables/dataset-pile-ner-summary.csv) [Fields](tables/dataset-pile-ner-fields.csv) [Spans per frequent label](tables/dataset-pile-ner-statistics.csv)
- **SUK training windows** (derived from SUK; gold labels): one item is a sentence window of at most 1,000 characters from a SUK training document, split into words, with its spans and the five SUK label strings. Built in memory from the `ner/suk` training split, which holds no ssj500k document, for the second comparison ([M4]). [Size and refused spans](tables/dataset-suk-train-summary.csv) [Fields](tables/dataset-suk-train-fields.csv) [Spans per label](tables/dataset-suk-train-statistics.csv)
- **Slovene NER splits** (benchmark; gold labels): one item is a whole document with character spans. The validation and test splits of `ner/ssj500k`, `ner/suk`, `ner/janes_tag` and `ner/slavicner` from the task registry, read in sentence windows of at most 1,000 characters ([D4], [D9]). [Documents and windows](tables/dataset-slovene-ner-summary.csv) [Fields](tables/dataset-slovene-ner-fields.csv) [Spans per entry, split and label](tables/dataset-slovene-ner-statistics.csv)

## Methods

### M1 — Smoke-test each decoder on the GLiNER decoder head

- **Input**: Qwen3-0.6B, Qwen3.5-0.8B and GaMS-1B, and a small slice of Pile-NER.
- **Output**: per decoder, whether a short training run on the streaming span model lowers the loss and predicts spans, and its parameter count with the head, recorded in [D6].
- **How**:
  1. Draw 2,000 training records and 50 disjoint probe records from Pile-NER with seed 0.
  2. Build the streaming span model on the decoder; a vision-language checkpoint is first saved as its text-only decoder.
  3. Train 300 optimizer steps at the shared training settings ([D12]). A batch the trainer skips for lack of GPU memory fails the run.
  4. Compare the mean of the first three logged losses with the last three, one logged every 25 steps.
  5. Predict each probe record against its own labels at threshold 0.5. A decoder passes when the loss falls and at least one span is predicted.
- **Code**: `train_gliner.py::smoke`, with `train_gliner.py::prepare_backbone`, `build_model` and `train_model`
- **Settings**: `smoke.records` (training records, 2,000), `smoke.steps` (optimizer steps, 300), `smoke.log_every` (steps between logged losses, 25), `smoke.probe_records` (probe records, 50), `smoke.seed` (seed of the draw and the trainer, 0), in `configs/train-backbone.yaml`

### M2 — Tune each backbone's training settings in its own Optuna study

- **Input**: Pile-NER in GLiNER format, each backbone kept by [M1], and the pooled ssj500k and SUK validation splits.
- **Output**: per backbone, the trial with the highest pooled validation strict span F1, and its settings.
- **How**:
  1. Draw a trial's settings with the TPE sampler (Tree-structured Parzen Estimator, which proposes settings near those that scored well): the backbone learning rate and the head learning rate on a log scale, the warm-up share, and one weight decay for backbone and head ([D7]).
  2. Train the backbone at those settings for the fixed schedule with seed 0 ([D12], [D13]).
  3. Every `eval_every` steps, predict the pooled ssj500k and SUK validation documents in sentence windows ([M5]) and score strict span F1 over all of them.
  4. Stop the trial when its best score so far falls below the median of the completed trials at the same step, once `startup_trials` trials have completed; the last step is never stopped.
  5. A completed trial's value is its score at the last step. The study ends at `trials` completed or stopped trials.
- **Code**: `train_gliner.py::search`, with `make_validation_callback` and `score_pooled`
- **Settings**: `search.trials` (trials per study, 8), `search.startup_trials` (random trials before TPE and before stopping, 3), `search.sampler_seed` (0), `search.seed` (training seed of every trial, 0), `search.space` (each setting's range and scale), `schedule.eval_every` (steps between validation scores, 1,000), in `configs/train-backbone.yaml`

### M3 — Train every backbone at its picked settings over seeds

- **Input**: Pile-NER and the settings of [M2].
- **Output**: one GLiNER model per backbone and seed, saved under the experiment's `final/models/`, with its MLflow run holding its validation scores and its predictions on every validation and test split ([M5]).
- **How**:
  1. Load the best trial's settings from the backbone's study.
  2. Train the backbone at those settings for the fixed schedule, once per seed: three seeds, five for the two compared backbones ([D5]).
  3. Predict every split with [M5]; validation is scored in the run, test only after the pick ([D3]).
- **Code**: `train_gliner.py::train`, with `tuned_settings` and `train_model`
- **Settings**: `seeds.default` (0, 1, 2), `seeds.compared` (0 to 4), `schedule.steps` (optimizer steps, 5,000), in `configs/train-backbone.yaml`

### M4 — Retrain the compared pair with the SUK training split added

- **Input**: Pile-NER plus the SUK training split, which excludes every ssj500k document, and the two backbones [D3] picked.
- **Output**: one model per backbone and seed, for [C2].
- **How**:
  1. Cut each SUK training document into sentence windows of at most `window_chars` characters and split them into words as GLiNER does.
  2. Turn each character span into the word span that starts and ends on the same characters, and refuse a span that splits a word or crosses a window; 21,198 of the 21,200 spans convert, and 2 cross a window edge. Each window record is trained against every SUK label string, so a window without a name teaches the model to predict none.
  3. Add the 3,359 window records to Pile-NER and train as [M3] does, at each backbone's [M2] settings.
- **Code**: `train_gliner.py::train` with `--training-data pile-ner+suk`, through `training_records` and `slm4ie/evaluation/gliner_models.py::task_examples_to_gliner`

### M5 — Score every model on the Slovene splits and record memory and speed

- **Input**: the models of [M3] and [M4], the untrained public multilingual GLiNER, and the validation and test splits of the four Slovene NER entries in the benchmark's sentence windows.
- **Output**: predictions per window, strict and relaxed span F1 from the shared scorer, peak inference memory and documents per second, and the two-level paired bootstrap intervals of the two comparisons.
- **How**:
  1. Cut each document into windows of whole sentences of at most `window_chars` characters ([D9]).
  2. Prompt every window with the entry's fixed label strings ([D8]) and keep spans scored at least `threshold`.
  3. Add the window's start to each span, so it is a character range of the document under the entry's own tag.
  4. Count a window as truncated when its words exceed the model's word cap, or its backbone tokens with the label prompt exceed the backbone's token cap.
  5. Score validation with the shared span scorer; save the spans of every split, one line per document, as the run's artifacts.
  6. Before predicting, run one warm-up window and reset the GPU memory peak. Peak inference memory is the most GPU memory allocated while predicting every split, weights included, in float32. Documents per second divides the documents of every split by the summed time of the model's inference calls alone.
- **Code**: `slm4ie/evaluation/gliner_models.py::predict_documents`; `train_gliner.py::predict_entries`; `train_gliner.py::score_released` for the public multilingual GLiNER
- **Settings**: `window_chars` (longest window, 1,000), `evaluation.threshold` (lowest span score kept, 0.5), `evaluation.batch_size` (windows per forward pass, 8), `evaluation.entries` and `evaluation.pooled` (the entries scored and pooled), `released.revision` (the public model's pinned commit), in `configs/train-backbone.yaml`

## Decisions

### D1 — Compare seven backbones under 1B parameters, four encoders and three decoders

- **Decision**: encoders SloBERTa, XLM-R base, mDeBERTa-v3-base and mmBERT-base; decoders Qwen3-0.6B, Qwen3.5-0.8B and GaMS-1B.
- **Why**: they span a Slovene-only encoder, the backbone of the public multilingual GLiNER, two other multilingual encoders and the released decoders at or under 1B parameters. The project's own encoders join later, in domain fine-tuning.
- **Alternatives**:
  - XLM-R large and larger decoders: above the size the deployed model may have, so reference points at most.
- **History**:
  - 2026-11-30 (before runs) first version with six backbones.
  - 2026-11-30 (before runs; user) mDeBERTa-v3-base added after the design review.
  - 2026-12-01 (before runs) GaMS-1B counts 1.42 billion parameters with the GLiNER head, so it is not under 1B as this entry first said; [D6] says how it is run.

### D2 — Train every backbone on English Pile-NER

- **Decision**: all backbones train on urchade/pile-mistral-v0.1, the English GLiNER set, with no Slovene NER data.
- **Why**: no multilingual GLiNER set is clearly free of Slovene text, and the multilingual synthetic set has no stated licence. English data keeps every Slovene score a transfer score.
- **Alternatives**:
  - knowledgator/gliner-multilingual-synthetic: closer to Slovene, but may hold Slovene text and its licence is unclear.
- **History**:
  - 2026-11-30 (before runs; user) chosen at planning.

### D3 — Pick the best encoder and decoder on validation, under a size gate

- **Decision**: among models under 1B parameters with the head and under 8 GB of peak inference memory, the backbone of each family with the highest mean strict span F1 over seeds on the pooled ssj500k and SUK validation splits enters both comparisons. Test scores are read only after the pick.
- **Why**: picking on test would bias the comparison toward the luckier test draw. The gate holds the comparison to models the project may deploy.
- **History**:
  - 2026-11-30 (before runs) first version.
  - 2026-11-30 (before runs; user) size gate added, and C2 fixed to C1's pair, after the design review.

### D4 — Read the clauses on the pooled ssj500k and SUK test documents

- **Decision**: the two test splits are pooled into one set of 530 documents for C1. C2 rests on the SUK test split, with ssj500k beside it. Each set is reported apart beside the clauses.
- **Why**: ssj500k alone has 88 test documents, whose interval is too wide for the margin. The two sets share one label set and annotation scheme. After SUK training, SUK is the in-domain reading C2 asks about.
- **History**:
  - 2026-11-30 (before runs) first version.
  - 2026-11-30 (before runs; user) C2 moved to the SUK test split after the design review.

### D5 — Average seeds and bootstrap over documents and seeds

- **Decision**: each backbone trains with three seeds at its picked settings, and the two compared backbones with five. A backbone's score is the mean of its per-seed micro strict span F1. The interval resamples test documents, then seeds within each resample.
- **Why**: without seeds in the interval, a lucky seed could pass the margin. Five seeds on the compared pair narrow the seed part where it decides the verdict.
- **Alternatives**:
  - One seed: a third of the compute, but the interval covers test noise only.
- **History**:
  - 2026-11-30 (before runs; user) three seeds chosen at planning.
  - 2026-11-30 (before runs; user) five seeds for the compared pair and the two-level bootstrap after the design review.

### D6 — Drop a decoder that does not train on the GLiNER decoder head

- **Decision**: a decoder whose smoke test does not lower the loss or predict spans is dropped before the tuning, and this entry names it. A decoder that does not fit the 16 GB GPU trains on the host with two RTX PRO 6000 Blackwell GPUs (96 GB each); GaMS-1B is the one.
- **Why**: the only released GLiNER decoder checkpoint uses Qwen3-0.6B. Qwen3.5 mixes linear-attention layers into its stack and GaMS-1B is an OPT model, so the library may not carry them.
- **History**:
  - 2026-11-30 (before runs) first version.
  - 2026-12-01 (before runs) smoke test: no decoder dropped. Qwen3-0.6B trains (loss 316 to 71 over 300 steps, 142 spans on 50 probe records). Qwen3.5-0.8B trains on its text-only decoder with the flash-linear-attention kernels (loss 461 to 69, 153 spans).
  - 2026-12-01 (before runs; user) GaMS-1B ran out of 16 GB and moves to the two-GPU host rather than being dropped; its smoke test runs there before tuning. At 1.42 billion parameters with the head it is above the [D3] size gate, so it is read beside the clauses and cannot be picked.

### D7 — Tune each backbone's training settings in an Optuna study on validation

- **Decision**: each backbone gets its own Optuna study with the TPE sampler and median pruning, over the backbone learning rate, the head learning rate, warm-up share and weight decay, at one seed. Each study has the same trial budget, and trials score pooled validation strict span F1.
- **Why**: one fixed rate per family could cost a backbone more than the margin and credit the loss to the backbone. Equal budgets keep the tuning fair between backbones.
- **Alternatives**:
  - A three-value learning-rate grid: cheaper to describe, but tunes one setting and wastes trials on poor values.
- **History**:
  - 2026-11-30 (before runs; user) Optuna chosen over a grid at the plan approval.

### D8 — Prompt with fixed English label strings

- **Decision**: the labels are prompted as person (PER), location (LOC), organization (ORG), miscellaneous entity (MISC), adjective derived from a person's name (DERIV-PER), event (EVT) and product (PRO), fixed before any run.
- **Why**: raw tags mean little to a model trained on English label names. Strings chosen after seeing scores would tune on evaluation data.
- **History**:
  - 2026-11-30 (before runs; user) fixed after the design review.

### D9 — Predict on the benchmark's sentence windows, at most 1,000 characters

- **Decision**: each document is cut into whole-sentence windows by the sentence splitter of ie-benchmark-slovenian, at most 1,000 characters each, for training and prediction alike, and spans are mapped back to document offsets.
- **Why**: GLiNER truncates long input, by a different amount per tokenizer. At 2,000 characters, up to half the windows overflowed the 512-token limit of SloBERTa, XLM-R and mDeBERTa (158 of 308 ssj500k windows on mDeBERTa); at 1,000 characters none did on any of the four NER sets. One window size keeps every backbone on the same text.
- **Alternatives**:
  - The benchmark's 2,000-character windows: the same windows as the LLM references, but three encoders would lose the tail of up to half of them.
  - Split a 2,000-character window only where it overflows a backbone: no text cut, but each backbone reads different windows.
- **History**:
  - 2026-11-30 (before runs; user) fixed after the design review.
  - 2026-11-30 (before runs; user) windows narrowed from 2,000 to 1,000 characters after the overflow count at build; the LLM reference scores still come from 2,000-character windows.

### D10 — Score the public multilingual GLiNER untrained as a pipeline check

- **Decision**: urchade/gliner_multi-v2.1 is scored as released on the same splits, beside the clauses.
- **Why**: it was trained on the same Pile-NER data, so the project's own runs on a similar encoder should land near it. A large gap points at the pipeline, not the backbone.
- **History**:
  - 2026-11-30 (before runs; user) added after the design review.

### D11 — Set the margin from the measured interval width before pre-registration

- **Decision**: **Δ = 5 points.** Before the clauses are frozen, the pooled paired interval of the two LLMs of ie-benchmark-slovenian is computed from their stored answers on the 530 current test documents. Δ stays 3 points if it is at most 3 points wide, else its width rounded up. Measured width: 4.4 points ([table](tables/llm-rescore-pooled-interval-by-test-set.csv)).
- **Why**: a margin narrower than the interval the test set can resolve leaves most true gaps undecided.
- **History**:
  - 2026-11-30 (before runs; user) added after the design review.
  - 2026-11-30 (before runs) Δ set to 5 points from the measured width of 4.4 points; both models had a stored answer for all 530 current documents.

### D12 — Train every backbone at a global batch of 8 records with 8-bit AdamW

- **Decision**: every run sits on one GPU and takes an optimizer step per 8 records, whatever the machine: 2 per forward pass with 4 accumulated, or 1 with 8 for mDeBERTa-v3-base and the two Qwen decoders. The optimizer is the 8-bit AdamW of bitsandbytes. A host with two GPUs runs two trials or seeds side by side.
- **Why**: the GLiNER reference batch of 8 with full AdamW ran out of 16 GB on Qwen3-0.6B, and the trainer skips such a batch silently. One setting for all backbones keeps them comparable; it differs from the released multilingual GLiNER's training, which [D10] compares against.
- **Alternatives**:
  - Batch 8 with full AdamW on the two-GPU host for every backbone: the reference setting, but leaves the local GPU idle for most of the 90 hours.
- **History**:
  - 2026-12-01 (before runs) set at the decoder smoke test.
  - 2026-12-01 (before runs) one run per GPU, two side by side on the two-GPU host, in place of one run split across both.
  - 2026-12-01 (during runs) mDeBERTa-v3-base, Qwen3-0.6B and Qwen3.5-0.8B run 1 record per forward pass with 8 accumulated, after mDeBERTa's first trial ran out of 16 GB at step 1,995 and a probe on the longest Pile-NER records showed the same for the decoders; the XLM-R base and SloBERTa studies had finished at 2 per pass. The step stays 8 records.

### D13 — Train every run for 5,000 steps and give each study 8 trials

- **Decision**: every trial and seeded run trains 5,000 optimizer steps, two passes over Pile-NER at 8 records a step. Each study runs 8 trials that complete or are stopped, the first 3 drawn at random. A trial is scored on the pooled validation every 1,000 steps.
- **Why**: on the 16 GB GPU a decoder step takes 1.3 to 1.8 seconds, so a decoder run lasts about 2 to 2.5 hours. Eight trials with early stopping keep the six studies on the local GPU near the 40 GPU-hours set for tuning; GaMS-1B is tuned on the two-GPU host ([D6]). Trials at the full schedule keep the picked learning rate valid for the seeded runs.
- **Alternatives**:
  - More, shorter trials: more settings tried, but a rate best at a short schedule may not hold at the full one.
- **History**:
  - 2026-12-01 (before runs) set at build, from the smoke-test step times.

## Findings

## Verdict

## Reproduce
