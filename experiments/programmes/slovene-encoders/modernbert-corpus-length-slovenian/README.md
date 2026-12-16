---
title: Does ModernBERT-base pretrained longer on the rebuilt Slovene corpus make a better GLiNER backbone than the pilot, and do six passes beat four?
slug: modernbert-corpus-length-slovenian
short: ModernBERT corpus and length
category: methods
branch: exp/modernbert-corpus-length-slovenian
base_commit: 6e9a993
status: running
kind:
ticket: "#103"
pr:
mlflow: http://localhost:5555/#/experiments/22
builds_on: [modernbert-pilot-slovenian, modernbert-gliner-slovenian]
varies: [pretraining-recipes/over-training-small-models]
uses: [encoder-transformers/modernbert, subword-tokenizers/byte-level-bpe]
tests: []
evidence: {}
types: [baseline]
concluded:
---

# Does ModernBERT-base pretrained longer on the rebuilt Slovene corpus make a better GLiNER backbone than the pilot, and do six passes beat four?

## Hypothesis

- **Question**: When ModernBERT-base is pretrained for six passes over the rebuilt Slovene corpus, does it make a better zero-shot GLiNER backbone than the pilot model, and does it beat the same run stopped at four passes?
- **Decision it informs**: Whether the new model replaces the pilot as the project's Slovene ModernBERT, the one the encoder baselines and the GLiNER work use. It also sets how many passes the full-scale pretraining run pays for: more than four if six passes beat four, four otherwise.
- **Builds on**:
  - `modernbert-pilot-slovenian`: the pilot's validation loss still fell over its fourth pass, beyond the noise band, so a longer run might help; it was never scored on a downstream task, and it trained on the corpus before the looser filters.
  - `modernbert-gliner-slovenian`: it scored the pilot as a GLiNER backbone on the same test documents. At the fixed threshold of 0.5 the pilot trailed SloBERTa by 4.5 points of strict span F1; at thresholds picked on validation the two tied, 72.9 against 73.1 [modernbert-gliner-slovenian:F7]. It left open whether a longer run or another corpus moves the pilot's score, and its study picked the GLiNER settings this experiment reuses.
- **Disclosure**: numbers seen: the pilot reached a validation loss of 0.987 and 78.1% masked-token accuracy on the old validation split. The pilot's GLiNER score was seen after the plan was approved: 72.9 points of pooled test strict span F1 at thresholds picked on validation, 68.6 at 0.5, with seeds 0 to 4 on the training host [modernbert-gliner-slovenian:F7]. No checkpoint of the new run exists, so no score of the new model has been seen.
- **Statement**: Pretrained for six passes over the rebuilt corpus with the pilot's recipe, ModernBERT-base scores higher than the pilot as a zero-shot GLiNER backbone by more than the margin set from the measured interval width of strict span F1, and higher than the same run decayed at four passes by more than that margin.
- **Rationale**:
  - **The pilot was still improving when it stopped.** Its validation loss fell by 0.016 over the fourth pass at constant learning rate, more than the 0.011 width of the bootstrap interval of its final loss [modernbert-pilot-slovenian:F1].
  - **The rebuilt corpus holds more text, and more of it edited.** The looser per-source filters kept 32.0 million documents and 10.1 billion words, against 22.8 million and 6.6 billion, and most of the added text is academic, medical and edited prose the old filters dropped.
  - **Repeated passes return less each time.** Muennighoff et al. found up to about four passes over the same data almost as useful as new data, and less after; six passes over a corpus 1.5 times larger still sees each document fewer times per new token than more passes over the old one.
  - **The data can carry the comparisons, by the counts on disk.** The pooled test splits hold 530 documents. On them, the paired interval between two encoders was 3.8 to 4.3 points wide, mostly from resampling documents, since seeds varied by only 0.4 to 0.7 points; the margin is therefore set from a measured width before the clauses freeze ([D6]). Pretraining costs about 247 GPU-hours at the 28.4 billion training tokens per pass the conversion counted, and the backbone runs about 30, as the pilot's settings study is reused ([D3]) ([scoping table](tables/scoping-pretraining-budget.csv)).
- **Predictions**: Every clause is read on the pooled test documents of `ner/ssj500k` and `ner/suk`, cut into the benchmark's sentence windows, with fixed label strings as prompts, as the backbone experiment of the zero-shot extraction programme scored them. Each checkpoint trains a GLiNER model on English Pile-NER over five seeds, at the settings the pilot's study picked in modernbert-gliner-slovenian ([D3]). Each run predicts at the threshold that scores the highest pooled strict span F1 on the ssj500k and SUK validation documents ([D7]). Intervals are 95% paired bootstraps over test documents and seeds; they do not cover the spread between pretraining runs, since each corpus has one run.
  - **C1 — the six-pass model against the pilot on strict span F1**: better if the interval of the difference lies above +Δ; worse if it lies below −Δ, Δ = 1.5 points, the margin set from the measured interval width — equivalent inside ±Δ, undecided when it straddles; better means the new model replaces the pilot ([D3], [D6]; measured by [M4]).
  - **C2 — the six-pass model against the four-pass branch on strict span F1**: better if the interval of the difference lies above +Δ; worse if it lies below −Δ, Δ = 1.5 points, the margin set from the measured interval width — equivalent inside ±Δ, undecided when it straddles; better means the full-scale run plans more than four passes ([D2], [D3], [D6]; measured by [M4]).
  - **C3 · diagnostic — the pilot-length branch against the pilot on strict span F1**: better if the interval of the difference lies above +Δ; worse if it lies below −Δ, Δ = 1.5 points, the margin set from the measured interval width — equivalent inside ±Δ, undecided when it straddles; it says how much of any gain comes from the corpus alone, at the pilot's training length ([D2], [D3], [D6]; measured by [M4]).
  - **Q1 · diagnostic · measured — How masked-token loss falls with tokens on each corpus**: read on a figure of validation loss on the new validation split against tokens seen, the constant-rate curve with the three decayed checkpoints and the pilot marked; reported as each decayed checkpoint's and the pilot's loss, all scored through the exported model, with a 95% bootstrap interval over validation documents, overall and per source for sources with at least 100 validation documents; the curve itself comes from the training log ([D4]; measured by [M3]).
  - **Q2 · diagnostic · measured — Whether the longer run stays stable**: read on the training-dynamics figure of training loss and gradient norm against tokens seen, per-bin maxima beside means; reported as the count of spikes by the pilot's rule over the main run and each branch, batches logged twice after a resume counted once, and the gradient norm's range after warmup ([D1]; measured by [M5]).
  - **Verdict rule**: C1 better with C2 better is adopted, the six-pass reading: the new model replaces the pilot and the full-scale run plans more than four passes. C1 better with C2 equivalent or undecided is adopted, the four-pass reading: the six-pass model replaces the pilot, and the full-scale run plans four passes, since nothing shows more passes pay. C1 better with C2 worse is adopted, the over-training reading: the four-pass branch replaces the pilot, as it beats the six-pass model that beats the pilot, and the full-scale run plans four passes. C1 equivalent or worse is rejected: the pilot stays, whatever C2 says. C1 undecided is partial, the evaluation-size reading: the pilot stays until a larger evaluation set separates the two.
  - **Read beside the clauses, not as clauses**: the four-pass branch against the pilot; every checkpoint's strict span F1 per test set, and at the fixed threshold of 0.5; the pilot's score here beside its 72.9 points in modernbert-gliner-slovenian, and SloBERTa's 73.1 there; the pilot's and the new model's masked-token loss on the old validation split; tokens per word of the tokenizer on each source of the new corpus; the count of pilot training documents in the new validation split, expected 0; the count of test documents that share a run of 32 tokens, about 12 words, with the old and with the new training split; throughput, GPU use and wall-clock hours.
- **Outcome**: open

## Rounds

### R1 — six passes on the rebuilt corpus with two decay branches, scored as GLiNER backbones

- **Opened**: 2026-12-11
- **Tests**: whether the rebuilt corpus and a longer run give a better GLiNER backbone than the pilot, now that the looser corpus exists and before the full-scale run fixes its budget.
- **Clauses**: C1, C2, C3, Q1, Q2
- **Budget**: about 290 GPU-hours: 247 for pretraining on two GPUs, 30 for the backbone runs, the margin check included, and a few hours of slack. Ends early if, after warmup, the gradient norm's 500-batch mean stays above twice the pilot's 0.29 for 1,000 batches.
- **Pre-registered at**: 5b4ee60
- **Closed**:

## Design

- **What is measured**: strict span F1 counts a predicted entity as correct only when its start, end and label all match a gold entity; a span off by one word, or with the right words but the wrong label, counts as both a false positive and a missed entity.
- **Inputs**: The rebuilt curated Slovene corpus slm4ie-pretrain after sentence deduplication, tokenized with the 32,000-token byte-level BPE tokenizer the pilot used; English Pile-NER for GLiNER training; the ssj500k and SUK NER test splits for scoring; described in `## Datasets`.
- **Method / factors**: One long pretraining run with two decay branches, then each checkpoint scored as a GLiNER backbone.
  - Pretokenize the rebuilt corpus under a new registry entry, splitting by document as the pilot did ([M1])
  - Pretrain ModernBERT-base for six passes at constant learning rate with the pilot's recipe, decaying at the end and in two branches ([M2])
  - Score the pilot and each decayed checkpoint on the new validation split, overall and per source ([M3])
  - Train a GLiNER model on each checkpoint over five seeds, pick each run's threshold on validation and score strict span F1 on the test splits ([M4])
  - Count loss and gradient spikes as the pilot did ([M5])
  - Factors: scientific, the corpus (old, rebuilt) and the training length (66.8 billion tokens, four passes, six passes); nuisance, the GLiNER settings, picked once on the pilot and shared ([D3]); fixed, the architecture, optimizer, batch size, tokenizer and sequence length ([D1])
- **Metrics**: primary strict span F1; secondary masked-token cross-entropy, masked-token accuracy, gradient norm — each defined in `experiments/GLOSSARY.md`
- **Protocol**: one pretraining run of six passes and two decay branches from its constant-rate checkpoints, one seed, each a tracked MLflow run; the 20 seeded backbone runs are tracked runs, at the settings of the tracked study of modernbert-gliner-slovenian ([D3]); the 10 calibration runs of [D6] are scratch runs. Scoring is recomputed by `analysis.py` from saved predictions.
- **Compute**: 290 GPU-hours — two RTX PRO 6000 GPUs (96 GB) on the host the pilot used, for about 124 hours of pretraining; the backbone runs on one GPU each of the same host, so every GLiNER run shares one machine ([D5]).
- **People**: none — no annotation or review hours.
- **Data access**: none — the corpus, tokenizer and NER sets are the project's own or already prepared.
- **External dependency**: none — the runs call no hosted model or service.

## Datasets

- **slm4ie-pretrain-looser** (own; none labels): one item is a 1,024-token sequence cut at sentence boundaries from one document of the curated Slovene corpus built with the looser per-source filters, after sentence deduplication, tokenized with bpe-32000. 0.1% of documents are held out by a seeded hash of the document id as the validation split (seed 13), as for the pilot; the counts come from the conversion manifest in `configs/corpus-manifest.json`. [size and grouping](tables/dataset-slm4ie-pretrain-looser-summary.csv) [fields](tables/dataset-slm4ie-pretrain-looser-fields.csv) [tokens by source](tables/dataset-slm4ie-pretrain-looser-statistics.csv)

## Methods

### M1 — Pretokenize the rebuilt corpus under a new entry

- **Input**: the documents of curated stage 06 of the rebuilt corpus and the exported bpe-32000 tokenizer.
- **Output**: 1,024-token training and validation sequences in the ModernBERT data format, with a manifest of counts per source.
- **Code**: `slm4ie/data/pretokenize/run.py::convert_entry`
- **Settings**: `max_seq_len` (longest sequence, 1,024 tokens), `validation_share` (share of documents held out, 0.001), `seed` (seed of the split hash, 13), in `configs/data/pretokenize.yaml`, entry `sentence-dedup-looser/bpe-32000-modernbert-1024`

### M2 — Pretrain ModernBERT-base for six passes with two decay branches

- **Input**: the training split from [M1], packed into batches of 4,608 sequences.
- **Output**: constant-rate checkpoints, the decayed checkpoints at 66.8 billion tokens, at four passes and at six passes, and per-batch loss, learning rate and gradient norm in MLflow.
- **How**:
  1. ModernSloBERT's training script launches upstream ModernBERT's training code with `configs/pretrain-six-pass.yaml`, the pilot's config with the corpus, the length and the decay changed.
  2. Each decay branch relaunches the same config from the last constant-rate checkpoint of the main run at or before its decay start, with its own run name, length and decay length.
  3. The learning rate holds at its peak until the run's length minus its decay length, then falls linearly to zero, so a branch resumed from a constant-rate checkpoint decays without changing what came before.
- **Code**: `experiments/tools/analysis_helpers.py::training_settings`
- **Settings**: `max_duration` (training length: 170,217,000,000 tokens for the main run, 66,836,000,000 for the pilot-length branch, 113,478,000,000 for the four-pass branch), `scheduler.t_decay` (decay length: 17,021,700,000, 6,700,000,000 and 11,347,800,000 tokens), `run_tag` (run-name suffix of a branch: `_pilot-length`, `_four-pass`), `load_path` (the main run's checkpoint a branch starts from: the last one whose token count is at or below the branch's decay start, 60,136,000,000 or 102,130,200,000 tokens, read from the checkpoint at launch, since the batch-size warmup makes the batch count no fixed multiple of tokens), in `configs/pretrain-six-pass.yaml`. A branch launches with these overrides:
  - pilot-length: `run_tag=_pilot-length max_duration=66836000000tok scheduler.t_decay=6700000000tok load_path=<checkpoint>`
  - four-pass: `run_tag=_four-pass max_duration=113478000000tok scheduler.t_decay=11347800000tok load_path=<checkpoint>`
  - every launch, the main run included, logs to the project's MLflow server, which ModernSloBERT's training script takes from `MLFLOW_TRACKING_URI` since its commit d2ad8a4, with `loggers.mlflow.experiment_name=slm4ie/modernbert-corpus-length-slovenian` and the tags `tier`, `type=baseline`, `variant` (`six-pass`, `pilot-length` or `four-pass`), `round=R1`, `branch` and `base_commit`, each as `loggers.mlflow.tags.<tag>=<value>`

### M3 — Score each checkpoint on the new validation split

- **Input**: the validation split from [M1], the pilot's final checkpoint and each decayed checkpoint of [M2].
- **Output**: each sequence's document, source, masked-token count and summed loss per checkpoint, and the mean loss with its bootstrap interval, overall and per source.
- **How**:
  1. Mask 15% of each sequence's tokens with a fixed seed and sum the cross-entropy over masked positions, as the pilot's export check did.
  2. Read each sequence's document and source from its id, `<source>:<document>#<chunk>`.
  3. Draw 1,000 resamples of whole documents with replacement; each draw's loss is its summed loss over its summed masked tokens, and the 2.5th and 97.5th percentiles give the interval.
- **Code**:
  - step 1: `experiments/programmes/slovene-encoders/modernbert-pilot-slovenian/bootstrap_loss.py::score_samples`
  - step 2: `experiments/programmes/slovene-encoders/modernbert-pilot-slovenian/bootstrap_loss.py::document_of`
  - step 3: `experiments/programmes/slovene-encoders/modernbert-pilot-slovenian/bootstrap_loss.py::bootstrap`

### M4 — Train and score a GLiNER model on each checkpoint

- **Input**: each checkpoint's HuggingFace export, Pile-NER for training, the ssj500k and SUK splits for validation and test.
- **Output**: one tracked run per checkpoint and seed with its saved predictions, each run's threshold picked on validation, and strict span F1 at it with paired bootstrap intervals.
- **How**:
  1. Check the export's weights against the sha256 the config pins; an export that differs is refused.
  2. Train GLiNER's span model for 5,000 optimizer steps at the pilot's picked settings, once per seed.
  3. Predict every validation and test split, keeping each span with its score down to the 0.05 floor.
  4. For each run and each threshold t from 0.05 to 0.95 in steps of 0.05, keep the spans scored over t and score pooled strict span F1 on the ssj500k and SUK validation documents. Take the t with the highest score, the lower on a tie, and score the test splits at it.
- **Code**:
  - steps 1 to 3: `train_gliner.py`, which runs `slm4ie/evaluation/gliner_training.py::train`
  - step 4: `analysis.py`, with `threshold_grid` and `pick_threshold` of `experiments/tools/analysis_helpers.py`, the pick modernbert-gliner-slovenian made
- **Settings**: `backbones.<name>.local` and `.sha256` (the export and its hash), `backbones.pilot.settings` (the two learning rates, warm-up share and weight decay, shared by every checkpoint), `seeds.default` (seeds 1 to 5), `prediction_floor` (0.05), in `configs/train-backbone.yaml`

### M5 — Count training spikes per 500 batches

- **Input**: per-batch training loss and gradient norm of [M2], binned per 500 batches.
- **Output**: one row per bin flagging a gradient spike and a loss spike.
- **Code**: `experiments/programmes/slovene-encoders/modernbert-pilot-slovenian/analysis.py::spike_rows`

## Decisions

### D1 — Keep the pilot's recipe except the length

- **Decision**: The architecture, StableAdamW optimizer, peak learning rate 8e-4, 4,608 sequences per batch, 30% training masking, 2-billion-token warmup, bpe-32000 tokenizer and 1,024-token sequences are the pilot's. Only the training length and the decay branches change.
- **Why**: The pilot trained stably with this recipe [modernbert-pilot-slovenian:F4]; changing more than the corpus and length would leave a gain unexplained.
- **Alternatives**:
  - Extend the context to 8,192 tokens in the decay, as upstream does: needs a second pretokenized corpus and adds a third factor.
  - Retrain the tokenizer on the rebuilt corpus: breaks the comparison with the pilot.
- **History**:
  - 2026-12-11 (before runs; user) pilot recipe and bpe-32000 kept, six passes.

### D2 — Branch decays from the constant-rate run

- **Decision**: The learning rate stays constant after warmup and decays linearly to zero over the last 10% of six passes. Two branches decay from constant-rate checkpoints at 60.1 billion tokens and at 90% of four passes, so they end at 66.8 billion tokens and at four passes. The checkpoint each starts from is recorded.
- **Why**: A finished model at each length needs its own decay, which gave three times the fourth pass's gain in the pilot [modernbert-pilot-slovenian:F2]. Branching costs 10% per length instead of a full run. Decaying inside the named length, as the pilot did, makes the first branch match the pilot's 60.1 billion constant-rate and 6.7 billion decay tokens.
- **Alternatives**:
  - Three separate runs of different lengths: about twice the GPU-hours.
- **History**:
  - 2026-12-11 (before runs) branches at the pilot's length and at four passes.
  - 2026-12-11 (before runs) branches start at 90% of their length so they end at it, after the design review.

### D3 — Score backbones on one setting over five seeds

- **Decision**: The GLiNER recipe of the backbone experiment trains every checkpoint, two records per forward pass, at the settings the pilot's 8-trial Optuna study picked in modernbert-gliner-slovenian, its trial 0. All five checkpoints train at them over seeds 1 to 5. A score is the mean of per-seed micro strict span F1; the interval resamples test documents, then seeds.
- **Why**: Shared settings make a difference come from the backbone, not the search. A study here would repeat that one: the same pilot export, search space, sampler seed and trial budget. Leaving out seed 0, the winning trial's, keeps it out of the pilot's score. Two records per pass keep labels without spans in training.
- **Alternatives**:
  - Run the pilot's study again here: about 3 GPU-hours, to repeat a study whose result is on record.
  - A study per checkpoint: four times the tuning cost, and a gap could come from a luckier search.
  - Masked-token loss alone: cannot show extraction quality.
- **History**:
  - 2026-12-11 (before runs; user) GLiNER strict span F1 as primary metric, 1-point margin.
  - 2026-12-11 (before runs) seeds 1 to 5 and two records per pass, after the design review; the margin moved to [D6].
  - 2026-12-16 (before runs) the settings come from the pilot's study in modernbert-gliner-slovenian, run 62b7fa9051734bcf8fc463a3ab5705e9, in place of a study here.

### D4 — Pretokenize under a new entry, same split rule

- **Decision**: The rebuilt corpus is pretokenized under a new registry entry with the pilot's split seed (13) and validation share (0.001). Before launch, the count of pilot training documents in the new validation split is checked.
- **Why**: The old output is the only copy of the pilot's training data, since the curated corpus was rebuilt in place. The split hashes each document id, so with the same seed and share an old training document stays in training.
- **History**:
  - 2026-12-11 (before runs) new entry, same seed and share.
  - 2026-12-16 (before runs; user) the pilot's entry is removed from the registry and its folder kept on disk: the entry named the rebuilt stage, so a full pretokenize run failed on it and its forced rebuild would have overwritten the pilot's data.

### D5 — Pretrain on two GPUs as the pilot

- **Decision**: Pretraining runs on two RTX PRO 6000 GPUs of the host the pilot used.
- **Why**: The project's allowance there is two GPUs, and the same setup keeps the batch ramp and the throughput comparable with the pilot.
- **Alternatives**:
  - Three GPUs: about 75 hours instead of 112, but above the allowance and with a different batch ramp.
- **History**:
  - 2026-12-11 (before runs; user) two GPUs.

### D6 — Set the margin from a measured interval width

- **Decision**: Before the clauses freeze, GLiNER trains on the pilot's final checkpoint and its constant-rate checkpoint nearest 33 billion tokens, seeds 1 to 5 each, in untracked runs at thresholds picked on validation ([D7]). Δ is half their paired 95% interval's width, rounded up to 0.5 points, at least 1. Measured at 2.4 points wide, Δ is 1.5 ([margin table](tables/train-backbone-calibration-margin-by-comparison.csv)).
- **Why**: Equivalence needs the interval inside ±Δ, so a Δ under half the width is out of reach. Encoder pairs gave widths of 3.8 to 4.3 points on this test set, but two checkpoints of one run may err on the same documents. The half-length checkpoint also shows whether F1 moves with pretraining length.
- **Alternatives**:
  - Add the 1,937 SUK training documents to the evaluation set: about halves the width, but departs from the test set SloBERTa was scored on.
  - Set Δ at 4 points now: most results would read equivalent.
- **History**:
  - 2026-12-11 (before runs; user) 1-point margin chosen from the seed spread alone.
  - 2026-12-11 (before runs; user) margin set from a measured width, after the design review showed 1 point below what the test set resolves.
  - 2026-12-16 (before runs) the calibration runs predict at picked thresholds, as the clauses read ([D7]).
  - 2026-12-16 (before runs) Δ measured at 1.5 points from the ten calibration runs.

### D7 — Pick each run's threshold on validation

- **Decision**: Every GLiNER run saves each span with its score down to 0.05. Each seeded run is then scored at the threshold from 0.05 to 0.95, in steps of 0.05, that gives the highest pooled strict span F1 on the ssj500k and SUK validation documents; no test score enters the pick.
- **Why**: At 0.5 the pilot found 59% of the gold entities. At picked thresholds it found 71%, its seed spread fell from 2.9 to 0.9 points, and its gap to SloBERTa closed from 4.5 points to 0.2 [modernbert-gliner-slovenian:F7]. A longer run may scale its span scores differently, which a fixed threshold would mix into the comparison.
- **Alternatives**:
  - Keep the threshold at 0.5: the comparison then mixes the checkpoint with its score scale, and the seed spread widens every interval.
  - One threshold per checkpoint from the mean over its seeds: steadier, but a seed whose scores run lower keeps the mismatch.
- **History**:
  - 2026-12-16 (before runs) adopted from modernbert-gliner-slovenian, whose verdict proposes it wherever the project scores span extraction.
