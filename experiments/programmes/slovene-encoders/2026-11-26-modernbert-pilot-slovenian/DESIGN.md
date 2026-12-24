# modernbert-pilot-slovenian: design

How this experiment was built and measured. The question, the clauses, the
answer and the findings are in [README.md](README.md).

## Design

- **Inputs**: The curated Slovene pretraining corpus slm4ie-pretrain, tokenized with the 32,000-token byte-level BPE tokenizer trained by the project's tokenizer sweep, which has no experiment record yet (its runs are written up in `docs/notes/`), described in `## Datasets`.
- **Method / factors**: One pretraining run, then an export check.
  - Pretrain ModernBERT-base from scratch with the upstream recipe, Slovene data and tokenizer swapped in ([M1])
  - Score the validation split every 500 batches at 15% masking ([M2])
  - Bootstrap the final checkpoint's validation loss over sequences for a noise band ([M3])
  - Count loss and gradient spikes per 500 batches ([M4])
  - Factors: none varied; architecture, optimizer, learning rate and batch size are fixed at the upstream values ([D2])
- **Metrics**: primary masked-token cross-entropy; secondary masked-token accuracy, gradient norm — each defined in `experiments/GLOSSARY.md`
- **Protocol**: one tracked run, the finished ModernSloBERT run 0e0b096c reported as the record's run ([D1]); one seed, no repeats; its launch record, with GPUs, host and commits, is `configs/launch-2026-11-23.yaml`. The MLflow run lives in the local store of the training host; the imported evaluations are checked against the run's console log, and the ModernSloBERT commit that exported them is recorded.
- **Compute**: 88 GPU-hours, done — local GPU: two NVIDIA RTX PRO 6000 Blackwell (96 GB) for 44 hours on host e3black.
- **People**: none — no annotation or review.
- **Data access**: none — the corpus and tokenizer are the project's own.
- **External dependency**: none — the run calls no hosted model or service.

## Datasets

- **slm4ie-pretrain** (own; none labels): one item is a 1,024-token sequence cut from one document of the curated Slovene corpus that the Slovene training data programme built from 18 sources, after sentence-level deduplication, tokenized with the 32,000-token BPE tokenizer. 0.1% of documents are held out by document as the validation split (seed 13); the counts come from the conversion manifest in `configs/corpus-manifest.json`. [size and grouping](tables/dataset-slm4ie-pretrain-summary.csv) [fields](tables/dataset-slm4ie-pretrain-fields.csv) [tokens by source](tables/dataset-slm4ie-pretrain-statistics.csv)

## Methods

### M1 — Pretrain ModernBERT-base on the training split

- **Input**: the training split of slm4ie-pretrain, one 1,024-token sequence per item, packed into batches of 4,608 sequences.
- **Output**: a checkpoint every 500 batches and per-batch training loss, learning rate and gradient norm in the MLflow run 0e0b096c, on the training host.
- **How**: ModernSloBERT's `scripts/train.py` launched upstream ModernBERT's training code with the resolved config `configs/pretrain-modernbert-base.yaml`, on two GPUs; the training code lives in ModernSloBERT. 30% of tokens are masked per batch; the learning rate follows [D3]. The settings below are tabled from that config in `tables/training-value-by-setting.csv`.
- **Code**: `experiments/tools/analysis_helpers.py::training_settings`
- **Settings**: `max_duration` (training length, 66,836,000,000 tokens), `optimizer.lr` (peak learning rate, 8e-4), `global_train_batch_size` (sequences per batch, 4,608), `mlm_probability` (training masking rate, 0.3)

### M2 — Score the validation split every 500 batches

- **Input**: the validation split, 32,237 sequences, and the model at each 500th batch of [M1].
- **Output**: one row per evaluation, validation loss and masked-token accuracy, in `tables/run-eval.csv`.
- **How**: 15% of tokens are masked and the loss is the mean cross-entropy over masked tokens. ModernSloBERT's `scripts/report_training.py` at commit 005ca9b exported the rows from the run's MLflow store; all 30 match the run's console log to four decimals.
- **Code**: `analysis.py::read_rows`
- **Settings**: `eval_interval` (batches between evaluations, 500), `eval_loader.dataset.mlm_probability` (evaluation masking rate, 0.15)

### M3 — Bootstrap the final validation loss over samples

- **Input**: the HuggingFace export of the final checkpoint and every validation sequence.
- **Output**: each sequence's masked-token count and summed loss in `tables/validation-sample-loss.csv`, and the mean loss with its 95% interval in `tables/bootstrap-final-loss.csv`.
- **How**:
  1. Mask 15% of each sequence's tokens with a fixed seed and sum the cross-entropy over masked positions.
  2. Draw 1,000 resamples of the sequences with replacement; each resample's loss is its summed loss over its summed masked tokens.
  3. Report the 2.5th and 97.5th percentiles as the interval. Each sequence keeps its one mask draw, so the interval covers which sequences and which masks were drawn; it resamples the 32,237 sequences, not the 22,904 documents they come from, so it may be too narrow.
- **Code**:
  - step 1: `bootstrap_loss.py::score_samples`
  - step 2: `bootstrap_loss.py::bootstrap`

### M4 — Count training spikes per 500 batches

- **Input**: `tables/run-train.csv`, one row per 500 batches with the mean and maximum training loss and gradient norm.
- **Output**: one row per bin in `tables/spike-count-by-bin.csv`, flagging a gradient spike and a loss spike.
- **How**: a bin holds a gradient spike when its largest gradient-norm reading, logged once every 10 batches, exceeds three times the bin's mean, and a loss spike when its largest batch loss exceeds its mean by more than 0.5.
- **Code**: `analysis.py::spike_rows`

## Decisions

### D1 — Report the finished run instead of rerunning it

- **Decision**: The record reports the ModernSloBERT run that finished on 2026-11-25 as its one run. No rerun is made.
- **Why**: A rerun costs another 88 GPU-hours and the same recipe, data and seed would repeat the same numbers. The clauses only measure, so seeing the result first sets no bar after the fact; the Disclosure row says what was seen.
- **Alternatives**:
  - A rerun from a clean commit with the questions fixed beforehand: the project's default for a record that only measures, rejected for its cost.
- **History**:
  - 2026-11-26 (after runs) Report the finished run, disclosed in the Hypothesis.

### D2 — Keep the upstream ModernBERT-base recipe unchanged

- **Decision**: The architecture, optimizer, peak learning rate 8e-4, batch size of 4,608 sequences and 30% training masking are ModernBERT's own. Only the vocabulary (32,000), the warmup (2 billion tokens) and the training length (66.8 billion tokens, four passes) change.
- **Why**: The recipe was tuned at this model size; changing it would confound the pilot with a tuning question.
- **History**:
  - 2026-11-23 (before runs) Upstream recipe with data, tokenizer and length swapped.

### D3 — Decay the learning rate to zero over the last tenth

- **Decision**: The learning rate warms up over 2 billion tokens, holds at its peak, and falls linearly to zero over the last 6.7 billion tokens.
- **Why**: Upstream trains at constant learning rate and decays in a separate, later training phase. A single run needs its own decay to give a finished model, and a constant phase keeps every earlier checkpoint usable as a starting point for a longer run.
- **History**:
  - 2026-11-23 (before runs) Warmup, constant, then decay over the last 10%.

## Reproduce

- **Prerequisites**:
  - **Data** the ModernSloBERT checkout on the training host, with `data/corpora/slm4ie-pretrain/bpe-32000/` and the run's model folder `models/modernbert-base_slm4ie-pretrain_bpe-32000/`
  - **Frozen** `tables/run-eval.csv`, `tables/run-train.csv` and `tables/run-system.csv`, exported from the run's local MLflow store; only the training host holds the store

```bash
cd ~/code/ModernSloBERT

# F1, F2, F4 — the pretraining run, 44 hours on GPUs 2 and 3; its resolved config is the record's configs/pretrain-modernbert-base.yaml (commit bb1b5cb)
uv run --no-sync scripts/train.py configs/pretrain-base.yaml --gpus 2,3

# F3 — export the final checkpoint to HuggingFace format (commit bb1b5cb)
uv run --no-sync scripts/export.py modernbert-base_slm4ie-pretrain_bpe-32000

# run tables for every finding, from the local MLflow store (commit 005ca9b)
uv run --no-sync scripts/report_training.py modernbert-base_slm4ie-pretrain_bpe-32000 --out-dir /tmp/pilot-export

# F1, F3 — the bootstrap of the final loss, on one GPU
CUDA_VISIBLE_DEVICES=2 .venv/bin/python ~/code/SLM4IE/experiments/programmes/slovene-encoders/2026-11-26-modernbert-pilot-slovenian/bootstrap_loss.py --model models/modernbert-base_slm4ie-pretrain_bpe-32000/hf --validation data/corpora/slm4ie-pretrain/bpe-32000/validation

# tables/ and figures/ for every finding
cd ~/code/SLM4IE
uv run --group analysis python experiments/programmes/slovene-encoders/2026-11-26-modernbert-pilot-slovenian/analysis.py data
uv run --group analysis python experiments/programmes/slovene-encoders/2026-11-26-modernbert-pilot-slovenian/analysis.py tables
uv run --group analysis python experiments/programmes/slovene-encoders/2026-11-26-modernbert-pilot-slovenian/analysis.py spikes
uv run --group analysis python experiments/programmes/slovene-encoders/2026-11-26-modernbert-pilot-slovenian/analysis.py figures
```
