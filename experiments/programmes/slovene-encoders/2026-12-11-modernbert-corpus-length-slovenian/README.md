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

How it was built and measured (rounds, design, datasets, methods, decisions,
reproduce) is in [DESIGN.md](DESIGN.md).

## Hypothesis

- **Question**: When ModernBERT-base is pretrained for six passes over the rebuilt Slovene corpus, does it make a better zero-shot GLiNER backbone than the pilot model, and does it beat the same run stopped at four passes?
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
  - **C3 — the pilot-length branch against the pilot on strict span F1**: better if the interval of the difference lies above +Δ; worse if it lies below −Δ, Δ = 1.5 points, the margin set from the measured interval width — equivalent inside ±Δ, undecided when it straddles; it says how much of any gain comes from the corpus alone, at the pilot's training length ([D2], [D3], [D6]; measured by [M4]).
  - **Q1 · measured — How masked-token loss falls with tokens on each corpus**: read on a figure of validation loss on the new validation split against tokens seen, the constant-rate curve with the three decayed checkpoints and the pilot marked; reported as each decayed checkpoint's and the pilot's loss, all scored through the exported model, with a 95% bootstrap interval over validation documents, overall and per source for sources with at least 100 validation documents; the curve itself comes from the training log ([D4]; measured by [M3]).
  - **Q2 · measured — Whether the longer run stays stable**: read on the training-dynamics figure of training loss and gradient norm against tokens seen, per-bin maxima beside means; reported as the count of spikes by the pilot's rule over the main run and each branch, batches logged twice after a resume counted once, and the gradient norm's range after warmup ([D1]; measured by [M5]).
  - **Read beside the clauses, not as clauses**: the four-pass branch against the pilot; every checkpoint's strict span F1 per test set, and at the fixed threshold of 0.5; the pilot's score here beside its 72.9 points in modernbert-gliner-slovenian, and SloBERTa's 73.1 there; the pilot's and the new model's masked-token loss on the old validation split; tokens per word of the tokenizer on each source of the new corpus; the count of pilot training documents in the new validation split, expected 0; the count of test documents that share a run of 32 tokens, about 12 words, with the old and with the new training split; throughput, GPU use and wall-clock hours.
