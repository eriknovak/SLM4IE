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
evidence:
  F1: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F2: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F3: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F4: {kind: direct}
  F5: {kind: direct}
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

## Answer

- **Answer**: open

## Findings

### F1 — Longer pretraining gives no clear advantage over the pilot · key

- **Summary**: The six-pass model scored 72.53 against the pilot’s 73.12 on pooled test strict span F1.
- **Runs**: `84cea919ed32497b956b51a3c1e27064`, `6a6bbe472ca244faa8af6cd9f3ecd5d4`, `f8c0b0885df446598c865080904322aa`, `a5c85ebde32745d68967598bfdfbcc90`, `d7c17e099a7f4b4387c286ab498957bc`, `4a70b878734647a4984e9381e3ff0a8f`, `20c550596b9c4a3088887fd5eddd2a66`, `7582e3e5d582453794210c68a332f465`, `7b27e982e73145aebd1d5343a12b3268`, `8d0f1df4a217458e8aa4128bfad8a7b0`
- **Result**: [Mean strict span F1 in points and paired differences with 95% intervals](tables/train-backbone-f1-by-variant.csv)
- **Reading**:
  - **The pilot scored higher on both test sets.** A correct prediction matched the entity’s boundaries and label. Each seed used the threshold that maximised validation F1 ([D7]).
  - **The comparison with the pilot [C1] is undecided.** The interval for six passes minus pilot spans −1.84 to +0.67 points. It excludes a meaningful gain but allows a loss beyond the [calibrated margin](tables/train-backbone-calibration-margin-by-comparison.csv).
  - **An interval wholly inside the margin would establish equivalence.** Resampling documents and downstream seeds leaves uncertainty across independent pretraining runs unmeasured. [Shared test passages](tables/test-documents-in-train-by-corpus.csv) also occur more often in the rebuilt corpus.
- **History**:
  - 2026-12-30 First comparison from the [seeded predictions](tables/train-backbone-f1-by-run.csv).

### F2 — Extra passes leave entity recognition within the equivalence margin · key

- **Summary**: Pooled strict span F1 rose from 72.38 after four passes to 72.53 after six.
- **Runs**: `aa2a1e73f40d4bfeb727af570d915421`, `023a089ef2804e998f84cf45376fda75`, `101e2c712f2643ee9e35f6b2802511cc`, `a1d4ba2bf4ea479da7f52d867535aabf`, `eceb24f11b784794a1b39c06acc1a02c`, `4a70b878734647a4984e9381e3ff0a8f`, `20c550596b9c4a3088887fd5eddd2a66`, `7582e3e5d582453794210c68a332f465`, `7b27e982e73145aebd1d5343a12b3268`, `8d0f1df4a217458e8aa4128bfad8a7b0`
- **Result**: [Test scores by checkpoint and differences from four passes and the pilot](tables/train-backbone-f1-by-variant.csv)
- **Reading**:
  - **The two test sets moved in opposite directions.** Six passes raised the score on SUK and lowered it on ssj500k.
  - **Four and six passes are equivalent on the pooled comparison [C2].** The interval from −0.90 to +1.18 points stays inside the margin set before training ([D6]).
  - **An interval crossing either margin would change that reading.** Both checkpoints share early training and differ in when the learning rate decays ([D2]).
- **Implication**: These test results give no reason to extend this training schedule beyond four passes for entity recognition.
- **History**:
  - 2026-12-30 First comparison of the two training lengths.

### F3 — The rebuilt corpus matches the pilot at equal token cost · key

- **Summary**: At the pilot’s training length, the rebuilt corpus scored 73.02 against 73.12 on pooled strict span F1.
- **Runs**: `84cea919ed32497b956b51a3c1e27064`, `6a6bbe472ca244faa8af6cd9f3ecd5d4`, `f8c0b0885df446598c865080904322aa`, `a5c85ebde32745d68967598bfdfbcc90`, `d7c17e099a7f4b4387c286ab498957bc`, `a571e10d33a14410ad67ec07d46fdfae`, `9ae9534b4dd34e6c9a7ffc514b48b960`, `3529aed07f8f46deba6aaf1d1967a684`, `cfc4b968959447a79e0103358f20e4f5`, `67292cc2e2ff4e0ea4efdac86e423cb6`
- **Result**: [Strict span F1 at validation-selected and fixed thresholds by checkpoint](tables/train-backbone-f1-by-variant.csv)
- **Reading**:
  - **The threshold matters.** At the common fixed threshold, the rebuilt model scored 72.60 against the pilot’s 70.12. Choosing thresholds on validation narrowed that gap ([D7]).
  - **The matched-length models are equivalent on [C3].** The entire paired interval fits inside the margin. Equal token counts still allow different amounts of document repetition.
  - **A difference outside the margin under the registered threshold rule would change this reading.** The fixed threshold answers a different question.
- **History**:
  - 2026-12-30 First comparison at matched training length.

### F4 — Masked-token loss keeps falling after extraction scores level off · key

- **Summary**: Masked-token loss fell from 0.8800 to 0.8580 nats between four and six passes.
- **Runs**: `0e0b096cf1524a028905c8c2d1085f45`, `e338cf2ef6804ab2b4e44e570c3dfdd6`, `3bde0847517e4a8a99f4f8040eaab32d`, `4672e445cbbf4b1fa2f56d6fef1a791f`
- **Result**: ![The line shows logged validation loss at constant learning rate. The square marks the pilot. Circles show the rebuilt models at pilot length, four passes and six passes. The matched-length points shift slightly apart horizontally for visibility. Bars show 95% intervals from resampling whole validation documents.](figures/validation-loss-by-tokens.svg)
- **Reading**:
  - **Loss fell on every eligible source.** The [source intervals](tables/validation-loss-by-source.csv) cover sources with at least 100 validation documents. The [pooled estimates](tables/validation-loss-by-tokens.csv) include smaller sources too.
  - **The loss question [Q1] is answered.** The exported models predict masked tokens on the same documents. The pilot supplies one endpoint. Its training split shares [no document identifiers](tables/validation-documents-in-pilot-train-by-source.csv) with this validation split.
  - **The source trend would fail if any eligible source reversed direction.** Separate checkpoint intervals do not test a paired difference. Lower loss coincided with equivalent pooled extraction scores ([F2]).
- **History**:
  - 2026-12-30 Scored the four exports with identical masking settings.

### F5 — An isolated gradient spike leaves no sustained rise · key

- **Summary**: The main run showed one gradient spike in complete windows. Neither shorter branch showed one.
- **Runs**: `e338cf2ef6804ab2b4e44e570c3dfdd6`, `3bde0847517e4a8a99f4f8040eaab32d`, `4672e445cbbf4b1fa2f56d6fef1a791f`
- **Result**: ![Solid lines show means and dashed lines show maxima in complete windows after warmup. Short, Four and Six denote pilot length, four passes and six passes on the rebuilt corpus. The diamond marks a gradient maximum above three times its window mean. One loss spike occurred during warmup, outside the plot.](figures/training-dynamics-by-tokens.svg)
- **Reading**:
  - **The gradient norm reached 1.447 before the next window’s mean returned to 0.174.** The [window measurements](tables/training-dynamics-by-tokens.csv) show no corresponding loss spike. Repeated batches contribute only their latest readings.
  - **The full stability question [Q2] is unanswered.** The [observed ranges and spike counts](tables/training-stability-by-variant.csv) omit missing readings. Three early windows are incomplete, so the counts are lower bounds.
  - **Complete batch logs could settle the count.** The observed spike alone gives no evidence of sustained divergence.
- **History**:
  - 2026-12-30 First reading after removing repeated batches from resumed runs.
