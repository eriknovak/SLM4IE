---
title: How low do masked-token loss and error fall when ModernBERT-base is pretrained on the curated Slovene corpus, and does it train stably?
slug: modernbert-pilot-slovenian
short: ModernBERT pilot
category: validation
branch: exp/modernbert-pilot-slovenian
base_commit: cb2bf3b
status: concluded
kind: measured
ticket: "#70"
pr: https://github.com/eriknovak/SLM4IE/pull/71
mlflow: http://localhost:5000/#/experiments/2
builds_on: []
varies: [encoder-transformers/modernbert]
uses: [subword-tokenizers/byte-level-bpe]
tests: []
evidence:
  F1: {kind: direct, measured_on: encoder-transformers/modernbert}
  F4: {kind: direct, measured_on: encoder-transformers/modernbert}
types: [baseline]
concluded: 2026-11-26
---

# How low do masked-token loss and error fall when ModernBERT-base is pretrained on the curated Slovene corpus, and does it train stably?

How it was built and measured (rounds, design, datasets, methods, decisions,
reproduce) is in [DESIGN.md](DESIGN.md).

## Hypothesis

- **Question**: When ModernBERT-base is pretrained from scratch on the curated Slovene corpus with the official recipe, what validation loss and masked-token accuracy does it reach, and does training stay stable?
- **Disclosure**: earlier runs: the run this record reports finished on 2026-11-25 in the ModernSloBERT repository, before this record was written. Its validation loss (0.987) and masked-token accuracy (78.1%) were seen before the clauses below were set, so the clauses only report and set no bar.
- **Statement**: Pretrained for four passes over the corpus, ModernBERT-base keeps lowering its validation loss through the fourth pass at constant learning rate, by more than the noise of the validation set, with no loss spike or gradient blow-up.
- **Rationale**:
  - **The recipe is published and was tuned at this model size.** ModernBERT's authors trained the base model, 22 layers and about 150M parameters with their vocabulary, with the StableAdamW optimizer (AdamW with per-parameter update clipping), a peak learning rate of 8e-4 and 4,608 sequences per batch on English text and code, so the recipe should carry over with the data and tokenizer swapped.
  - **Four passes over the data still help.** Muennighoff et al. found that up to about four passes over the same data is almost as useful as new data, which sets the training length [@muennighoff2023scaling].
  - **The data can carry the measurement.** The training split holds 16.7 billion tokens and the validation split is scored every 500 batches, so the four passes, 14,591 batches, give about 30 evaluations.
- **Predictions**: Each clause reads the single training run on the validation split of the curated corpus, with 15% of tokens masked.
  - **Q1 · measured — How far masked-token loss and accuracy fall over four passes**: read on the learning-curve figure of validation loss and masked-token accuracy against tokens seen; reported as the final values after the learning-rate decay, and as the change in validation loss over the fourth pass at constant learning rate (50.1 to 60.1 billion tokens) beside a 95% bootstrap interval of the final loss over validation documents — a gain larger than that interval argues for a longer run in the full-scale pretraining experiment.
  - **Q2 · measured — Whether training stays stable**: read on the training-dynamics figure of learning rate, training loss and gradient norm against tokens seen, with the per-bin maxima beside the per-bin means; reported as the gradient norm's range from 12 billion tokens to the start of the decay at 60.1 billion, and the count of spikes over the whole run, a spike being a 10-batch gradient-norm reading above three times its 500-batch mean or a batch's training loss more than 0.5 above its 500-batch mean — a spike or a growing norm would mean the recipe needs changes before the comparison runs.
  - **Read beside the clauses, not as clauses**: throughput in tokens per second, GPU use and wall-clock hours; the masked-token loss of the exported HuggingFace model against the last training evaluation.

## Answer

- **Answer**: ModernBERT-base trains stably on the curated Slovene corpus with its published recipe, and was still improving after four passes. Nothing in the run sends the recipe back before the baselines and the architecture comparison use it ([F1], [F4]).
- **Limitations**:
  - One seed — the record reports one run made before it was written, so seed-to-seed spread is unknown ([D1])
  - Sequence-level interval — the bootstrap resamples sequences, not documents, so the noise band may be too narrow ([M3])
  - No comparison model — masked-token loss alone cannot say whether the model is competitive ([M2])

## Findings

### F1 — The model was still improving at the end of the fourth pass · key

- **Summary**: Validation loss fell from 1.053 to 1.038 over the fourth pass at constant learning rate, more than the noise of the validation set.
- **Key number**: 0.987 — validation loss after the learning-rate decay, at 15% masking
- **Runs**: 0e0b096cf1524a028905c8c2d1085f45
- **Result**: ![Validation loss from 45 billion tokens, each point with the bootstrap half-width of the final loss. Across the fourth pass at constant learning rate the loss falls by more than that band, and faster again once the learning rate decays.](figures/pilot-validation-loss-zoom-by-tokens.svg)
- **Reading**:
  - **Loss kept falling at constant learning rate, by less each stretch.** Over each of the last three stretches of 2,000 batches (9.4 billion tokens each) before the decay, loss fell by 0.038, then 0.022, then 0.016. The last stretch, 49.9 to 59.3 billion tokens, from 1.0533 to 1.0376, stands for the fourth pass the question names (50.1 to 60.1 billion); the gain sits in its first part, since the last two evaluations at constant learning rate were level. The final model reaches a masked-token accuracy of 78.1% ([whole curves](figures/pilot-validation-loss-by-tokens.svg)).
  - **[Q1] is answered: the fourth pass still lowered the loss beyond the noise band.** The fourth-pass drop of 0.016 exceeds the full width of the 95% bootstrap interval of the final loss, 0.011 ([M3]). The question names documents, but the interval resamples the 32,237 validation sequences rather than the 22,904 documents they come from, so the true noise may be somewhat larger. The interval, 0.9698 to 0.9804, is centred on the export's own score, which sits below the training log ([F3]), so only its width is used, as the noise of one evaluation of the whole split.
  - **A second seed could overturn it.** A rerun whose fourth-pass change falls inside its own interval, or a document-level bootstrap twice as wide, would leave the gain unproven.
- **Implication**: The full-scale pretraining experiment can expect gains from more than four passes or more data, though each extra pass returns less than the one before.
- **History**:
  - 2026-11-26 First result, run 0e0b096c, from tables exported at ModernSloBERT 005ca9b.

### F2 — The learning-rate decay gave three times the fourth pass's gain · supporting F1

- **Summary**: Lowering the learning rate to zero over the last 6.7 billion tokens took validation loss from 1.038 to 0.987.
- **Runs**: 0e0b096cf1524a028905c8c2d1085f45
- **Result**: [validation loss and accuracy by tokens seen](tables/pilot-validation-loss-by-tokens.csv)
- **Reading**:
  - **The decay lowered the loss faster than any stretch of the last two passes at constant rate.** In its 6.7 billion tokens the loss fell 0.050 and accuracy rose from 77.2% to 78.1%.
  - **It qualifies the still-improving model ([F1]).** Part of the final level comes from the decay, not from more data, so a comparison between models must give each run its own decay ([D3]).
  - **A run decayed earlier could overturn it.** If decaying at three passes reached the same loss, the fourth pass would add little.
- **History**:
  - 2026-11-26 First result, run 0e0b096c.

### F3 — The exported model scores a lower loss than the training log · minor

- **Summary**: The HuggingFace export scores 0.975 on the whole validation split, against 0.987 in the training log, outside the bootstrap interval.
- **Runs**: 0e0b096cf1524a028905c8c2d1085f45
- **Result**: [final loss with its bootstrap interval](tables/bootstrap-final-loss.csv)
- **Reading**: The training run scored in 16-bit precision with ModernBERT's own masking code, the export check in 32-bit precision with the HuggingFace masking code, which may differ in which tokens can be masked; the gap is most likely in that scoring, not the model, so only the width of the export's interval, never its level, is set beside logged values.
- **History**:
  - 2026-11-26 First result, the bootstrap over the export of run 0e0b096c.

### F4 — Training stayed stable after warmup · key

- **Summary**: No 500-batch window held a gradient spike, and from 12 billion tokens the mean gradient norm stayed between 0.25 and 0.29.
- **Key number**: 0 — gradient spikes over the run's 14,591 batches, more than full batches would need, because batches grow from 96 to 4,608 sequences over the first 2 billion tokens
- **Runs**: 0e0b096cf1524a028905c8c2d1085f45
- **Result**: ![Training loss and gradient norm per 500 batches, mean and maximum, with the spike threshold of three times the mean dashed. The maximum stays far under the threshold after warmup; the loss panel leaves out the first 4 billion tokens.](figures/pilot-training-dynamics-by-tokens.svg)
- **Reading**:
  - **The largest gradient reading stayed far under the spike threshold.** From 12 billion tokens, once the norm had settled after warmup, its window means stayed between 0.25 and 0.29. After 5 billion tokens no reading exceeded 1.35 times its window's mean, against a threshold of 3, though the ratio crept up from 1.21 to 1.35 between 54.6 and 59.3 billion tokens. The loss rule flags two windows, the first 1,000 batches, where the loss falls from 10.5, a descent rather than a spike; the third window still sat 0.29 above its mean, and from 7 billion tokens no batch exceeded its window's mean by more than 0.11.
  - **[Q2] is answered: the run shows no instability.** The clause is diagnostic, so it only rules out a broken recipe and decides nothing alone. The figure leaves out a learning-rate panel, since a 500-batch mean misplaces the end of warmup; the shaded band marks the decay instead. A resumed run repeats the batches since its last checkpoint and logs them twice, and the export averages such duplicates, which could hide a spike; this run had one launch and never resumed. Throughput averaged 423k tokens per second, with both GPUs 99% busy ([system table](tables/run-system.csv)).
  - **Per-batch gradient readings could overturn it.** The norm was logged every 10 batches, so a spike between two readings would be missed.
- **Implication**: The recipe needs no change before the encoder baselines and the architecture comparison use it.
- **History**:
  - 2026-11-26 First result, run 0e0b096c.
