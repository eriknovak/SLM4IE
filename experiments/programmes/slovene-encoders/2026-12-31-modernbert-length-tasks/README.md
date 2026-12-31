---
title: Does longer ModernBERT pretraining improve Slovene grammar after entity recognition gains diminish?
slug: modernbert-length-tasks
short: Duration across tasks
category: methods
branch: exp/modernbert-length-tasks
base_commit: f1d43f6
status: running
kind:
ticket: "#107"
pr:
mlflow: http://localhost:5555/#/experiments/23
builds_on: [modernbert-corpus-length-slovenian]
varies: [pretraining-recipes/over-training-small-models]
uses: [encoder-transformers/modernbert, pretraining-recipes/pretrain-then-finetune, subword-tokenizers/byte-level-bpe]
tests: []
evidence:
  F1: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F2: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F3: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F4: {kind: downstream, measured_on: encoder-transformers/modernbert}
types: [ablation]
concluded:
---

# Does longer ModernBERT pretraining improve Slovene grammar after entity recognition gains diminish?

The [design](DESIGN.md) describes the checkpoints, splits and scoring.

## Hypothesis

- **Question**: Does longer ModernBERT pretraining improve Slovene grammar after entity recognition gains diminish?
- **Builds on**:
  - `modernbert-corpus-length-slovenian`: masked-token loss kept falling while pooled entity scores stayed similar. Direct tagging and dependency parsing remained untested.
- **Disclosure**: numbers seen: earlier pooled GLiNER results and masked-token losses for the same checkpoints.
- **Statement**: Extending pretraining from four to six passes improves tagging and parsing while exact entity gains shrink.
- **Rationale**:
  - **The training objective still improved.** Lower masked-token loss may reflect grammatical distinctions that entity boundaries rarely require.
  - **The splits support paired comparisons.** The [scoping table](tables/scoping-splits.csv) counts documents for resampling. Three matched seeds per task expose fine-tuning variability.
- **Predictions**: Compare all pairs on the same documents. Report paired 95% intervals across documents, then across documents and seeds jointly.
  - **C1 · measured — How exact entity F1 changes with training duration**: measures recognition and transfer ([D2]; measured by [M2]).
    - read on SUK and Janes-Tag separately
    - reported as exact and relaxed typed span F1 differences with paired intervals
  - **C2 · measured — How tagging accuracy changes with training duration**: measures grammatical categories ([D2]; measured by [M2]).
    - read on Slovenian-SSJ
    - reported as word accuracy differences with paired intervals and per-tag scores
  - **C3 · measured — How attachment changes with training duration**: measures grammatical relationships ([D2]; measured by [M2]).
    - read on Slovenian-SSJ
    - reported as labeled and unlabeled attachment differences with paired intervals
  - **Q1 · measured — Which measured duration covers every task within one paired standard error**: guides the pretraining schedule ([D3]; measured by [M3]).
    - read on validation scores averaged across matched seeds
    - reported as the shortest common choice or separate choices, with sensitivity to resampling seeds
  - **Read beside the clauses, not as clauses**: training curves, checkpoint identity, representable boundaries and runtime estimates.

## Answer

- **Answer**: open
- **Limitations**:
  - Shared trajectory — The checkpoints share early training [D1]. The duration choice [Q1] cannot generalize across pretraining seeds or tokenizers.
  - Selection — Validation chooses epochs and duration [D3]. The validation comparison [Q1] can overstate gains.

## Findings

### F1 — Entity transfer peaks before the longest schedule · key

- **Summary**: From four to six passes, exact entity F1 changed from 94.90 to 94.65 on SUK. Janes-Tag fell from 24.97 to 21.02.
- **Runs**: `b273b4393f5d46198d3aa735261b2478`, `eada366022704d3c87d30242760f759e`, `86e9d9771a3b4955b8c4850a94209f37`, `ce9029779044428e9e6e3669198dc25e`, `ec7af267f29044cd9a35ea7ac5de69cf`, `dc0bb44a6bb7420fba46497cac6e0434`, `f44a7804bc384a43b3283f24b77dbc97`, `7994c49ceaef433798b24d41a7c330a6`, `574e1f8eb6a94211b061b1e36c0a64da`
- **Result**: [Paired score differences in points with document and joint 95% intervals](tables/difference-by-duration.csv)
- **Reading**:
  - **The two datasets differ.** [C1] is answered. Resampling documents and matched seeds gives −0.94 to +0.44 points on SUK and −7.62 to −0.77 on Janes-Tag.
  - **Relaxing the boundaries preserves the pattern.** Relaxed F1 changed from 95.42 to 95.16 on SUK and from 26.43 to 21.89 on Janes-Tag.
  - **The decline in gains depends on the dataset.** The [change in gain per pass](tables/gain-change-by-task.csv) includes zero on SUK after resampling seeds. It stays negative on Janes-Tag.
  - **More seeds could change the transfer ranking.** The [seed comparisons](tables/seed-control-by-duration.csv) span 6.45 points at four passes on Janes-Tag.
- **History**:
  - 2026-12-31 Compared all three durations using [scores for each fit](tables/score-by-run.csv).

### F2 — Longer training shows no clear tagging gain · key

- **Summary**: Slovenian-SSJ test accuracy changed from 99.11% at four passes to 99.06% at six.
- **Runs**: `390477a300944f15943f37ad38e80a1d`, `9f92fcfd8d6a4b09a86dbc19a11fac30`, `af8f5426ee4d4c47a0fb52c316e81383`, `4da4b3c1aa0f46e68573a1a26d848882`, `a0ed5c5c39444efd98c17e194c8ca519`, `71d38aa976d54aa195e90e1b456536d7`, `5e99931a98064527a8515684d801708a`, `04be0f99367c49f8931a6ca085591362`, `fe5f7e0b70b74ebe971ec15b78243a23`
- **Result**: [Word accuracy and per-tag scores with document coverage and uncertainty](tables/score-by-duration.csv)
- **Reading**:
  - **The direction remains uncertain.** [C2] is answered. The [paired difference](tables/difference-by-duration.csv) spans −0.15 to +0.05 percentage points when resampling documents and seeds.
  - **Some tags have little coverage.** Only one test document contains interjections. Other documents could change the per-tag ranking.
- **History**:
  - 2026-12-31 Measured all syntactic words, including punctuation.

### F3 — Longer training shows no clear attachment gain · key

- **Summary**: Labeled attachment fell from 94.31% at four passes to 94.17% at six across the Slovenian-SSJ test documents.
- **Runs**: `22f3430c9de6402d848a7df84d632d48`, `def39b8ed7db40338883ca71e30a7831`, `a1c73a05ea1344b79c481daef1e7df5f`, `7de31511003a4417843015dbe774be9f`, `42ab56a658174564b78067b176929d62`, `29b485dac18f414b8499e9e808bab264`, `839f2ce05ef1491a9824fdeef0608878`, `16e55e043f104a47a52b5b3a3a2399a6`, `7006bdb5a3fd4825b089ed7562e45165`
- **Result**: [Labeled and unlabeled attachment differences by duration and seed](tables/difference-by-duration.csv)
- **Reading**:
  - **Every seed lost labeled accuracy.** [C3] is answered. The joint 95% interval still spans −0.46 to +0.12 percentage points. Other documents could reverse the difference.
  - **Ignoring relation labels gives a similar result.** [Unlabeled attachment](tables/score-by-duration.csv) changed from 95.68% to 95.59%. Its joint interval for the difference includes zero.
- **History**:
  - 2026-12-31 Scored each predicted tree against the same base relations.

### F4 — The shortest schedule leads every validation task · key

- **Summary**: Both estimates of uncertainty selected the shortest checkpoint, trained on about 66.84 billion tokens.
- **Runs**: `b273b4393f5d46198d3aa735261b2478`, `eada366022704d3c87d30242760f759e`, `86e9d9771a3b4955b8c4850a94209f37`, `ce9029779044428e9e6e3669198dc25e`, `ec7af267f29044cd9a35ea7ac5de69cf`, `dc0bb44a6bb7420fba46497cac6e0434`, `f44a7804bc384a43b3283f24b77dbc97`, `7994c49ceaef433798b24d41a7c330a6`, `574e1f8eb6a94211b061b1e36c0a64da`, `390477a300944f15943f37ad38e80a1d`, `9f92fcfd8d6a4b09a86dbc19a11fac30`, `af8f5426ee4d4c47a0fb52c316e81383`, `4da4b3c1aa0f46e68573a1a26d848882`, `a0ed5c5c39444efd98c17e194c8ca519`, `71d38aa976d54aa195e90e1b456536d7`, `5e99931a98064527a8515684d801708a`, `04be0f99367c49f8931a6ca085591362`, `fe5f7e0b70b74ebe971ec15b78243a23`, `22f3430c9de6402d848a7df84d632d48`, `def39b8ed7db40338883ca71e30a7831`, `a1c73a05ea1344b79c481daef1e7df5f`, `7de31511003a4417843015dbe774be9f`, `42ab56a658174564b78067b176929d62`, `29b485dac18f414b8499e9e808bab264`, `839f2ce05ef1491a9824fdeef0608878`, `16e55e043f104a47a52b5b3a3a2399a6`, `7006bdb5a3fd4825b089ed7562e45165`
- **Result**: [Shortest duration by task and across tasks under both resampling methods](tables/recommendation-by-task.csv)
- **Reading**:
  - **The validation choices agree.** [Q1] is answered. The [one standard error rule](tables/retention-by-duration.csv) retains every duration for entities. Only the shortest qualifies for tagging and parsing.
  - **The rule excludes transfer.** The shortest checkpoint leads on validation before applying any tolerance. A separate transfer objective could change the choice.
- **Implication**: Prefer about 2.36 passes for these tasks on this trajectory. Three passes remain unmeasured.
- **History**:
  - 2026-12-31 Reproduced the validation decision after scoring the held-out documents.
