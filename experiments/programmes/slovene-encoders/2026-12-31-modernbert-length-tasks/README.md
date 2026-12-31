---
title: Does longer ModernBERT pretraining improve Slovene grammar after entity recognition gains diminish?
slug: modernbert-length-tasks
short: Duration across tasks
category: methods
branch: exp/modernbert-length-tasks
base_commit: f1d43f6
status: draft
kind:
ticket: "#107"
pr:
mlflow:
builds_on: [modernbert-corpus-length-slovenian]
varies: [pretraining-recipes/over-training-small-models]
uses: [encoder-transformers/modernbert, pretraining-recipes/pretrain-then-finetune, subword-tokenizers/byte-level-bpe]
tests: []
evidence: {}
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
