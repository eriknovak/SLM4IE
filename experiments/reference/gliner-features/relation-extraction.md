---
title: Joint relation extraction
kind: component
status: from-paper
summary: One forward pass returns entities and the typed relations between them, scoring each pair of found entities against each relation type named at the call.
variant_of:
part_of: information-extraction/gliner
couples_to: []
---

## Facts

- **Stage**: architecture — chosen before training; the model must be trained with relations
- **Architectures**: span relation, token relation — two architectures
- **Checkpoints**: knowledgator/gliner-relex-large-v0.5 and v1.0 — 0.5B, Apache-2.0, languages unstated
- **Since**: before v0.2.26 — improved in v0.2.26
- **Combines with**: label descriptions, entity vectors, export — v1.0 takes descriptions, and relation models export to ONNX
- **Conflicts with**: none known — prompt compression also covers relation labels
- **Training data**: spans plus head-tail pairs — pairs index into the example's entity list

## Sources

- **Release notes**: GLiNER v0.2.26, <https://github.com/urchade/GLiNER/releases/tag/v0.2.26> — relation model improvements
- **Model card**: knowledgator/gliner-relex-large-v1.0, <https://huggingface.co/knowledgator/gliner-relex-large-v1.0> — inference call, thresholds, output format
- **Docs**: GLiNER training guide, <https://urchade.github.io/GLiNER/training.html> — relation training data
- **Paper vs code**: no paper is cited on the card; this repository holds no GLiNER code yet, so no difference can be found
