---
title: Bi-encoder with cached labels
kind: component
status: from-paper
summary: Labels and text go through separate encoders, so label vectors are computed once and cached, and a call can match spans against thousands of types.
variant_of:
part_of: information-extraction/gliner
couples_to: []
---

## Facts

- **Stage**: architecture — chosen before training
- **Architectures**: bi-encoder span, bi-encoder token — two architectures
- **Checkpoints**: knowledgator/gliner-bi-small-v1.0 and gliner-bi-base-v2.0 — English; base uses Ettin-150m and BGE
- **Since**: before v0.2.26 — the paper is from February 2026
- **Combines with**: entity vectors, export — cached label vectors share the space of span vectors, and bi-encoders export to ONNX
- **Conflicts with**: label context — label vectors never read the text, which the uni-encoder relies on
- **Label scale**: thousands — the cache removes the per-call cost of labels

## Sources

- **Paper**: The Million-Label NER: Breaking Scale Barriers with GLiNER bi-encoder, Stepanov et al., 2026, arXiv:2602.18487 — the architecture and throughput claim
- **Model card**: knowledgator/gliner-bi-base-v2.0, <https://huggingface.co/knowledgator/gliner-bi-base-v2.0> — encoders and label caching calls
- **Docs**: GLiNER architectures, <https://urchade.github.io/GLiNER/architectures.html> — the bi-encoder designs
- **Paper vs code**: this repository holds no GLiNER code yet, so no difference can be found
