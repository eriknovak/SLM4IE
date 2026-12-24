---
title: Entity vectors
kind: component
status: from-paper
summary: The prediction call can return, for each found span, the span vector and its type's vector that the model scored, for linking, clustering or search downstream.
variant_of:
part_of: information-extraction/gliner
couples_to: []
---

## Facts

- **Stage**: scoring — returned by the prediction call
- **Architectures**: any — on native PyTorch
- **Checkpoints**: any — the vectors are the model's own
- **Since**: v0.2.29 — span, type and relation vectors
- **Combines with**: nested spans, relation extraction, bi-encoder labels — a bi-encoder's cached type vectors live in the same space as its span vectors
- **Conflicts with**: ONNX export, streaming — exported runtimes raise an error and a stateful session returns none
- **Output**: float32 arrays — one per span, type or relation

## Sources

- **Release notes**: GLiNER v0.2.29, <https://github.com/urchade/GLiNER/releases/tag/v0.2.29>
- **Docs**: GLiNER usage, returning contextual vectors, <https://urchade.github.io/GLiNER/usage.html#returning-contextual-vectors>
- **Paper vs code**: no paper; this repository holds no GLiNER code yet, so no difference can be found
