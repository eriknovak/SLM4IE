---
title: Prompt compression
kind: component
status: from-paper
summary: For a fixed label set, the label vectors are averaged once over sample texts and stored, so later calls skip writing the labels into the prompt.
variant_of:
part_of: information-extraction/gliner
couples_to: [{entry: gliner-features/label-descriptions, as: excluded}]
---

## Facts

- **Stage**: deployment — after training, for a fixed label set
- **Architectures**: uni-encoder span, token, relation — no bi-encoder or streaming support stated
- **Checkpoints**: any uni-encoder — the matrix is built from the user's own model
- **Since**: v0.2.27 — with an optional self-distillation step
- **Combines with**: export — a compressed model still exports
- **Conflicts with**: label descriptions, zero-shot use — the stored vectors are fixed per name and cannot take new labels or descriptions
- **Sample texts**: needed — the averages come from a forward pass over them

## Sources

- **Release notes**: GLiNER v0.2.27, <https://github.com/urchade/GLiNER/releases/tag/v0.2.27>
- **Docs**: GLiNER usage, prompt compression, <https://urchade.github.io/GLiNER/usage.html#prompt-compression-precomputed-prompt-embeddings>
- **Paper vs code**: no paper; this repository holds no GLiNER code yet, so no difference can be found
