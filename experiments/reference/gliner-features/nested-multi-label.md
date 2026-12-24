---
title: Nested and multi-label spans
kind: component
status: from-paper
summary: Two switches at inference let spans overlap or nest, and let one span carry several types, in place of the default greedy decoding that keeps only non-overlapping spans with one type each.
variant_of:
part_of: information-extraction/gliner
couples_to: []
---

## Facts

- **Stage**: scoring — two switches on the prediction call
- **Architectures**: any — the decoding runs after scoring on every architecture
- **Checkpoints**: any — no special training is needed to decode this way
- **Since**: before v0.2.26 — part of the prediction call from early releases
- **Combines with**: label descriptions, calibration — calibrated scores make one threshold mean the same across types
- **Conflicts with**: none known — streaming and export keep both switches
- **Default**: flat, one type — the setting the benchmark scores use

## Sources

- **Docs**: GLiNER usage, multi-label classification, <https://urchade.github.io/GLiNER/usage.html#multi-label-classification>
- **Paper vs code**: no paper on the switches; this repository holds no GLiNER code yet, so no difference can be found
