---
title: Export and quantization
kind: component
status: from-paper
summary: A trained GLiNER model is exported to ONNX or OpenVINO, or loaded in int8, fp16 or fp8 precision, so it runs faster and in less memory without retraining.
variant_of:
part_of: information-extraction/gliner
couples_to: [{entry: efficiency-and-release/quantisation, as: method}, {entry: gliner-features/confidence-calibration, as: excluded}, {entry: gliner-features/entity-vectors, as: excluded}]
---

## Facts

- **Stage**: deployment — applied to a trained model
- **Architectures**: uni-encoder, bi-encoder, relation — decoder and streaming models need PyTorch
- **Checkpoints**: any exportable model — the export runs on the user's own checkpoint
- **Since**: before v0.2.26 for ONNX — quantization on load v0.2.27, OpenVINO v0.2.29, fp8 v0.2.30
- **Combines with**: prompt compression, bi-encoder labels — both cut work per call before export does
- **Conflicts with**: calibration head, entity vectors, streaming — the head is skipped, vectors raise an error, and streaming models cannot be exported
- **Needs training**: no — post-training only

## Sources

- **Release notes**: GLiNER releases v0.2.27 to v0.2.30, <https://github.com/urchade/GLiNER/releases> — quantization, OpenVINO, fp8
- **Docs**: GLiNER ONNX conversion, <https://urchade.github.io/GLiNER/convert_to_onnx.html> — export calls and supported architectures
- **Paper vs code**: no paper; this repository holds no GLiNER code yet, so no difference can be found
