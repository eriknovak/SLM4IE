---
title: Confidence calibration
kind: component
status: from-paper
summary: Fits a temperature and a bias, or a small learned head, on held-out data with the encoder frozen, so that a span's score reads as the chance it is correct.
variant_of:
part_of: information-extraction/gliner
couples_to: []
---

## Facts

- **Stage**: after training — fitted on held-out data with the encoder frozen; a loss term also exists for training
- **Architectures**: any — works on every GLiNER architecture under native PyTorch
- **Checkpoints**: none calibrated — every model must be fitted on its own held-out data
- **Since**: v0.2.30 — temperature, bias and learned head arrived together
- **Combines with**: label descriptions, nested spans, training losses — the calibrated loss term is one of the new training losses
- **Conflicts with**: ONNX export, streaming — the learned head is not applied in ONNX or OpenVINO runtimes or in streaming models
- **Fitting data**: a held-out split with gold spans — the Slovene NER validation splits already exist in the task data

## Sources

- **Release notes**: GLiNER v0.2.30, <https://github.com/urchade/GLiNER/releases/tag/v0.2.30> — temperature and bias calibration, learned head, calibrated loss
- **Docs**: GLiNER training guide, <https://urchade.github.io/GLiNER/training.html> — the calibrated loss and its weight
- **Paper vs code**: no paper; this repository holds no GLiNER code yet, so no difference can be found
