---
title: Training losses
kind: component
status: from-paper
summary: GLiNER training picks one loss over span-type scores from binary cross-entropy, focal, span-level Dice, cross-entropy over types and a calibrated cross-entropy.
variant_of:
part_of: information-extraction/gliner
couples_to: [{entry: gliner-features/confidence-calibration, as: loss term}]
---

## Facts

- **Stage**: training — one setting of the training call
- **Architectures**: any trainable GLiNER model — the loss acts on span-type scores
- **Checkpoints**: not applicable — chosen when training a new model
- **Since**: before v0.2.26 for cross-entropy and focal — Dice v0.2.29, cross-entropy over types and calibrated v0.2.30
- **Combines with**: calibration, nested spans — the calibrated loss feeds calibration; multi-label decoding relies on independent type scores
- **Conflicts with**: none — each run uses exactly one loss
- **Options**: binary cross-entropy, focal, Dice, cross-entropy, calibrated cross-entropy — five values

## Sources

- **Release notes**: GLiNER v0.2.29 and v0.2.30, <https://github.com/urchade/GLiNER/releases> — Dice loss, cross-entropy and calibrated loss
- **Docs**: GLiNER training guide, <https://urchade.github.io/GLiNER/training.html> — the loss settings
- **Paper vs code**: no paper on the losses; this repository holds no GLiNER code yet, so no difference can be found
