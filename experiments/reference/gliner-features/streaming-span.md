---
title: Streaming span model
kind: component
status: from-paper
summary: A GLiNER head on a causal decoder LLM that caches its state, so text can arrive in chunks and recent span scores are revised as more context comes in.
variant_of:
part_of: information-extraction/gliner
couples_to: [{entry: model-families/decoder-only, as: backbone}]
---

## Facts

- **Stage**: architecture — chosen before training; it fixes the backbone family
- **Architectures**: streaming span only — a causal decoder with a key-value cache
- **Checkpoints**: knowledgator/gliner-stream-pii-v1.0 — personal-data labels, Qwen3-0.6B, tagged multilingual
- **Since**: v0.2.28 — the card requires gliner 0.2.28 or later
- **Combines with**: nested spans, label descriptions — both pass through its inference call
- **Conflicts with**: ONNX export, entity vectors, calibration head — it runs only in PyTorch, returns no vectors in a stateful session, and skips the learned head
- **Training data**: ordinary span data — the same examples the encoder models train on

## Sources

- **Release notes**: GLiNER v0.2.28, <https://github.com/urchade/GLiNER/releases/tag/v0.2.28> — streaming inference
- **Docs**: GLiNER architectures, <https://urchade.github.io/GLiNER/architectures.html> — the streaming span design
- **Model card**: knowledgator/gliner-stream-pii-v1.0, <https://huggingface.co/knowledgator/gliner-stream-pii-v1.0> — backbone, languages, limits
- **Paper**: Qwen3 Technical Report, Qwen Team, 2025, arXiv:2505.09388 — the backbone
- **Paper vs code**: no paper on the architecture; this repository holds no GLiNER code yet, so no difference can be found
