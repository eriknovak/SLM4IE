---
title: Context-length extension
kind: algorithm
status: draft
summary: Stretches a model trained on short texts to longer ones by rescaling the rotary position frequencies and training briefly at the new length.
couples_to: [transformer-blocks/rotary-position-embedding, encoder-transformers/modernbert]
---

## Facts

<One `- **Label**: value` row per label in the topic's `compare` list, then any others.>

## Sources

- **Paper**: YaRN: Efficient Context Window Extension of Large Language Models, Peng et al., 2023, arXiv:2309.00071
- **Paper**: Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context, Gemini Team, Google, 2024, arXiv:2403.05530

## Algorithm
