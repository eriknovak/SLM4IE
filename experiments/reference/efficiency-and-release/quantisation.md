---
title: Post-training quantisation
kind: algorithm
status: draft
summary: Stores the trained weights in 8 or 4 bits instead of 16, with per-block scales and a correction for the rounding error, so the model fits smaller hardware with little loss.
---

## Facts

<One `- **Label**: value` row per label in the topic's `compare` list, then any others.>

## Sources

- **Paper**: LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale, Dettmers et al., 2022, arXiv:2208.07339
- **Paper**: GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers, Frantar et al., 2022, arXiv:2210.17323

## Algorithm
