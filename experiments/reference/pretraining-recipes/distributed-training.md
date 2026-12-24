---
title: Data, tensor and pipeline parallelism
kind: algorithm
status: draft
summary: Splits a training run across several GPUs by copying the model, by cutting its matrices, or by assigning layers to devices, and shards the optimiser state so no device holds all of it.
---

## Facts

<One `- **Label**: value` row per label in the topic's `compare` list, then any others.>

## Sources

- **Paper**: Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism, Shoeybi et al., 2019, arXiv:1909.08053
- **Paper**: ZeRO: Memory Optimizations Toward Training Trillion Parameter Models, Rajbhandari et al., 2019, arXiv:1910.02054

## Algorithm
