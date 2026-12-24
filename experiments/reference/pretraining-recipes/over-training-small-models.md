---
title: Over-training small models
kind: benchmark
status: draft
summary: Trains a small model on far more tokens than the compute-optimal rule gives, because a model is run many more times than it is trained and a smaller one is cheaper to run.
variant_of: pretraining-recipes/compute-optimal-training
---

## Facts

<One `- **Label**: value` row per label in the topic's `compare` list, then any others.>

## Sources

- **Paper**: LLaMA: Open and Efficient Foundation Language Models, Touvron et al., 2023, arXiv:2302.13971
- **Paper**: The Llama 3 Herd of Models, Llama Team, Meta, 2024, arXiv:2407.21783

## Algorithm
