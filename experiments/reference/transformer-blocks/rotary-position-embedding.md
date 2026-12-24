---
title: Rotary position embedding
kind: component
status: draft
summary: Tells the model where a token is by rotating its query and key vectors by an angle that grows with position, so attention depends on distance rather than on place.
couples_to: [encoder-transformers/modernbert, pretraining-recipes/context-length-extension]
---

## Facts

<One `- **Label**: value` row per label in the topic's `compare` list, then any others.>

## Sources

- **Paper**: RoFormer: Enhanced Transformer with Rotary Position Embedding, Su et al., 2021, arXiv:2104.09864

## Algorithm
