---
title: RMSNorm and pre-normalisation
kind: component
status: draft
summary: Normalises each token's vector by its root mean square and does so before each part of the block rather than after, so deep models train without a warm-up.
couples_to: [encoder-transformers/bert, encoder-transformers/modernbert]
---

## Facts

<One `- **Label**: value` row per label in the topic's `compare` list, then any others.>

## Sources

- **Paper**: Root Mean Square Layer Normalization, Zhang and Sennrich, 2019, arXiv:1910.07467
- **Paper**: On Layer Normalization in the Transformer Architecture, Xiong et al., 2020, arXiv:2002.04745

## Algorithm
