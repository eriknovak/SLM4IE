---
title: Encoder-only models
kind: component
status: draft
summary: Reads the whole text at once and gives every token a vector that reflects both sides of it; extraction tags those vectors.
couples_to: [encoder-transformers/bert, information-extraction/gliner]
---

## Facts

<One `- **Label**: value` row per label in the topic's `compare` list, then any others.>

## Sources

- **Paper**: BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding, Devlin et al., 2018, arXiv:1810.04805

## Algorithm
