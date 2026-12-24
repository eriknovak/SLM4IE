---
title: Multi-query and grouped-query attention
kind: component
status: draft
summary: Lets several attention heads share one set of keys and values, so the memory kept while generating shrinks several-fold at a small quality cost.
---

## Facts

<One `- **Label**: value` row per label in the topic's `compare` list, then any others.>

## Sources

- **Paper**: Fast Transformer Decoding: One Write-Head is All You Need, Shazeer, 2019, arXiv:1911.02150
- **Paper**: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints, Ainslie et al., 2023, arXiv:2305.13245

## Algorithm
