---
title: "Gated linear units: SwiGLU and GeGLU"
kind: component
status: draft
summary: Replaces the feed-forward part of a block with two linear maps whose outputs are multiplied, one of them passed through an activation, which scores better per FLOP.
couples_to: [encoder-transformers/modernbert]
---

## Facts

<One `- **Label**: value` row per label in the topic's `compare` list, then any others.>

## Sources

- **Paper**: GLU Variants Improve Transformer, Shazeer, 2020, arXiv:2002.05202

## Algorithm
