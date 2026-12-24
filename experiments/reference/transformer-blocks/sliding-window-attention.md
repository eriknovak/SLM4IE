---
title: Sliding-window and local attention
kind: component
status: draft
summary: Lets a token attend only to a fixed window of neighbours in most layers, so the cost of attention grows linearly with the length of the text.
couples_to: [encoder-transformers/modernbert]
---

## Facts

<One `- **Label**: value` row per label in the topic's `compare` list, then any others.>

## Sources

- **Paper**: Longformer: The Long-Document Transformer, Beltagy et al., 2020, arXiv:2004.05150
- **Paper**: Mistral 7B, Jiang et al., 2023, arXiv:2310.06825

## Algorithm
