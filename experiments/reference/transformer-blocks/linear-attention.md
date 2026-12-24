---
title: Linear attention
kind: component
status: draft
summary: Drops the softmax so attention becomes two matrix products whose cost is linear in the length; most layers use it and a few keep softmax attention for exact recall.
---

## Facts

<One `- **Label**: value` row per label in the topic's `compare` list, then any others.>

## Sources

- **Paper**: MiniMax-01: Scaling Foundation Models with Lightning Attention, MiniMax, 2025, arXiv:2501.08313

## Algorithm
