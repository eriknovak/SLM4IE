---
title: Mixture of experts
kind: component
status: draft
summary: Replaces one feed-forward part with several and routes each token to a few of them, so the model holds more parameters than it uses for any one token.
---

## Facts

<One `- **Label**: value` row per label in the topic's `compare` list, then any others.>

## Sources

- **Paper**: Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer, Shazeer et al., 2017, arXiv:1701.06538
- **Paper**: GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding, Lepikhin et al., 2020, arXiv:2006.16668
- **Paper**: Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity, Fedus et al., 2021, arXiv:2101.03961
- **Paper**: Mixtral of Experts, Jiang et al., 2024, arXiv:2401.04088
- **Paper**: DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models, Dai et al., 2024, arXiv:2401.06066

## Algorithm
