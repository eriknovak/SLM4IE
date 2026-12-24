---
title: Jev
kind: algorithm
status: from-paper
summary: TypeSafe's closed decision model, reconstructed from how its API behaves, encodes the state once, gives every question an isolated branch that reads the whole option list, and returns a probability per allowed answer with no generated text.
variant_of:
part_of:
couples_to: []
---

## Facts

- **Question types**: choice, Noul and score — choice over named options, score over ordered levels, Noul as a yes-or-no probability
- **Backbone**: unpublished — a sparse mixture-of-experts decoder is inferred from latency, and the tokenizer behind the token counts matches none of 192 public tokenizers tried
- **Where an option is read**: unpublished — options are processed jointly, since adding an option shifts the odds between the others
- **Options per question**: up to 255 — named options
- **Isolation between questions**: complete — text in a sibling question has no effect on an answer
- **Training objective**: unpublished — the vendor names reinforcement learning for calibrated decisions, which the essay reads as training against a proper scoring rule on outcomes
- **Calibration**: the adapter's confidence formula — the published adapter reports confidence as $(p_{\max} - 1/K)/(1 - 1/K)$ for $K$ options, which is zero at chance and one at certainty, not a probability of being right
- **Training data**: unpublished — the vendor speaks of synthetic data
- **Context length**: 32,768 tokens — of text; no images
- **Weights**: closed — served through an API

## Sources

- **Blog**: Introducing System One Models and Jev, TypeSafe AI, 15 September 2026, <https://typesafe.ai/blog/introducing-system-one-models-and-jev>
- **Essay**: Jev's Architecture Unmasked, Archer Hume, 17 September 2026, <https://archerhume.com/posts/jevs-architecture-unmasked>
- **Paper**: Type-Safe Is Not Error-Free: Typed Decision Models Follow the Option Name, Not the Definition Bound to It, Sun, Xu, Shi and Yang, 2026, arXiv:2609.26758
- **Paper**: TypedBench: A Benchmark for Calibration, Framing Sensitivity, and Cost in System One Decision Models, Sharma, Duncan, Marceau Caron and Vollmer, 2026, arXiv:2610.11392
- **Code**: none in this repository and none released by the vendor; the confidence formula is in TypeSafe's published Python adapter, system-one-adapter 0.2.1, in its confidence_metrics module, and the released CLM package ports the same formula
- **Paper vs code**: no paper and no code; each line of the algorithm is marked observed, published or inferred

## Algorithm

```algorithm
\caption{Jev as reconstructed from its API behaviour}
\Require state $x$; questions $q_1, \dots, q_Q$, each with instructions and an allowed answer set $O_k$
\Ensure a probability $p_k(o)$ for every allowed answer and a confidence $c_k$ per question
\State encode $x$ once into hidden states $H_x$ \Comment{observed: tokens are billed once for the state; time grows with the state, not with the number of questions}
\ForAll{questions $q_k$, in parallel}
  \State encode $q_k$ and its answer list $O_k$ after $H_x$; the branch reads $H_x$ and itself and never another branch \Comment{observed: a fact placed in a sibling question is invisible}
  \State $z_k \gets W h_k + b$, one score per answer in $O_k$, read from the branch's final state \Comment{inferred: the readout is not observable}
  \State $p_k \gets \mathrm{softmax}(z_k)$ \Comment{observed: adding an answer shifts the odds between the others, so the answers share one normalisation}
  \State $c_k \gets (\max_o p_k(o) - 1/|O_k|)/(1 - 1/|O_k|)$ \Comment{published: the vendor's adapter}
\EndFor
\Return $p_1, \dots, p_Q$ and $c_1, \dots, c_Q$, with no generated text
```
