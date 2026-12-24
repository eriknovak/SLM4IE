---
title: Von
kind: algorithm
status: from-paper
summary: An open decision model on a ModernBERT-large encoder that packs question, state and options into one sequence with a mask token before each option, scores each mask token's state with a small head while each option attends only to the state and itself, trains with cross-entropy plus a Brier term, and reports confidence through a temperature that depends on the request.
variant_of:
part_of:
couples_to: []
---

## Facts

- **Question types**: choice, Noul and score — choice over described options; Noul as two described options, true first, with a context-free bias subtracted when no descriptions are given; score over levels, returning the expected level
- **Backbone**: ModernBERT-large — 395 million parameters, every weight fine-tuned; a multilingual sibling, Laya, uses mmBERT-base, and the repository's guide trains a fresh head on other masked-language encoders
- **Where an option is read**: the mask token before the option's text — its hidden state, through a normalised two-layer head to one logit
- **Options per question**: as many as fit 8,192 tokens with the state — bounded by the 8,192-token sequence; the authors recommend few
- **Isolation between questions**: complete — one encoder pass per question; within a question an option attends only to the prefix and itself, with its positions reset, so the scores are order-invariant
- **Training objective**: cross-entropy plus half the Brier score — against the target distribution over the options, accepting a soft target
- **Calibration**: fitted temperature formula — temperature $T = \theta_0 + \theta_1 \hat{H} + \theta_2 \log_{10}(\text{state tokens})/4 + \theta_3 K/8$, with $\hat{H}$ the normalised entropy of the raw distribution and $K$ the option count, clamped to $[0.3, 12]$ and fitted by likelihood on labelled items; confidence as the vendor adapter's formula; a yes-or-no probability is pushed out of a band around one half before it is returned
- **Training data**: balanced decision items, long-context and synthetic items — about 290,000 balanced decision items across operational, security, moderation, semantic, triage and adversarial families, the semantic part including the ANLI and WANLI entailment sets as yes-or-no questions; 40,000 long-context items and 40,000 synthetic two-hop and numeric items; no item of the JevBench benchmark
- **Context length**: 8,192 tokens — a longer state is cut in the middle
- **Weights**: Apache-2.0 — on Hugging Face as wfzyx/von, about three gigabytes

## Sources

- **Model card**: Von 1.3, <https://huggingface.co/wfzyx/von>, which carries the corpus breakdown, the calibration numbers and the benchmark record
- **Repository**: github.com/wfzyx/von, commit 9319ced read for this entry
- **Code**: none in this repository; in the Von repository, src/von/models/option_marker.py packs the sequence, builds the masks and positions and holds the head; src/von/backends/option_marker_backend.py evaluates each question type, resolves the temperature and the confidence and applies the yes-or-no band; training/train_option_marker.py holds the loss; src/von/calibrate.py fits the temperature map
- **Paper**: JevOut: Natural Context Can Flip Decision Models, 2026, arXiv:2609.30243, which evaluates Von 1.0 beside Jev
- **Paper vs code**: no paper. Against the model card, the code computes the confidence with the option-count formula of the vendor adapter and not a top-two margin; the card does not mention the empty-state pass that debiases a yes-or-no question without descriptions, nor the band that moves a returned yes-or-no probability away from one half, both of which the code applies by default

## Algorithm

```algorithm
\caption{Von: option-marker scoring in one encoder pass}
\Require state $x$; question $t$; options $o_1, \dots, o_K$ with descriptions; encoder $E$; head $g$; temperature map $\theta$
\Ensure a distribution $p$ over the options and a confidence $c$
\State $s \gets t\ x$ \texttt{[SEP]} \texttt{[MASK]} $o_1$ \texttt{[MASK]} $o_2 \cdots$ \texttt{[MASK]} $o_K$, with every digit its own token and any marker string inside user text broken
\State mask: a prefix token attends to the prefix; an option token attends to the prefix and to its own span
\State positions: every option span restarts at the prefix length; the local-attention window is measured on these positions
\State $H \gets E(s)$ under the mask and positions
\State $z_k \gets g(H[\texttt{[MASK]}_k])$ for $k = 1, \dots, K$
\State $T \gets \mathrm{clamp}(\theta_0 + \theta_1 \hat{H}(z) + \theta_2 \log_{10}|x| / 4 + \theta_3 K / 8,\ 0.3,\ 12)$
\State $p \gets \mathrm{softmax}(z / T)$ and $c \gets (K \max p - 1)/(K - 1)$
\Return $\arg\max z$, $p$, $c$; for a score question also $\sum_k (k - 1)\, p_k$
```

```algorithm
\caption{Von training: cross-entropy plus Brier over the option markers}
\Require labelled items $(x, t, O, y)$, some with a target distribution $d$; encoder and head initialised from the previous release; Brier weight $0.5$
\Ensure fine-tuned encoder and head, then a fitted map $\theta$
\ForAll{batches}
  \State $z \gets$ lines 1 to 5 of Algorithm 1; $p \gets \mathrm{softmax}(z)$; $d \gets$ one-hot $y$ unless the item carries a target distribution
  \State $\ell \gets \mathrm{mean}\big(-\sum_k d_k \log p_k\big) + 0.5\, \mathrm{mean}\big(\sum_k (p_k - d_k)^2\big)$
  \State update every weight of the encoder and the head
\EndFor
\State $\theta \gets \arg\min_\theta \sum -\log \mathrm{softmax}(z / T_\theta)[y]$ over labelled items, with the weights frozen
\Return encoder, head, $\theta$
```
