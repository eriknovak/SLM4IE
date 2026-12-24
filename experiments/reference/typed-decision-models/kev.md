---
title: Kev
kind: algorithm
status: from-paper
summary: An open Jev-like family on Qwen bases that packs the state and every question's option list into one causal sequence under a block mask, scores each option's closing token against the question's decide token with a pointer head, and is trained with cross-entropy through a low-rank adapter.
variant_of: typed-decision-models/jev
part_of:
couples_to: []
---

## Facts

- **Question types**: choice, Noul and score — choice over named options; Noul as the two options false and true; score with each level an option, the answer being the expected level
- **Backbone**: Qwen3.5 and Qwen3.8 with a low-rank adapter — Qwen3.5 base at 0.8, 4 and 9 billion parameters, and the post-trained Qwen3.8 at 27 billion; a low-rank adapter of rank 16 and scale 32 on the attention, feed-forward and recurrent projections, with the base frozen except for the 27 billion model
- **Where an option is read**: the option's closing marker token — its hidden state, scored against the hidden state of the question's decide token by a bilinear pointer head of width 256
- **Options per question**: as many as fit 8,192 tokens — the question's token budget; the served protocol allows 255
- **Isolation between questions**: exact — a block-causal mask on attention-only bases, and one row per question with the state's cache reused on bases with recurrent layers, with each question's positions restarting right after the state
- **Training objective**: cross-entropy — on the correct option, with the adapter and head trained together; optional Brier, ordinal and label-smoothing terms exist in the code and the released models do not use them
- **Calibration**: one scalar temperature — per checkpoint, fitted on held-out labelled rows and dividing the logits at inference; confidence as the vendor adapter's formula
- **Training data**: public datasets and generated examples — a base set of 10,000 examples from ten public datasets, 896 generated policy examples and 1,680 examples from 60 generated rule structures, two epochs; then short follow-up stages from the released checkpoint on generated cases with day counts or removed evidence, 5,219 real consumer-finance complaints and generated tool-use data; no Jev outputs
- **Context length**: states of up to 65,536 tokens — served, plus 8,192 per question; the base stage trains on states of at most 384 tokens and the document stages on at most 7,552, and the 27 billion model on up to 32,768
- **Weights**: Apache-2.0 — adapters and heads on Hugging Face under jaredpalmer, with the 27 billion model as full weights

## Sources

- **Essay**: Jev's Architecture Unmasked, Archer Hume, 17 September 2026, the reconstruction this design implements, <https://archerhume.com/posts/jevs-architecture-unmasked>
- **Repository**: github.com/jaredpalmer/kev, commit 5e42a7a read for this entry; the model cards under docs/model-cards list every training stage with its data and cost
- **Code**: none in this repository; in the Kev repository, kev/model.py packs a record, builds the block-causal mask and holds the pointer head; kev/train.py holds the question loss; kev/api.py holds the confidence formulas; kev/metrics.py fits the temperature
- **Weights**: <https://huggingface.co/jaredpalmer/kev-4b> and its siblings
- **Paper vs code**: no paper. Against the README, the code also offers an option-isolation mode in which an option span sees only the state, the instructions and itself and all option spans share one position range, which makes the scores order-invariant; the released models do not use it. The README says training is plain cross-entropy; the loss function also accepts a soft target distribution, used for generated examples that carry one

## Difference from predecessor

- **Line**: 8
- **Predecessor**: $z_k \gets W h_k + b$, one score per answer read from the branch's final state
- **Here**: $z_{k,o} \gets (W_k h_{k,o})^\top (W_q h_k) / \sqrt{d_p}$, the option's closing token matched against the decide token
- **Change**: the score of an option is a match between two token states, not a row of a fixed output layer.
- **Effect**: Any number of options with any wording fits the head, and an option's score depends on its own text.

## Algorithm

```algorithm
\caption{Kev: one pass over the state and every question, read by a pointer head}
\Require state $x$; questions $q_1, \dots, q_Q$ with instructions $t_k$ and options $O_k$; adapted decoder $f$; pointer head $W_q, W_k$ of width $d_p$; temperature $T$
\Ensure a distribution $p_k$ over $O_k$ for every question
\State $S \gets$ \texttt{<state>} and the tokens of $x$, cut to the state limit; segment $0$, positions $0, \dots, |S|-1$
\ForAll{questions $q_k$}
  \State $B_k \gets$ \texttt{<q>} $t_k$, then \texttt{<opt>} $o$ \texttt{</opt>} for each $o \in O_k$, then \texttt{<decide>}; segment $k$, positions restarting at $|S|$
\EndFor
\State mask: token $i$ may attend to token $j \le i$ when $j$ is in the state or in $i$'s own segment
\State $H \gets f(S B_1 \cdots B_Q)$ under the mask; on a base with recurrent layers, each $S B_k$ runs as its own row with the state's cache reused
\ForAll{questions $q_k$}
  \State $h_k \gets H[\texttt{<decide>}_k]$ and $h_{k,o} \gets H[\texttt{</opt>}_{k,o}]$ for each option
  \State $z_{k,o} \gets (W_k h_{k,o})^\top (W_q h_k) / \sqrt{d_p}$
  \State $p_k \gets \mathrm{softmax}(z_k / T)$
\EndFor
\Return $p_1, \dots, p_Q$
```

```algorithm
\caption{Kev training: cross-entropy through the adapter and the head}
\Require records of labelled questions; frozen base; adapter of rank $16$; two epochs; held-out labelled rows
\Ensure adapter, pointer head and temperature $T$
\ForAll{batches of records}
  \State $z_k \gets$ the scores of Algorithm 1 with $T = 1$ for every question $k$
  \State $\ell \gets \sum_k -\log \mathrm{softmax}(z_k)[y_k]$, or $-\sum_o d_{k,o} \log \mathrm{softmax}(z_k)[o]$ when a question carries a target distribution $d_k$
  \State update the adapter and the head by AdamW on $\ell$, clipping the gradient norm
\EndFor
\State $T \gets \arg\min_T \sum -\log \mathrm{softmax}(z/T)[y]$ over the held-out rows
\Return adapter, head, $T$
```
