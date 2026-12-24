---
title: CLM
kind: algorithm
status: from-paper
summary: The Contrastive Language Model answers a typed question as a lookup, with a frozen embedding model and two small projection heads trained by a two-way InfoNCE loss so that the softmax over the scaled cosines between the state and each option is the question's distribution, and every option is embedded once and cached.
variant_of:
part_of:
couples_to: []
---

## Facts

- **Question types**: choice, Noul, score and ranking — choice over described options; Noul as the two candidates false and true, with the statement itself as the default description; score over levels, returning the expected level; and free ranking of candidate texts
- **Backbone**: a frozen Qwen3-8B — with last-token pooling, giving a 4,096-dimensional vector, and two trainable projection heads of about twenty million parameters each, mapping to 512 dimensions
- **Where an option is read**: as its own text — through the action head, never in the same sequence as the state; the score is the learned scale times the cosine between the projected state and the projected option
- **Options per question**: unbounded — each candidate is embedded once and cached
- **Isolation between questions**: complete — each question embeds the state followed by a blank line and its instructions as one text, and no option ever sees the state
- **Training objective**: InfoNCE — in both directions over a batch of matched state and action pairs, states against actions and actions against states, with pairs that share the same action masked out; hard negatives join the denominator in the second stage
- **Calibration**: none beyond the learned scale — capped at 100; the server accepts a temperature; confidence as the vendor adapter's formula
- **Training data**: question-answer pairs, hard negatives and agent steps — about 60 million question-answer pairs from Nemotron DQA, each question a state and its answer the action; then about 30 million synthetic hard negatives written by Gemini 2.5 Flash-Lite as plausible wrong answers to the same questions; then about one million agent trajectory steps from the Agent Data Protocol set and two terminal-trace sets, mixed with 40 percent replay of the first stage
- **Context length**: 2,048 tokens per text — by default, longer when the embedding server and the engine are both raised
- **Weights**: Apache-2.0 — heads on Hugging Face as Contrastive-LM/CLM-v0.1-8B, 75 megabytes; the embedder is the public Qwen3-8B

## Sources

- **Blog**: Contrastive Language Models, Kwok, Kang, Suresh, Saad-Falcon, Pavone, Ré and Mirhoseini, 2026, <https://contrastive-lm.notion.site>, which carries the scaling-law fits and figures
- **Repository**: github.com/Contrastive-LM/CLM, commit d5f9ef0 read for this entry; its README states the loss, the data recipe and the scaling results
- **Code**: none in this repository; in the CLM repository, src/clm/schema.py builds the state text and the candidate texts and turns scores into typed answers; src/clm/heads.py defines the projection heads and the scoring; src/clm/engine.py answers a request with the embedding cache; train/finetune.py holds the two-way InfoNCE loss and the fine-tuning paths
- **Weights and data**: <https://huggingface.co/Contrastive-LM>
- **Paper vs code**: no paper. Against the blog, the code scales the cosines by a learned logit scale capped at 100 rather than dividing by a fixed temperature, and it masks out in-batch pairs whose actions are the same text, so a repeated answer is not counted as a negative of itself. The blog calls the state the question; the served state text is the state, a blank line and the question's instructions

## Algorithm

```algorithm
\caption{CLM: a typed question answered as a contrastive lookup}
\Require state $x$; questions with instructions $t_k$ and options $O_k$ with descriptions; frozen embedder $e$; heads $f_s, f_a$; scale $\sigma$; temperature $\tau$
\Ensure a distribution $p_k$ over $O_k$ for every question
\ForAll{questions $q_k$}
  \State $u_k \gets f_s(e(x \mathbin{\|} t_k)) / \lVert \cdot \rVert$, the state and the instructions as one text
  \ForAll{options $o \in O_k$}
    \State $v_o \gets f_a(e(\text{description of } o)) / \lVert \cdot \rVert$, taken from the cache when the text was seen before
  \EndFor
  \State $z_{k,o} \gets \sigma\, u_k^\top v_o$
  \State $p_k \gets \mathrm{softmax}(z_k / \tau)$
\EndFor
\Return $p_1, \dots, p_Q$; a Noul answer is $p_k(\text{true})$ and a score answer is $\sum_j (j - 1)\, p_{k,j}$
```

```algorithm
\caption{CLM training: two-way InfoNCE in three stages}
\Require matched pairs $(s_i, a_i)$: question–answer pairs, then the same with hard negatives $h_{ik}$, then agent steps with replay; frozen embedder $e$
\Ensure heads $f_s, f_a$ and scale $\sigma$
\ForAll{batches of $B$ pairs}
  \State $u_i \gets f_s(e(s_i))$ and $v_j \gets f_a(e(a_j))$, both unit length
  \State $Z_{ij} \gets \sigma\, u_i^\top v_j$; set $Z_{ij} \gets -\infty$ where $a_j$ is the same text as $a_i$ and $j \neq i$
  \State in the second stage, append $\sigma\, u_i^\top f_a(e(h_{ik}))$ to row $i$ for every hard negative $h_{ik}$
  \State $\ell \gets \frac{1}{2B} \sum_i \big[ -\log \mathrm{softmax}(Z_{i,\cdot})_i - \log \mathrm{softmax}(Z_{\cdot,i})_i \big]$
  \State update $f_s$, $f_a$ and $\sigma$
\EndFor
\Return $f_s$, $f_a$, $\sigma$
```
