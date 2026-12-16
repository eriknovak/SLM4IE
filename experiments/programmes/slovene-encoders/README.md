---
title: Can a small encoder pretrained on Slovene alone beat multilingual encoders on Slovene tasks?
slug: slovene-encoders
short: Slovene encoders
status: open
planned:
  - slug: encoder-baselines-slovenian
    short: Encoder baselines
    title: How do SloBERTa, CroSloEngual BERT, XLM-R and mmBERT score on the Slovene task registry when fine-tuned under one protocol?
    category: validation
    ticket: "#44"
    builds_on: [ie-benchmark-slovenian]
  - slug: encoder-architecture-slovenian
    short: ModernBERT or DeBERTa-v3
    title: Does ModernBERT or DeBERTa-v3 pretrained on the curated Slovene corpus score higher at matched size, tokenizer and compute?
    category: methods
    ticket: "#48"
    builds_on: [encoder-baselines-slovenian]
  - slug: encoder-pretraining-slovenian
    short: Full-scale pretraining
    title: Does the winning architecture and tokenizer, pretrained at full scale under 1B parameters, beat the strongest baseline encoder on Slovene tasks?
    category: methods
    ticket: "#50"
    builds_on: [encoder-architecture-slovenian, tokenizer-downstream-slovenian]
---

# Can a small encoder pretrained on Slovene alone beat multilingual encoders on Slovene tasks?

## Question

Slovene already has encoders: SloBERTa, trained on Slovene, and multilingual ones such as XLM-R and mmBERT, which share their capacity across hundreds of languages. Newer encoder designs, ModernBERT and DeBERTa-v3, have not been pretrained on Slovene. The project needs to know whether a new encoder under one billion parameters, pretrained on its own curated Slovene corpus, outscores the existing ones, because that encoder is the backbone of its information-extraction models. An answer names the architecture, the tokenizer and the pretraining budget. It also reports the margin over the strongest existing encoder on the Slovene task registry, measured under one fine-tuning protocol.

## What we now believe

- **ModernBERT-base trains stably on the curated Slovene corpus with its published recipe, and was still improving after four passes**: nothing in the run sends the recipe back before the baselines and the architecture comparison use it ([modernbert-pilot-slovenian:F1], [modernbert-pilot-slovenian:F4]).
- **Figure**: ![Validation loss from 45 billion tokens: it falls across the fourth pass at constant learning rate by more than the bootstrap band, and faster once the learning rate decays.](modernbert-pilot-slovenian/figures/pilot-validation-loss-zoom-by-tokens.svg)
- **The ModernBERT pilot makes as good a GLiNER backbone as SloBERTa once it is trained on Slovene labels**: it ties SloBERTa on SUK after SUK training ([modernbert-gliner-slovenian:F6]). Zero-shot it trailed at the fixed threshold ([modernbert-gliner-slovenian:F1]), so the decisive zero-shot reading stays undecided, though at thresholds picked on validation the two tie ([modernbert-gliner-slovenian:F7]).
- **Caveat:** the pilot rests on one pretraining seed and on masked-token loss ([modernbert-pilot-slovenian:F1]); downstream it was scored only as a GLiNER backbone on Slovene named entities, and trained on one label list it ties its persons to that list ([modernbert-gliner-slovenian:F9]).

## Threads

- **Pretraining recipe on Slovene**: does the upstream ModernBERT recipe train stably on the curated Slovene corpus, and how far does it get? — [modernbert-pilot-slovenian:Q1], [modernbert-pilot-slovenian:Q2]
  - **Standing**: answered, [modernbert-pilot-slovenian:F1], [modernbert-pilot-slovenian:F4]
- **Downstream quality of the pilot**: does the pilot score as well as the existing encoders when it carries a Slovene extraction model? — [modernbert-gliner-slovenian:C1], [modernbert-gliner-slovenian:C2], [modernbert-gliner-slovenian:C3], [modernbert-gliner-slovenian:C4], [modernbert-gliner-slovenian:C5]
  - **Standing**: in part, [modernbert-gliner-slovenian:F6], [modernbert-gliner-slovenian:F7]
- **Pretraining corpus and length**: does a longer run on the rebuilt corpus give a better GLiNER backbone than the pilot, and does training past four passes pay? — [modernbert-corpus-length-slovenian:C1], [modernbert-corpus-length-slovenian:C2], [modernbert-corpus-length-slovenian:C3], [modernbert-corpus-length-slovenian:Q1], [modernbert-corpus-length-slovenian:Q2]

## Open

- how well the existing Slovene and multilingual encoders do under one protocol, which sets the bar — answered by encoder-baselines-slovenian
- which architecture to pretrain, compared at proxy scale before any full run — answered by encoder-architecture-slovenian
- which tokenizer to pretrain with — answered by tokenizer-downstream-slovenian, in the Slovene tokenizer choice programme
- whether the full-scale model beats the bar — answered by encoder-pretraining-slovenian
- why the exported pilot model scores a lower loss than its training log — not yet planned: a scoring difference is the likely cause
- how far pretraining loss varies between seeds — not yet planned
- whether varying the label lists and their order in GLiNER fine-tuning frees the pilot from SUK's list — not yet planned: the SUK-trained pilot found SlavicNER's persons only under SUK's labels
- whether the prompt reading of SlavicNER's persons holds on a second test topic — not yet planned
