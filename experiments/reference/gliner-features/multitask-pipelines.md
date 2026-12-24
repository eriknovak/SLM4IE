---
title: Multitask pipelines
kind: component
status: from-paper
summary: Ready-made pipelines pose classification, question answering, relation extraction, open extraction and summarisation as span or label matching for one GLiNER model trained on all of them.
variant_of:
part_of: information-extraction/gliner
couples_to: []
---

## Facts

- **Stage**: architecture — the model must be trained on each task it serves
- **Architectures**: uni-encoder — an ordinary GLiNER model behind task-specific prompts
- **Checkpoints**: knowledgator/gliner-multitask-large-v0.5 — English; backbone not named on the card
- **Since**: before v0.2.26 — fixes to multitask inference in v0.2.28
- **Combines with**: calibration, export — the model is an ordinary uni-encoder
- **Conflicts with**: none known — task prompts are text, so compression would only fit a fixed task
- **Tasks**: classification, question answering, relation extraction, open extraction, summarisation — five pipelines

## Sources

- **Paper**: GLiNER multi-task: Generalist Lightweight Model for Various Information Extraction Tasks, Stepanov and Shtopko, 2024, arXiv:2406.12925 — the multitask training and its claims
- **Model card**: knowledgator/gliner-multitask-large-v0.5, <https://huggingface.co/knowledgator/gliner-multitask-large-v0.5> — pipelines and training data
- **Paper vs code**: this repository holds no GLiNER code yet, so no difference can be found
