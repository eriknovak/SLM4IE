---
title: Label descriptions
kind: component
status: from-paper
summary: Each entity type is passed as a name with a sentence that says what it covers, and the sentence is written into the prompt in place of the bare name.
variant_of:
part_of: information-extraction/gliner
couples_to: []
---

## Facts

- **Stage**: training and scoring — the gain needs descriptions in the training data too
- **Architectures**: any — uni-encoder, bi-encoder, relation and streaming models accept the dictionary
- **Checkpoints**: relation-extraction v1.0 shows them — no Slovene checkpoint is trained with them
- **Since**: v0.2.29 — a dictionary from label to description
- **Combines with**: calibration, nested spans, relation extraction — descriptions change only the prompt, so the other features are untouched
- **Conflicts with**: prompt compression — a compressed prompt is fixed per label name and cannot hold a description
- **Prompt language**: open — a Slovene model could take Slovene or English descriptions

## Sources

- **Release notes**: GLiNER v0.2.29, <https://github.com/urchade/GLiNER/releases/tag/v0.2.29> — the descriptions dictionary and the note on description-trained models
- **Docs**: GLiNER usage, label descriptions, <https://urchade.github.io/GLiNER/usage.html#label-descriptions>
- **Model card**: knowledgator/gliner-relex-large-v1.0, <https://huggingface.co/knowledgator/gliner-relex-large-v1.0> — descriptions in a released checkpoint
- **Paper vs code**: no paper; this repository holds no GLiNER code yet, so no difference can be found
