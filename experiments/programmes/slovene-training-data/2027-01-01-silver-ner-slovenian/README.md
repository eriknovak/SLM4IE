---
title: Does LLM-annotated Slovene silver data with rare-label generation train a GLiNER model close to human gold on SUK?
slug: silver-ner-slovenian
short: Silver NER validation
category: validation
branch: exp/silver-ner-slovenian
base_commit: be9b862
status: draft
kind:
ticket: "#43"
pr:
mlflow:
builds_on: [kpi-coverage-slovenian, ie-benchmark-slovenian]
varies: [model-families/decoder-only]
uses: [information-extraction/gliner]
tests: []
evidence: {}
types: [baseline, ablation]
concluded:
---

# Does LLM-annotated Slovene silver data with rare-label generation train a GLiNER model close to human gold on SUK?

How it was built and measured (rounds, design, datasets, methods, decisions,
reproduce) is in [DESIGN.md](DESIGN.md).

## Hypothesis

- **Question**: Does LLM annotation of real Slovene text, augmented with generated passages for rare labels, train a GLiNER model close enough to human gold on SUK to inform domain silver-data pipelines?
- **Builds on**:
  - `kpi-coverage-slovenian`: confirmed that the curated Slovene corpus holds large volumes of native medical and scientific text, but without entity annotations.
  - `ie-benchmark-slovenian`: showed that Claude leads the best 16 GB local model by 7 points on SUK micro F1 and 16 to 20 points on macro F1, leaving open whether hosted LLM silver labels train a small extractor near human gold.
- **Disclosure**: numbers seen: prior SUK validation and test scores were seen in `ie-benchmark-slovenian`, `gliner-backbones-slovenian` (SloBERTa 94.51 fixed-threshold), `modernbert-gliner-slovenian` (SloBERTa 95.12 validation-thresholded), and `modernbert-corpus-length-slovenian` (ModernBERT SUK-only 96.46 to 96.74, plus three near-duplicate SentiCoref articles spanning train and test). No silver-trained GLiNER run exists yet.
- **Statement**: A SloBERTa GLiNER model trained on hosted-LLM silver annotations of SUK approaches one trained on SUK human gold within 3.0 points of strict micro span F1, and adding generated rare-label passages improves pooled rare-label strict F1 at matched optimizer steps.
- **Rationale**:
  - **Domain extraction datasets in native Slovene do not exist yet.** Before spending API budget on 20,000 medical and scientific documents in later experiments, the silver pipeline needs a direct check where human gold already exists.
  - **Hosted models span a 20-fold output price range.** Screening four price-tiered OpenRouter models on the SUK validation split separates accuracy (including rare-label macro F1) from cost before annotating the full training split.
  - **Rare labels lag in zero-shot and supervised extraction.** In SUK training data, miscellaneous entities and derived person names make up only 5.7% of all spans combined, so targeted synthetic passages may raise rare-label F1 if they do not hurt precision or introduce separable synthetic artifacts.
  - **The data can carry the comparisons, by the counts on disk.** SUK holds 1,937 training documents (21,200 spans), 401 validation documents (4,349 spans), and 442 test documents (4,304 spans), with 196 miscellaneous spans in 71 test documents and 51 derived person spans in 29 test documents ([SUK split and label counts](tables/scoping-suk-splits.csv)). Same-family SUK-only 5-seed intervals had half-widths of 0.3 to 0.5 points while cross-model LLM intervals reached 2.6 points, so a 3.0-point equivalence margin for silver-against-gold and a tightened 1.5-point control band accommodate sampling noise.
- **Predictions**: API models are screened on the 401 SUK validation documents ([D1], [D2]). GLiNER models train on the 1,937 SUK training documents across five independent seeds per arm at matched total optimizer steps and are scored on the 442 held-out SUK test documents with independent-seed and document bootstrap intervals ([D3], [D4]). The two substantive tested comparisons ([C1], [C2]) use simultaneous 97.5% Bonferroni intervals to hold family-wise error at 0.05 ([D4]).
  - **Q1 · measured — Which hosted API model gives the strongest SUK silver quality per unit cost**: informs the annotator choice for full training and domain data ([D1], [D2]; measured by [M1]).
    - read on the validation table of strict, relaxed containment and partial-overlap F1 beside cost per 1,000 documents and the 20-passage domain spot-check table
    - reported as micro, macro and per-label F1 with 95% paired document-bootstrap intervals and actual OpenRouter spend per model
  - **C1 — `gliner-silver-annotated` against `gliner-gold` on SUK test strict micro span F1**: decides whether LLM-annotated silver approaches human gold for training ([D3], [D4]; measured by [M4]).
    - better if the simultaneous 97.5% joint seed-and-document interval of silver minus gold lies above +3.0 points
    - worse if it lies below −3.0 points
    - otherwise equivalent inside ±3.0 points, undecided when the interval straddles a bound
  - **C2 — `gliner-silver-augmented` against `gliner-silver-annotated` on pooled rare-label strict F1 on SUK test**: tests whether generated passages improve `MISC` and `DERIV-PER` extraction without precision collapse ([D4], [D5]; measured by [M4]).
    - better if the simultaneous 97.5% joint seed-and-document interval of augmented minus annotated-only pooled strict F1 on `MISC` and `DERIV-PER` lies above 0 points
    - worse if it lies below 0 points
    - otherwise undecided when the interval includes 0
  - **C3 — `gliner-gold-control` against `gliner-gold` on SUK test strict micro span F1**: no-effect split-seed control verifying that seed variance stays well inside the margin ([D4]; measured by [M4]).
    - equivalent if the 95% joint seed-and-document interval lies inside ±1.5 points
    - better or worse if it lies outside ±1.5 points
    - otherwise undecided when the interval straddles a bound
  - **Q2 · measured — How easily a style classifier distinguishes generated rare-label passages from matched native SUK training passages**: checks whether generated text shows detectable synthetic cues per rare label ([D5], [D6]; measured by [M5]).
    - read on the 5-fold cross-validation table of ROC AUC and synthetic-detection rate per rare label beside a native-vs-native random split control (expected ROC AUC near 0.50) and top lexical features
    - reported for both the TF-IDF n-gram classifier and the fine-tuned SloBERTa classifier with 95% intervals
  - **Read beside the clauses, not as clauses**: `gliner-silver-augmented` minus `gliner-gold` strict micro and macro F1; gold-free sensitivity readout for `C1` and `C2` (fixed 0.5 threshold and shared default learning rate, without gold validation tuning); sensitivity excluding the three known near-duplicate SentiCoref news articles (110 test spans); `MISC` and `DERIV-PER` precision, recall, and F1 separately; relaxed containment and partial-overlap F1 (micro, macro and per label) for every GLiNER arm; API parse rate, substring grounding rate, label validity, and projected cost for 10,000 examples on the 10 medical and 10 scientific spot-check passages; wall-clock time and peak GPU memory.

## Answer

- **Answer**: open
- **Limitations**: none

## Findings
