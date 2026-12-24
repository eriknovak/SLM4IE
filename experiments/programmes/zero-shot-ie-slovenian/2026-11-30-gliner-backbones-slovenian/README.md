---
title: Whether a small decoder LLM or an encoder makes the better backbone for zero-shot Slovene GLiNER
slug: gliner-backbones-slovenian  # MLflow experiment: slm4ie/gliner-backbones-slovenian
short: GLiNER backbones
category: methods
branch: exp/gliner-backbones-slovenian
base_commit: 258df65
status: concluded
kind:
ticket: "#45"
pr: https://github.com/eriknovak/SLM4IE/pull/99
mlflow: http://localhost:5555/#/experiments/20
builds_on: [ie-benchmark-slovenian]
varies:
  - model-families/encoder-only
  - model-families/decoder-only
  - gliner-features/streaming-span
uses:
  - information-extraction/gliner
tests: []
evidence:
  F1: {kind: direct}
  F2: {kind: direct}
types: [baseline, tuning]
concluded: 2026-12-06
---

# Whether a small decoder LLM or an encoder makes the better backbone for zero-shot Slovene GLiNER

How it was built and measured (rounds, design, datasets, methods, decisions,
reproduce) is in [DESIGN.md](DESIGN.md).

## Hypothesis

- **Question**: Does a GLiNER model built on a decoder LLM under one billion parameters extract Slovene named entities zero-shot better than one built on the best encoder?
- **Builds on**:
  - `ie-benchmark-slovenian`: it set the zero-shot reference scores of Claude and open LLMs on four Slovene NER test sets, and left open how close a small extraction model comes to them.
- **Statement**: after training on the same English GLiNER data, each with its own tuned training settings, the best decoder backbone under 1B parameters scores at least Δ points of strict span F1 above the best encoder backbone, with Δ = 5 points as [D11] set it from the measured interval width on Slovene NER, zero-shot.
- **Rationale**:
  - **GLiNER scores text spans against label names, so it can extract labels it never trained on.** That makes it the candidate design for the project's small extraction models, and its quality rests on the backbone that encodes the text.
  - **The backbones bring different strengths to Slovene.** SloBERTa was pretrained on Slovene alone. XLM-R, mDeBERTa-v3 and mmBERT were pretrained on many languages, Slovene among them, and a recent comparison found mmBERT the strongest multilingual GLiNER backbone. Small decoder LLMs such as Qwen3 carry more world knowledge per parameter, and the GLiNER library documents a span head on a causal decoder, its streaming span model.
  - **English training data makes the Slovene scores transfer scores.** Every backbone trains on Pile-NER, the English set behind the public multilingual GLiNER, so no Slovene label is seen in training ([D2]). Slovene validation labels steer only the choice of training settings and of backbone ([D3], [D7]). A second training pass that adds the SUK training split shows whether a zero-shot lead survives supervision ([C2]).
  - **Training settings are tuned per backbone, so the comparison is not decided by a learning rate.** Six backbones differ in tokenizer, depth and attention type, and the decoder head is new. One fixed rate per family could cost one backbone more than the margin ([D7]).
  - **The data can carry the margin only when the two test sets are pooled.** The ssj500k test split holds 88 documents and the SUK test split 442, with 1,031 and 4,304 mentions. In the LLM benchmark the paired interval of a difference was 7.0 points wide on ssj500k alone and 2.5 points on 1,453 SUK documents. Pooled, the 530 current documents should give about 4 points, which is measured before the clauses are frozen ([D4], [D11]). Counts are in [the NER splits and their roles](tables/scoping-ner-splits.csv).
- **Predictions**: every clause is read on the pooled test documents of `ner/ssj500k` and `ner/suk`, cut into the benchmark's sentence windows, with fixed label strings as prompts ([D4], [D8], [D9]). Each backbone trains with the settings its own Optuna study picked, over three seeds, five for the two backbones that enter the comparison ([D5], [D7]). The best encoder and the best decoder are picked on the pooled validation splits, among models under 1B parameters and 8 GB of inference memory ([D3]). Intervals are 95% paired bootstraps over test documents and seeds ([D5]).
  - **C1 — a decoder with the streaming span head scores higher than an encoder with the span head on strict span F1, zero-shot**: better if the interval of the decoder minus the encoder lies above +Δ, with Δ = 5 points as [D11] set it; worse if it lies below −Δ — equivalent inside ±Δ, undecided when it straddles a bound. Better adopts the decoder for domain fine-tuning ([D3], [D11]; measured by [M5]).
  - **C2 — the same decoder scores higher than the same encoder after both add the SUK training split, read on the SUK test split**: better if the interval of the decoder minus the encoder lies above +Δ; worse if it lies below −Δ — equivalent inside ±Δ, undecided when it straddles. It shows whether a zero-shot lead survives once Slovene labels are seen; the ssj500k test split is read beside it ([D3], [D11]; measured by [M5]).
  - **Read beside the clauses, not as clauses**: every backbone's strict span F1 per test set, ssj500k and SUK apart, and on Janes-Tag and SlavicNER; the untrained public multilingual GLiNER on the same splits, as a check on the pipeline ([D10]); parameters, peak inference memory and documents per second per backbone; the ie-benchmark-slovenian scores of Claude and the best local LLM on the current test documents, with the count that have a stored answer and a note that the LLMs read label descriptions; relaxed and per-label F1; the spread across seeds; windows truncated per model, expected none.

## Answer

- **Answer**: A small decoder LLM does not make the better backbone for a zero-shot Slovene GLiNER model: an encoder does. Both Qwen decoders score more than 17 points below every encoder on the pooled test documents [F1], and Slovene training narrows the gap without closing it [F2]. The decoder also needs three times the memory [F5].
- **Caveat**: the result speaks for GLiNER's streaming span head on Qwen decoders as configured, not for every way a decoder could feed a span head ([F1]).
- **Limitations**:
  - Decoder head — only GLiNER's streaming span head with first-subtoken pooling and no context layer was tested ([F1])
  - Per-pass batch — three backbones trained one record per forward pass and saw no label without a span on Pile-NER ([D12])
  - GaMS-1B — the Slovene-adapted decoder was not run ([D6])
  - Label strings — fixed English strings; the abstract labels fail for every model ([D8])
  - Training data — English Pile-NER only for the zero-shot comparison ([D2])

## Findings

### F1 — A decoder backbone scores far below the best encoder on Slovene NER, zero-shot · key

- **Summary**: Zero-shot on the pooled ssj500k and SUK test documents, the best decoder trails the best encoder, SloBERTa, by 23 points of strict span F1.
- **Key number**: −22.9 — Qwen3.5-0.8B minus SloBERTa, pooled test strict span F1, in points
- **Result**: ![Each model's pooled test strict span F1 minus SloBERTa's 72.7 points, with 95% two-level paired-bootstrap intervals over the 530 ssj500k and SUK test documents and over seeds: 5 for the picked pair, 3 for the other backbones, one run for the released model. Diamonds are decoders, circles are encoders and the released multilingual GLiNER. The shaded band is the 5-point equivalence margin. Qwen3.5-0.8B scores 49.8, and its interval, −25.5 to −20.3, lies wholly below the band.](figures/train-backbone-pooled-difference-by-variant.svg)
- **Reading**:
  - **Both decoders sit more than 17 points below every encoder, and more than 20 below SloBERTa and XLM-R base.** Qwen3.5-0.8B, the decoder picked on validation, and Qwen3-0.6B miss and mislabel entities about equally: their precision and recall are both near one half ([table](tables/train-backbone-test-f1-by-variant.csv)). Their validation score stops rising from step 2,000 of 5,000 ([curves](tables/train-backbone-val-f1-by-step.csv)), so a longer schedule would not close the gap.
  - **The decoder is worse than the encoder on [C1], by more than four times the margin.** The whole interval of the difference lies below −5 points, so by the Verdict rule the encoder stays.
  - **A decoder that closes most of the gap with another head setup would overturn it.** The streaming span head ran as configured: each word read from the hidden state of its first subtoken, which under left-to-right attention has not seen the rest of the word, and no context layer over the word states. The decoders also trained one record per forward pass, which leaves no label without a span in their prompts ([D12]). An encoder trained the same way, mDeBERTa-v3-base, still leads by 17 points, so that alone cannot explain the gap. GaMS-1B, the Slovene-adapted decoder, was not run ([D6]).
- **Implication**: domain fine-tuning builds its Slovene GLiNER models on an encoder. A decoder becomes a candidate again only with a head setup that reads whole words, tested in an experiment of its own.
  - [C1]: worse, by more than four times the margin
- **History**:
  - 2026-12-06 (after runs) first version, from the 22 tracked seeded runs on Pile-NER and the released model's run.

### F2 — Slovene training narrows the decoder's gap but leaves it far below the encoder · key

- **Summary**: After adding the SUK training split, Qwen3.5-0.8B still trails SloBERTa by 14 points of strict span F1 on the SUK test split.
- **Key number**: −14.3 — Qwen3.5-0.8B minus SloBERTa after SUK training, SUK test strict span F1, in points
- **Result**: [The pair after SUK training, per test set, with the zero-shot scores beside](tables/train-backbone-suk-added-f1-by-test-set.csv)
- **Reading**:
  - **Both backbones gain from SUK training, the decoder more.** On SUK the gap falls from 24 points zero-shot to 14, and the intervals of the pooled difference before and after do not overlap. SloBERTa trained this way scores level with Claude Opus 5.5 zero-shot on the same pooled documents ([table](tables/llm-rescore-pooled-interval-by-test-set.csv)), though Claude read label descriptions and longer windows.
  - **The decoder stays worse than the encoder on [C2], on SUK and on ssj500k read beside it.** Each interval lies wholly below −5 points. The clause is diagnostic: there was no zero-shot lead to survive, and it does not move the verdict.
  - **A decoder that matched the encoder after Slovene training would overturn it.** Part of the narrowing may come from the SUK records themselves: each is prompted with every SUK label, so they supply the labels without spans that one record per forward pass leaves out of Pile-NER training ([D12]).
- **Implication**: Slovene training data lifts the encoder to the level of Claude Opus zero-shot, so domain fine-tuning should add Slovene examples rather than rely on transfer from English.
  - [C2]: worse on SUK, read as a diagnostic
- **History**:
  - 2026-12-06 (after runs) first version, from 10 tracked runs with the SUK training split.

### F3 — The training pipeline reaches the released multilingual GLiNER, and SloBERTa and XLM-R lead the encoders · supporting F1

- **Summary**: Own SloBERTa and XLM-R base models score within two points of the released multilingual GLiNER on the pooled test documents.
- **Result**: [Test strict span F1, precision, recall, memory and speed per model](tables/train-backbone-test-f1-by-variant.csv)
- **Reading**:
  - **SloBERTa, XLM-R base and the released GLiNER are not separated.** Their intervals against SloBERTa include zero, while mDeBERTa-v3-base and mmBERT-base trail by 5 to 6 points. The ranking was not pre-registered and is descriptive.
  - **It supports [F1]: the encoder side of the comparison trains as published ([D10]).** The check covers the encoder's span head only; the one released decoder checkpoint was trained for personal data, not general NER, so it cannot check the decoder head.
  - **Own mDeBERTa-v3-base, the released model's own backbone, falls about 4 points short of it.** It trained one record per forward pass and saw no label without a span, and it has the lowest precision and the highest recall of the encoders. A training recipe that differs from the released model's, with 8-bit AdamW and a fixed schedule, may add to the gap ([D12], [D13]).
- **History**:
  - 2026-12-06 (after runs) first version.

### F4 — The decoder's deficit lies on persons, places and organisations, and no GLiNER model finds the abstract labels · supporting F1

- **Summary**: Every GLiNER model scores near zero on miscellaneous entities and on adjectives derived from names, which hold 7% of the pooled test spans.
- **Result**: [Pooled test strict span F1 per label and model](tables/train-backbone-test-f1-by-label.csv)
- **Reading**:
  - **The decoder trails SloBERTa on each of the three frequent labels.** The gap is largest on organisations and smallest on locations.
  - **It supports [F1]: the decoder's gap is broad, not a rare-label effect.** The three frequent labels carry nearly all the gold spans, so the pooled score follows them.
  - **The two abstract labels fail for every model, the released one included.** Their prompts, "miscellaneous entity" and "adjective derived from a person's name" ([D8]), name no kind of thing Pile-NER's labels name.
- **Implication**: abstract labels need Slovene training examples or a label description in domain fine-tuning; a label string alone does not carry them.
- **History**:
  - 2026-12-06 (after runs) first version.

### F5 — The decoder needs more memory and reads documents more slowly than the encoder · supporting F1

- **Summary**: Qwen3.5-0.8B needs 4.4 GB of peak inference memory against 1.4 GB for SloBERTa, and reads about a third as many documents per second.
- **Result**: [Memory and speed per model, beside test F1](tables/train-backbone-test-f1-by-variant.csv)
- **Reading**:
  - **The decoder costs more on every measure the decision names.** It is lower on strict span F1 ([F1]), larger in memory and slower, so no trade-off favours it.
  - **It supports [F1]: the encoder stays on cost as well as on accuracy.** Both picks pass the 8 GB size gate ([D3]).
  - **Speeds are approximate.** The last job ran beside another process's CPU-heavy workers, and the table gives no spread across seeds; memory is unaffected.
- **History**:
  - 2026-12-06 (after runs) first version.
