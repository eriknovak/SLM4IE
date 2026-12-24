---
title: How close an open LLM on one local GPU comes to Claude on Slovene information extraction
slug: ie-benchmark-slovenian  # MLflow experiment: slm4ie/validation/ie-benchmark-slovenian
short: Extraction benchmark
category: validation
branch: exp/ie-benchmark-slovenian
base_commit: 909c513
status: concluded
ticket: "#42"
pr: https://github.com/eriknovak/SLM4IE/pull/56
mlflow: http://localhost:5555/#/experiments/17
builds_on: []
varies: [model-families/decoder-only]
uses: []
tests: []
evidence:
  F1: {kind: direct}
  F4: {kind: direct}
types: [baseline]
concluded: 2026-11-17
---

# How close an open LLM on one local GPU comes to Claude on Slovene information extraction

How it was built and measured (rounds, design, datasets, methods, decisions,
reproduce) is in [DESIGN.md](DESIGN.md).

## Hypothesis

- **Question**: How close does the best open LLM that runs on one 16 GB GPU come to the best Claude model when both extract information from Slovene text zero-shot, under one fixed protocol?
- **Statement**: on Slovene named-entity recognition, the best Claude model leads the best local open LLM by more than 5 points of strict span F1, so silver annotation needs Claude.
- **Rationale**:
  - **The silver-label experiments need an annotator, and the two kinds cost differently.** KPI 2 asks for more than 10,000 medical examples, and the silver experiments label native documents with an LLM. A local model costs only GPU time and keeps the text on project hardware. Claude runs through a subscription whose rate limits bound how many documents a day it can label.
  - **No zero-shot LLM result for Slovene NER was found.** The ticket's draft expected a frontier lead of more than 10 F1 points on NER. That expectation comes from English work, where small open models trail frontier models most on span extraction. GaMS, trained further on Slovene, may narrow the gap for its size.
  - **The test sets avoid open web copies where they can.** Janes-Tag, ssj500k and SUK are distributed through the CLARIN.SI repository behind a download, which lowers the chance that a model saw them in training. SlavicNER has been public on GitHub since 2017, so a lead that appears only there hints at memorisation.
  - **The data can carry the comparison, by the counts on disk.** The SUK test split holds 733 documents with 18,548 gold spans and ssj500k holds 233 documents with 1,031. Janes-Tag adds about 1,500 short social-media texts, and SlavicNER about 250 news documents with about 10,000 mentions. The sentiment and SuperGLUE-SL entries cannot be scored yet, because SentiNews has no extractor and the SuperGLUE-SL test files carry no labels. They wait for a later round. Counts in [test-set sizes per task registry entry](tables/scoping-test-sets.csv).
- **Predictions**: every clause is read on the test splits of four NER entries, `ner/ssj500k`, `ner/suk`, `ner/janes_tag` and `ner/slavicner`, each model prompted zero-shot once per document ([D3], [D9]). The Claude arm and the local arm each send their best model, picked on the validation splits ([D1], [D7]). Intervals are 95% paired bootstraps over test documents ([D5]).
  - **C1 — The best local open LLM against the best Claude model on strict span F1**: read once per test set; better if the interval of local minus Claude lies above +5 points, worse if it lies below −5 points — equivalent inside the margin and undecided when it straddles; equivalent or better lets the silver experiments annotate locally ([D2]; measured by [M3]).
  - **Q1 · measured — Where each model stands on each test set**: read on the table of strict span F1 per model and test set and on the figure of F1 against peak GPU memory; reported as strict micro F1 with its 95% interval — it is the reference the KPI 7 margins are measured against ([D1]; measured by [M3]).
  - **Read beside the clauses, not as clauses**: partial-overlap span F1, macro F1 over labels and F1 per label; the miss rate per model and set ([D6]); tokens in and out; the list-price cost per 1,000 documents for Claude ([D8]); peak GPU memory and documents per second for the local models; strict F1 per SUK subcorpus; the gap on SlavicNER beside the gap on the download-gated sets.

## Answer

- **Answer**: The best open LLM on one 16 GB GPU comes within the margin of Claude on one Slovene NER test set of four. Gemma 4 12B trails Claude Opus by 5 to 12 points of strict span F1 on the download-gated sets, most on social-media text ([F1]). Its deficit is largest on rare labels ([F3]). The outcome judges the local annotator: the Statement's Claude lead held on two sets. Silver labels for the later experiments need Claude.
- **Caveat**: the one equivalent reading sits on the only public test set, which either model may have seen in training, so the tie may not carry over to unseen news ([F1]).
- **Limitations**:
  - One public set — only SlavicNER is public, so a memorisation effect cannot be separated from genre or label set ([D9]).
  - Unmeasured Claude noise — each Claude model ran once per window with no seed, so its run-to-run spread lies outside every interval ([D3]).
  - Unequal reasoning — Claude could reason without an output cap, while the local models ran with reasoning off and a 2,048-token cap ([D3]).
  - Thin ssj500k — its test split holds 88 documents once kept to those annotated for entities, so its interval is the widest ([D11]).
  - Zero-shot only — no model was fine-tuned or shown an example, so the scores are a starting point that examples or fine-tuning may raise ([D3]).

## Findings

### F1 — Claude leads the best local model beyond the margin on two of four test sets · key

- **Summary**: Claude Opus leads Gemma 4 12B by more than 5 points of strict span F1 on SUK and Janes-Tag, not on SlavicNER.
- **Key number**: −12.2 — local minus Claude strict span F1 on Janes-Tag, in points, the largest gap.
- **Runs**: 975ce06299ad40c582c33c5efd561868, cba2a0f325b34e038d4d6e5807f6c124, 4bcc93a2130a427585044a80a64c8be2, e91b67248fbf44a7ae47b2c8a4594521, 3e652fee565c4407a9db83ee78cbf837, d1490f51e1eb4ff99afc9d5750bd2f60, b98a9235581d4d63be33ead543c08dce, ca379f166da74b5db2243b63a02edde4
- **Result**: ![Gemma 4 12B minus Claude Opus in strict span F1 per test set, with 95% paired-bootstrap intervals; the shaded band is the 5-point equivalence margin. SUK and Janes-Tag lie wholly below the band, ssj500k crosses its lower edge, and SlavicNER, the one public set, lies inside it. The intervals cover the sampling of test documents only; each model ran once, so Claude's run-to-run spread is not in them.](figures/benchmark-models-c1-difference-by-test-set.svg)
- **Reading**:
  - **The local model trails on every test set, by a size that depends on the set.** The gap is largest on Janes-Tag, the social-media set, at about 12 points. SUK follows at about 7 points and ssj500k at about 5. On SlavicNER the two models are within one point, and the interval includes zero.
  - **[C1] is worse on SUK and Janes-Tag, undecided on ssj500k and equivalent on SlavicNER, so the Verdict rule reads partial.** Partial was written as a genre reading, but the split does not follow genre. SUK's news articles are the same genre as SlavicNER, and there the local model still trails by about 6 points ([table per SUK subcorpus](tables/benchmark-models-strict-f1-by-suk-subcorpus.csv)). The one equivalent set is also the only one public on the web since 2017. It is the only set without the two labels the local model handles worst, and the set where Claude misses more windows than on any other. Any of these may carry the equivalence, and one set cannot separate them.
  - **Partial rests on SlavicNER alone.** With two sets worse, no ssj500k outcome can move the verdict. Were SlavicNER undecided or worse, the rule would read rejected. A second public set, or a second SlavicNER topic as test, would show whether equivalence holds outside this one test topic.
- **Implication**: a local model at this size cannot replace Claude as the annotator for silver labels on standard or social-media Slovene. The equivalence on SlavicNER is too confounded to justify annotating news locally.
  - [C1]: two sets worse, one undecided, one equivalent; partial by the rule.
- **History**:
  - 2026-11-17 first result, eight tracked test runs at ac2e506; the best of each arm picked on the validation splits.
  - 2026-11-18 caption states what the intervals leave out, after a figure review.

### F2 — The SlavicNER tie leaves less room inside the margin once Claude's unanswered windows are set aside · supporting F1

- **Summary**: Scored only on windows both models answered in format, the SlavicNER gap grows from 0.7 to 3.9 points and stays inside the margin.
- **Runs**: 975ce06299ad40c582c33c5efd561868, cba2a0f325b34e038d4d6e5807f6c124, 4bcc93a2130a427585044a80a64c8be2, e91b67248fbf44a7ae47b2c8a4594521, 3e652fee565c4407a9db83ee78cbf837, d1490f51e1eb4ff99afc9d5750bd2f60, b98a9235581d4d63be33ead543c08dce, ca379f166da74b5db2243b63a02edde4
- **Result**: [Local minus Claude strict span F1 on windows both models answered, per test set](tables/benchmark-models-c1-on-answered-windows-by-test-set.csv)
- **Reading**:
  - **Every missed window belongs to Claude, and dropping them widens every gap.** The local model answered every window in format. Claude Opus missed up to 7% of windows on a test set; every Claude miss is an answer the command-line tool rejected as off the schema, and none timed out; the tool keeps no text for a rejected answer. A missed window counts as no mentions, so each miss lowers Claude's recall.
  - **Every outcome word of the Claude-leads finding ([F1]) holds, but the equivalent reading narrows.** SlavicNER, where Claude misses most, moves from a near-tie to a gap whose interval ends just inside the 5-point margin. SUK's lead grows to about 10 points.
  - **A retry on Claude's rejected answers would decide which reading is the fair one.** The protocol scores a missed window as empty for every model alike ([D3], one try per window).
- **History**:
  - 2026-11-17 first result, the same runs as the Claude-leads finding, rescored on answered windows only.

### F3 — The local model loses most on rare labels · supporting F1

- **Summary**: Macro F1 over labels trails Claude by about 16 to 20 points on SUK and Janes-Tag, a wider gap than in micro F1.
- **Result**: [Strict span F1 per label, per model and test set](tables/benchmark-models-strict-f1-by-label.csv)
- **Reading**:
  - **The local model's weakest labels are names derived from persons and the miscellaneous class.** On SUK it finds derived person names, such as adjectives formed from a surname, at about 36 F1 against 85 for Claude. On the miscellaneous class it reaches about 62 against 82. Frequent labels such as persons and places sit much closer.
  - **This qualifies the Claude-leads finding ([F1]): the micro gap understates the deficit on labels the gold rarely holds.** SlavicNER carries neither weak label, which is one of the confounds behind its equivalent reading.
  - **A per-label gap that closed with label descriptions rewritten for the local model would overturn this.** The descriptions are fixed across models here ([D4], one description per label for every model).
- **Implication**: the silver-label experiments bring new label sets with rare, domain-specific classes. There the local model's deficit is likely nearer the macro gap than the micro one.
- **History**:
  - 2026-11-17 first result, from the eight test runs of the Claude-leads finding.

### F4 — The reference scores stand on four Slovene test sets for seven local and three Claude models · key

- **Summary**: The highest zero-shot strict span F1 any model reaches ranges from 78 on ssj500k to 94 on SUK, the reference the project's small models must approach.
- **Key number**: 8.5 — peak GPU memory in GiB of Gemma 4 12B, the best local model.
- **Result**: ![Test strict span F1 with its 95% bootstrap interval over documents, one panel per test set, for the seven local and three Claude models scored on all four sets. A Claude model scores highest in every panel, from 77.6 on ssj500k to 94.4 on SUK, and Gemma 4 12B is the best local model in each; on SlavicNER its 87.5 sits within a point of Claude Opus's 88.2.](figures/benchmark-models-test-strict-f1-by-test-set.svg) Every model, split and interval is in [the score table](tables/benchmark-models-strict-f1-by-model-and-split.csv).
- **Reading**:
  - **A Claude model scores highest on every test set, and Gemma 4 12B is the best local model on each.** The three Claude models sit within one point of each other on ssj500k. The table holds nine local models: seven scored on all four test sets, while Llama 3.2 3B and GaMS 9B ran on ssj500k only ([D7]). The second-best local model, Qwen3.5 9B, needs 10.5 GiB and trails it by about 9 points on average, 3.6 to 12.7 by test set ([Gemma 4 12B scores highest of the local models, a mean of 81.7 ranging 72.4 to 87.5, at 8.5 GiB, the second-lowest peak GPU memory; the two slower-mode models at 13.4 GiB keep 2.6 GiB below the 16 GiB limit](figures/benchmark-models-strict-f1-by-memory.svg)). Claude Sonnet beats Opus on three test sets but was excluded for missing more than 10% of validation windows ([D6]).
  - **[Q1] is answered: strict F1 with its interval is reported for every model and test set.** It is a diagnostic clause and does not move the verdict. All models ran zero-shot, with no fine-tuning, so these scores are the bar a fine-tuned small model is compared against.
  - **The reference moves with how Claude's misses are counted.** On answered windows only, Opus reads about 3 points higher on SUK and SlavicNER ([F2]), and Sonnet, the reference on three sets, misses windows at similar rates. A small model measured against the lower values gets an easier bar.
- **Implication**: the project's margin is measured against these values; later small-model experiments reuse the test sets and scorer, so their scores join this table directly.
  - [Q1]: answered; the reference per test set is the highest strict span F1 any Claude model reaches there, with its interval: Sonnet on three sets, Opus on Janes-Tag.
- **History**:
  - 2026-11-17 first result, 83 scored tracked runs at ac2e506; six extra runs of three Sonnet model-and-split pairs set aside, logged again from the same saved answers when an interrupted launch resumed.
  - 2026-11-18 Reading corrected after a figure review: the table holds nine local models, seven of them scored on all four test sets. Result drawn as one panel per test set with intervals; the memory figure gains ranges and the GPU limit.

### F5 — Every local miss is an answer cut off at the token cap · minor

- **Summary**: All windows the local models missed hit the 2,048-token output limit; Claude's misses are answers its command-line tool rejected as off the schema, none timed out.
- **Result**: [Cut-off answers beside the miss rate, per model and split](tables/benchmark-models-cut-off-answers-by-split.csv)
- **Reading**: the high miss rates that kept Llama and GaMS out of the pick come from answers that never closed, not from malformed JSON.
- **History**:
  - 2026-11-17 first result, from every tracked benchmark run.

### F6 — Claude Opus costs from 14 to 69 dollars per 1,000 documents at list price · minor

- **Summary**: At list price Claude Opus costs about 14 dollars per 1,000 documents on Janes-Tag and 69 on SlavicNER; Haiku costs under 4.
- **Result**: [Claude's tokens and list-price cost per 1,000 documents, per model and test set](tables/benchmark-models-claude-cost-by-test-set.csv)
- **Reading**: cost grows with document length, so long news articles cost about five times as much as short posts ([D8], subscription runs priced at list price).
- **History**:
  - 2026-11-17 first result, from the Claude test runs.

### F7 — GaMS3 12B trails its own base model on every test set · minor

- **Summary**: GaMS3 12B, trained further on Slovene, scores 24 to 39 strict span F1 against 61 to 75 for Gemma 3 12B, its base model.
- **Result**: [Strict span F1 with its 95% interval, per model, test set and split](tables/benchmark-models-strict-f1-by-model-and-split.csv)
- **Reading**: both ran with the same context length and serving mode ([D7], the models that fit on one 16 GB GPU), so the gap lies in GaMS3 itself, which writes longer answers, hits the token cap more often and over-predicts the miscellaneous label; whether its Slovene training or a change in its chat template causes this was not tested.
- **History**:
  - 2026-11-17 first result, from the GaMS3 12B and Gemma 3 12B test runs.

### F8 — Model size does not order the local models' scores · supporting F4

- **Summary**: The three local models near 12 billion parameters span 31 to 82 points of mean test strict span F1.
- **Result**: ![Mean test strict span F1 over the four test sets, with whiskers from the lowest to the highest set, against total parameters for the seven local models scored on all four; Gemma 4 12B, served as a 4-bit checkpoint, is highlighted, and the line marks Claude Opus's mean of 87.8. In the shaded band near 12 billion parameters GaMS3 12B scores 31.4, Gemma 3 12B 68.8 and Gemma 4 12B 81.7, and GaMS3's whole range lies below the other two; Gemma 3 12B and GaMS3 12B were served at 8-bit floating point. Gemma 4 E4B counts 7.9 billion stored parameters although its name says 4, and scores like Gemma 3 12B.](figures/benchmark-models-strict-f1-by-parameters.svg)
- **Reading**:
  - **Model generation and training separate the local models more than their size does.** Gemma 4 12B leads its predecessor Gemma 3 12B by about 13 points at the same size. GaMS3 12B, trained further on Slovene, trails both ([F7]). The 8-billion Gemma 4 E4B matches Gemma 3 12B.
  - **This qualifies the reference table ([F4]): a smaller local model is not ruled out by size alone.** [Q1] is answered on this cut too: within this range the best model is the newest family, not the largest.
  - **A sweep with more sizes per family would show the size effect this spread hides.** Here most families have two sizes, and the counts include vision and audio parts that NER never uses.
- **History**:
  - 2026-11-17 first result, parameter counts taken once from the safetensors headers of the downloaded weights into the model list, scores from the test runs of the reference table.
  - 2026-11-18 figure redrawn after a figure review: whiskers for the range over test sets, the 12-billion band shaded, product names.

### F9 — The best local model is also among the fastest, about three times Claude Opus · supporting F4

- **Summary**: Gemma 4 12B answers about 0.63 windows per second against 0.21 for Claude Opus, each asked one window at a time.
- **Result**: ![Mean test strict span F1 against test throughput, every model asked one sentence window of up to about 2,000 characters at a time, on a log scale. Local models are circles, the two served in a slower mode to fit the GPU are squares, and the Claude models are triangles, each window a separate command-line call whose time includes its reasoning. Whiskers run from the lowest to the highest test set. Gemma 4 12B answered 0.63 windows per second against 0.21 for Claude Opus, at a mean 6 points lower F1, though their ranges overlap (72.4 to 87.5 against 77.3 to 93.8); neither side ran batched, so neither speed is a ceiling.](figures/benchmark-models-strict-f1-by-speed.svg)
- **Reading**:
  - **Speed and score do not trade off among the local models.** Only Gemma 4 E4B is faster than Gemma 4 12B, by about twice, at about 12 points lower. The two eager-mode models are the slowest: GaMS3 12B is about 3 times slower than Gemma 3 12B, which is 3 to 17 times slower than the other local models.
  - **This qualifies the reference table ([F4]): the local model that scores best also labels fastest on this hardware.** [Q1] is answered on this cut too. Claude's three models run at 0.19 to 0.27 windows per second, a speed that includes the command-line tool's start-up and the network call.
  - **Batched requests would change these speeds.** Every model was asked one window at a time, so a local server answering many windows at once would widen the gap, and Claude's rate limits would keep it from closing.
- **History**:
  - 2026-11-17 first result, throughput pooled over each model's four test runs.
  - 2026-11-18 Reading corrected after a figure review: the eager-mode models are 3 to 50 times slower, not an order of magnitude throughout.
  - 2026-11-18 figure redrawn after a figure review with whiskers for the range over test sets and product names.
