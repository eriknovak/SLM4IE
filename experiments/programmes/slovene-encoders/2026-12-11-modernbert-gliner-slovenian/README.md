---
title: Does the ModernBERT pilot pretrained on Slovene make as good a zero-shot GLiNER backbone as SloBERTa?
slug: modernbert-gliner-slovenian
short: Pilot as GLiNER backbone
category: methods
branch: exp/modernbert-gliner-slovenian
base_commit: 6e9a993
status: concluded
kind:
ticket: "#102"
pr: https://github.com/eriknovak/SLM4IE/pull/104
mlflow: http://localhost:5555/#/experiments/21
builds_on: [gliner-backbones-slovenian, modernbert-pilot-slovenian]
varies: [encoder-transformers/modernbert]
uses: [information-extraction/gliner, subword-tokenizers/byte-level-bpe]
tests: []
evidence:
  F1: {kind: direct}
  F6: {kind: direct}
  F7: {kind: direct}
types: [baseline, tuning]
concluded: 2026-12-16
---

# Does the ModernBERT pilot pretrained on Slovene make as good a zero-shot GLiNER backbone as SloBERTa?

How it was built and measured (rounds, design, datasets, methods, decisions,
reproduce) is in [DESIGN.md](DESIGN.md).

## Hypothesis

- **Question**: Does a GLiNER model built on the project's ModernBERT-base pilot, pretrained on the curated Slovene corpus, extract Slovene named entities zero-shot as well as one built on SloBERTa?
- **Builds on**:
  - `gliner-backbones-slovenian`, called the backbone experiment below: it trained GLiNER models on four existing encoders and on small decoder LLMs under one protocol, zero-shot and then with the SUK training split added, and found SloBERTa the strongest backbone; it could not score the project's own pilot, which was not ready when its runs were fixed.
  - `modernbert-pilot-slovenian`: it found the pilot trained stably and was still improving after four passes, but measured masked-token loss only, which has no comparison model and says nothing about downstream quality.
- **Statement**: after training on English Pile-NER under the protocol of the backbone experiment, with its own tuned training settings, the pilot scores within Δ = 5 points of SloBERTa's strict span F1 or above it, both trained on the same GPU host, on the pooled ssj500k and SUK test documents, zero-shot.
- **Rationale**:
  - **The pilot and SloBERTa share most of what matters for Slovene.** Both were pretrained on Slovene alone and are base-size encoders of about the same parameter count. The pilot saw 67 billion tokens in all, four passes over the project's curated corpus, with a newer design: rotary positions, alternating local and global attention, and a 32,000-token BPE tokenizer.
  - **The pilot's design is the one the multilingual mmBERT uses, which scored lowest of the encoders.** mmBERT-base, a ModernBERT-style encoder over 1,800 languages, trailed SloBERTa by 5.8 points of pooled test strict span F1 in the backbone experiment ([gliner-backbones-slovenian:F1]). Comparing the pilot with mmBERT places it beside the nearest model of its design ([C2]).
  - **Running the same code on the same data keeps the comparison fair.** The pilot trains through the backbone experiment's own training script and settings, with only the backbone changed, and its runs are scored against the stored predictions of the earlier encoders ([D1]). SloBERTa is retrained on the same GPU host as the pilot, so the main comparison holds the machine fixed; its stored runs measure how far the machine shifts scores ([D3]).
  - **The test data are large enough to read the margin.** The pooled test set holds 530 documents and 5,335 mentions. Against SloBERTa, the measured paired intervals of the three other encoders were 3.9 to 4.5 points wide, well under the 10-point band of the ±5-point margin the backbone experiment set, so an interval can fall wholly inside it. The pilot's study and five seeds cost about 7 GPU-hours, projected from mmBERT-base's runs and scaled down, since the pilot has under half mmBERT-base's parameters, most of which sit in its multilingual vocabulary; SloBERTa's five seeds on ijs-black and room for a rerun bring the round to 14 GPU-hours ([D3]) ([scoping table](tables/scoping-gliner-runs.csv)).
- **Predictions**: every clause is read on the pooled test documents of `ner/ssj500k` and `ner/suk`, cut into sentence windows of at most 1,000 characters, prompted with the backbone experiment's fixed label strings. The pilot trains at the settings its own Optuna study picked, over five seeds. Intervals are 95% paired bootstraps over test documents, then seeds within each resample.
  - **C1 — `modernbert-pilot` against `sloberta-ijs-black` on strict span F1, zero-shot**: better if the interval of the pilot minus SloBERTa, both over five seeds on ijs-black, lies above +Δ, with Δ = 5 points; worse if it lies below −Δ — equivalent inside ±Δ, undecided when it straddles a bound. Better or equivalent keeps the recipe for the next experiments of this programme ([gliner-backbones-slovenian D11]; measured by [M4]).
  - **C2 · measured — How far this pilot sits from mmBERT-base, the multilingual encoder of the same design**: read on the table of pooled test strict span F1 per variant; reported as the pilot minus mmBERT-base with its paired interval, and whether that interval excludes zero. The two differ in pretraining languages, tokenizer, corpus and size, so the reading places the pilot beside its nearest design and does not isolate Slovene-only pretraining ([D1]; measured by [M4]).
  - **C3 · R2 — `modernbert-pilot-suk` against `sloberta-ijs-black-suk` on strict span F1 after SUK training, read on the SUK test split**: better if the interval of the pilot minus SloBERTa, both trained on Pile-NER with the SUK training split added, the pilot over ten seeds and SloBERTa over five, each run predicting at the threshold it scores best at on validation, lies above +Δ, with Δ = 2 points; worse if it lies below −Δ — equivalent inside ±Δ, undecided when it straddles a bound. It tells a weak encoder from weak transfer from English, the reading the round-1 result left open ([D5], [D7], [D8]; measured by [M5]).
  - **C4 · measured · R2 — How far the pilot sits from SloBERTa zero-shot once each round-1 model predicts at a threshold picked on validation**: read on the table of pooled test strict span F1 per variant at the picked thresholds; reported as the pilot minus SloBERTa with its paired interval, beside C1's reading at the fixed threshold of 0.5. It shows how much of the zero-shot gap the fixed threshold makes ([D8]; measured by [M6]).
  - **C5 · measured · R3 — How many of SlavicNER's persons the SUK-trained pilot finds when SlavicNER is prompted with SUK's labels**: read on the table of SlavicNER test strict span F1 per label for every SUK-trained model, under SlavicNER's own labels and under SUK's, each run at the threshold round 2 picked for it; reported as the pilot's person F1 under each label list with its spread across seeds, beside SloBERTa's, and the pilot minus SloBERTa on person F1 under SUK's labels with its paired interval. It tells a prompt the pilot tied to SUK's labels, the reading [F8] leaves open, apart from persons it lost ([D9]; measured by [M7]).
  - **Read beside the clauses, not as clauses**: the pilot's strict span F1 per test set, ssj500k and SUK apart, and on Janes-Tag and SlavicNER, beside the four earlier encoders; relaxed and per-label F1; the spread across seeds; the pilot's picked training settings beside SloBERTa's; parameters, peak inference memory and documents per second, measured on a different GPU from the earlier encoders; the pilot's validation score at steps 4,000 and 5,000, which shows whether the fixed schedule cut it short; whether its picked settings sit on a bound of the search range; windows truncated against the pilot's 1,024-token position limit, expected none; pooled test sentences found verbatim in the pilot's pretraining corpus; SloBERTa's five runs on ijs-black against its five stored runs, the shift the machine adds ([D3]).

## Answer

- **Answer**: The ModernBERT pilot makes as good a GLiNER backbone as SloBERTa once it is trained on Slovene labels. It ties SloBERTa on SUK after SUK training ([F6]). Zero-shot it trailed at the fixed threshold ([F1]), so the decisive zero-shot reading stays undecided.
- **Caveat**: the zero-shot tie rests on picking thresholds on validation, a choice made after round 1's results ([D8]).
- **Limitations**:
  - One task family — only GLiNER named-entity extraction was scored, so other Slovene tasks remain untested ([M4])
  - Thresholds picked after the first round — round 2's threshold pick was chosen once round 1's recall was seen ([D8])
  - Pooled threshold — each threshold is picked on pooled ssj500k and SUK validation, not per test set ([M6])
  - One SlavicNER topic — the SlavicNER test split covers one news topic, so its intervals may be too narrow ([M7])
  - Pretraining overlap not counted — test sentences found verbatim in the pilot's pretraining corpus were to be read beside the clauses but were never counted; parameters, peak memory and truncated windows are tabulated but no finding reads them ([M4])

## Findings

### F1 — The pilot scores below SloBERTa, but not clearly by more than the margin · key

- **Summary**: At a span-score threshold of 0.5, the pilot trails SloBERTa, retrained on its GPU host, by 4.5 points of pooled test strict span F1.
- **Key number**: −4.5 — the pilot minus SloBERTa on the same host, pooled test strict span F1, in points
- **Runs**: `6fea6f0b447345d9be0a9e602ccda13d`, `593d569e4b4848ec8cc4a4e9bd4cba0a`, `b02a826c269a40aa82bd4460f90859be`, `f19e7f9fe4994556aa545248fdf4eded`, `c0421360f69a47b6a2c4a5d27d35ff52`, `6d27a791b2694bdebf03b58b03315627`, `361c6ad0c2464778ba757ebf04975cb9`, `92d95eac74634763bac7371b9b9e1bdb`, `9d9084252255480fbd876fe7939767f1`, `7cdcff96bad34806834c4b0910f1e2c3`
- **Result**: ![Each encoder's pooled test strict span F1 minus that of SloBERTa retrained on the pilot's GPU host, 73.1 points, with 95% two-level paired-bootstrap intervals over the 530 ssj500k and SUK test documents and over seeds: five for the pilot and for SloBERTa's earlier runs, three for XLM-R base, mDeBERTa-v3-base and mmBERT-base, whose runs come from the backbone experiment on another GPU. The shaded band is the 5-point equivalence margin and the dashed lines its bounds. The pilot, highlighted, scores 68.6; its interval, −7.2 to −2.0, crosses the lower bound, so the outcome is undecided. The earlier SloBERTa runs sit 0.4 points from the retrained ones, the shift the machine adds.](figures/train-backbone-pooled-difference-by-variant.svg)
- **Reading**:
  - **The pilot ranks between XLM-R base and the two other multilingual encoders.** It scores 68.6, below SloBERTa's 73.1 and XLM-R base's 71.4 and just above mDeBERTa-v3-base's 67.3 and mmBERT-base's 67.0 ([table](tables/train-backbone-test-f1-by-variant.csv)). Its interval excludes zero, so it is not as good as SloBERTa; it also reaches into the margin, so it is not clearly more than 5 points behind.
  - **[C1] is undecided, its interval straddling −Δ, so by the Verdict rule the round is inconclusive and opens R2 with the SUK training split added ([D5]).** The pilot is not better, and the data cannot tell equivalent from worse.
  - **A pilot whose interval moves off −5 would overturn it.** The standard deviation of its seeds, 2.9 points, is four to seven times any other encoder's, which widens the interval, and its picked training run was still improving at the last step ([F3]); more seeds or a longer schedule could move it either way.
- **Implication**: the pretraining recipe is neither kept nor sent back yet. A second round must narrow the interval: its design is set with the user, from the threats [F2] and [F3] name.
  - [C1]: undecided, straddling −Δ
- **History**:
  - 2026-12-15 (after runs) first version, from the ten tracked seeded runs on ijs-black and the 14 stored seeded runs of the backbone experiment's encoders.
  - 2026-12-16 (after R2) scoped to round 1's threshold of 0.5: at thresholds picked on validation the gap is 0.2 points ([F7]), so the threshold, not the seeds or the schedule, moved it. The Implication is answered by round R2 ([F6]).

### F2 — The pilot misses entities rather than misplacing them · supporting F1

- **Summary**: The pilot returns fewer entities than SloBERTa and gets more of them right: its recall is 59%, its precision 83%.
- **Result**: [Strict, relaxed and partial F1, precision and recall per encoder, pooled, with strict F1 per test set](tables/train-backbone-test-f1-by-variant.csv)
- **Reading**:
  - **The pilot has the highest precision and the lowest recall of all six encoders.** SloBERTa on the same host returns 75% precision at 71% recall. The relaxed and partial gaps to SloBERTa, 5.1 and 4.9 points, are close to the strict gap of 4.5, so the pilot's spans are not drawn too wide or too narrow: it leaves entities out. Location F1 shows the largest gap, 8.6 points below SloBERTa's on the pooled test documents ([per label](tables/train-backbone-test-f1-by-label.csv)). Per test set at 0.5, the pilot is level with SloBERTa on ssj500k and trails on SUK and SlavicNER.
  - **This qualifies [F1]: the gap is a recall gap at the fixed prediction threshold of 0.5.** At that threshold the pilot sits far from the balance of precision and recall the other encoders reach, so part of the gap may be how its span scores are scaled rather than what it encodes.
  - **A pilot whose recall stays low at a threshold picked on validation would overturn it.** No threshold was tuned in R1, and picking one now on test scores would be post hoc.
- **Implication**: a second round should fix a threshold on validation for every backbone before any test score, or read the score over thresholds.
- **History**:
  - 2026-12-15 (after runs) first version.
  - 2026-12-16 (after R2) tested as its Implication asked: at a threshold picked on validation the pilot's recall rises from 59% to 71%, level with SloBERTa's ([F7]), as this finding read it.

### F3 — The pilot's seeds split into two groups, and its training run was cut short · supporting F1

- **Summary**: Three of the pilot's seeds score about 71 points and two about 65: a standard deviation of 2.9 points, against SloBERTa's 0.5.
- **Result**: [Pooled test strict span F1, precision, recall and validation F1 per seeded run](tables/train-backbone-test-f1-by-seed.csv)
- **Reading**:
  - **The pilot's seeds fall into two groups, and its tuning rested on one seed.** The two low seeds return only 54% of the gold entities; even the best seed, 71.2, scores below SloBERTa's worst, 72.4. The study picked trial 0 over trial 2 by 0.2 points of validation F1, on one seed, and the picked trial was still rising at step 5,000; two trials at the top of the encoder learning-rate range peaked above it at step 2,000 but ended lower at step 5,000, where trials are compared ([trials](tables/search-modernbert-pilot-val-f1-by-trial.csv)). Trial 0's settings equal SloBERTa's, since both studies use the same sampler seed and trial 0 is its first draw.
  - **This qualifies [F1]: at the fixed threshold the interval is wide because of the pilot's seeds, and the gap may mix the encoder with an under-tuned schedule.** Round R2 showed the two low seeds give lower span scores, so the fixed threshold cut more of their entities: at thresholds picked on validation the two low seeds score 71.6 and 72.8, beside the other three ([F7]).
  - **A pilot whose seeds agree at a longer schedule or another learning rate would overturn it.** Neither was tried in R1.
- **Implication**: a second round on the pilot needs more seeds than five, or a schedule and learning rate that steady its seeds, before the margin can be read.
- **History**:
  - 2026-12-15 (after runs) first version.
  - 2026-12-16 (after R2) revised the second Reading bullet: the two seed groups are a split in score scale, which the picked thresholds close ([F7]); the cut-short schedule was not retested.

### F4 — The pilot does not separate from mmBERT-base, the multilingual encoder of its design · supporting F1

- **Summary**: The pilot scores 1.7 points above mmBERT-base on the pooled test documents, with an interval of −1.6 to +4.6 that includes zero.
- **Result**: [Each encoder's pooled test scores, with the pilot minus mmBERT-base and its interval](tables/train-backbone-test-f1-by-variant.csv)
- **Reading**:
  - **The pooled tie hides opposite gaps per test set.** The pilot leads mmBERT-base on ssj500k and Janes-Tag, ties on SUK and trails on SlavicNER; these per-set gaps carry no interval.
  - **[C2] is answered: Slovene-only pretraining of this design shows no measurable gain over the multilingual model on the pooled set.** The two also differ in tokenizer, corpus and size, so this places the pilot and does not isolate the language of pretraining; as a diagnostic it does not move the verdict, and at the fixed threshold it qualifies [F1] by showing the pilot's gap to SloBERTa is about the gap mmBERT-base shows. mmBERT-base was not re-predicted, so the two are not compared at picked thresholds.
  - **A pilot whose interval against mmBERT-base lay wholly above zero would overturn it.** With three mmBERT-base seeds, the seed part of the interval rests on few draws and may be too narrow.
- **History**:
  - 2026-12-15 (after runs) first version.
  - 2026-12-16 (after R2) scoped the design reading to the fixed threshold, since the pilot's gap to SloBERTa closes at picked thresholds ([F7]).

### F5 — Retraining SloBERTa on the pilot's GPU host leaves its score unchanged · supporting F1

- **Summary**: SloBERTa's earlier runs score 0.4 points below its five runs on the pilot's GPU host, an interval of −1.2 to +0.4.
- **Result**: [Each encoder's pooled test scores and its difference from SloBERTa on the pilot's host](tables/train-backbone-test-f1-by-variant.csv)
- **Reading**:
  - **The machine shifts the pooled score by less than the seed noise.** Per test set, ssj500k, SUK and SlavicNER each move under half a point; Janes-Tag, the social-media set outside the pooled documents, scores 5.0 points higher in the stored runs, 34.8 against 29.8, for no reason found; no clause reads it.
  - **This supports [F1] and [F4]: the stored runs of the earlier encoders can be read beside the new ones on the pooled set.** Speeds measured on the two machines do not compare: the same model predicts 2.6 times as many documents per second on the pilot's host.
  - **A machine shift larger than the margin on the pooled set would overturn it.**
- **History**:
  - 2026-12-15 (after runs) first version.

### F6 — After SUK training the pilot scores level with SloBERTa on SUK · key

- **Summary**: Trained with the SUK training split added, the pilot scores 95.75 points of strict span F1 on the SUK test split and SloBERTa 95.12.
- **Key number**: +0.6 — the pilot minus SloBERTa after SUK training, SUK test strict span F1, in points
- **Runs**: `6c64b7849875435a85cd34e24bbef6b7`, `f68250e135ae4e8385c28e01482498c6`, `4e7a5761b32447d39d59e17e0c5cecee`, `c720126ea0ac4bd5b03a36d0f7083dfb`, `f5ee92f90a5c40c4ae9e742a5adc53e3`, `cb0d7a71bce5439088435ab929068834`, `610b8752ae1147d4a0057ac9ba248f8e`, `9fa549c8202544369a537189c1270b92`, `039837121ae54e349b1e41794c3b342b`, `2dd0c08df9114882b4d1b3f7965cf22a`, `3029255adcd64ba38161b84026e52b47`, `8a7abe09e6ae4e93934acd2778d7cb33`, `eaab93e2d00644b787359e19972fb696`, `ce04e3fbe680407ab452fb182a4d7921`, `a292cac8e444413aa827bd4fb7501a36`
- **Result**: ![The ModernBERT pilot minus SloBERTa, both trained on Pile-NER with the SUK training split added, in strict span F1 points per test set, with 95% two-level paired-bootstrap intervals over test documents and over seeds: ten for the pilot, five for SloBERTa. Each run predicts at the threshold that scored best on the pooled ssj500k and SUK validation documents. The number beside each test set is SloBERTa's own F1 there. On the SUK test split, the row the clause reads, the pilot sits 0.6 points above SloBERTa, interval 0.1 to 1.2, inside the 2-point equivalence margin, so the outcome is equivalent. The shaded margin applies to SUK alone. ssj500k and Janes-Tag sit near zero. On SlavicNER the pilot falls 43.4 points below SloBERTa, off the axis, a drop explained in F8.](figures/train-backbone-suk-added-difference-by-test-set.svg)
- **Reading**:
  - **The two backbones tie on SUK, and the pilot's small lead is recall.** Both reach 96.3% precision; the pilot finds 95.2% of the gold entities and SloBERTa 94.0% ([table](tables/train-backbone-suk-added-test-f1-by-variant.csv)). Each of the pilot's ten seeds, 95.4 to 96.0, scores above SloBERTa's best, 95.3 ([per run](tables/train-backbone-picked-threshold-by-run.csv)).
  - **[C3] is equivalent: the interval of the difference lies inside the 2-point margin, so under the amended Verdict rule the pilot keeps its recipe.** The pilot is level with SloBERTa once it is trained on Slovene labels of the kind it is tested on. ssj500k, with the same labels from other text, reads −1.2 points, interval −2.8 to +0.5; SlavicNER, with other labels, reads −43.4 ([F8]).
  - **A threshold picked on SUK validation alone that moved the interval outside ±2 would overturn it.** Each threshold is picked on pooled ssj500k and SUK validation, which may differ from the best threshold for SUK alone. On validation the pick raised the SUK-trained SloBERTa's pooled F1 over its score at 0.5 by 1.0 point and the SUK-trained pilot's by 0.2, so it does not favour the pilot.
- **Implication**: the pilot's pretraining recipe is kept as a Slovene backbone. It is not yet safe to fine-tune on one label set and use under another ([F8]).
  - [C3]: equivalent
- **History**:
  - 2026-12-16 (after R2) first version, from the fifteen tracked SUK-trained runs on ijs-black.

### F7 — At a threshold picked on validation, the pilot ties SloBERTa zero-shot · key

- **Summary**: At thresholds picked on validation, the zero-shot pilot scores 72.9 points of pooled test strict span F1 and SloBERTa 73.1.
- **Key number**: −0.2 — the pilot minus SloBERTa zero-shot, pooled test strict span F1 at thresholds picked on validation, in points
- **Runs**: `62b8bf4667e44c4a8c242f970a6cac5a`, `1f4fa39ee72c4343bdef98aee5dcf4f3`, `dc699e31d00f41f6aa0d9c65e8a68417`, `1ad3ae4066514f00bfd8f00ba802f4ab`, `26bfbe78f2e542f8b82d7ee6b799bdb3`, `9310f4b48a11415384f164d74029b973`, `03ce95ed50364478928baeaaacf3bc3e`, `f7c6600a9c544c34a02308cb003b268a`, `64d29dfcfe9b44aa8003d0c53a1f77cf`, `129de72356c244708122587edc422acb`
- **Result**: [Pooled and per-set test scores of every round-2 variant at its picked thresholds, with the pilot's difference beside round 1's at 0.5](tables/train-backbone-suk-added-test-f1-by-variant.csv)
- **Reading**:
  - **The fixed threshold of 0.5 made almost all of round 1's gap.** At 0.5 the pilot trailed by 4.5 points, interval −7.2 to −2.0 ([F1]); at picked thresholds by 0.2, interval −1.5 to +1.0. The pilot picks 0.30 to 0.40 and SloBERTa 0.45 to 0.55. The pilot's recall rises from 59% to 71% and its precision falls from 83% to 75%, SloBERTa's balance. The two are level on each test set.
  - **The pilot's seeds stop splitting.** Its two weak seeds pick 0.30 and rise from 65.1 and 65.9 to 71.6 and 72.8 ([per run](tables/train-backbone-picked-threshold-by-run.csv)); its standard deviation across seeds falls from 2.9 to 0.9 points.
  - **[C4] is answered: at picked thresholds the pilot sits 0.2 points below SloBERTa zero-shot, with an interval of −1.5 to +1.0.** As a diagnostic it does not move the verdict, and C1 stays undecided at its pre-registered threshold of 0.5.
  - **A pick that fit validation alone would overturn it.** The pilot's validation F1 at its pick, 72.7, sits beside its test F1, 72.9. The choice to pick thresholds came after round 1's test scores, which is why the clause is diagnostic.
- **Implication**: a GLiNER model on the pilot needs its threshold picked on validation; 0.5 suits SloBERTa, not the pilot.
  - [C4]: answered
- **History**:
  - 2026-12-16 (after R2) first version, from the ten round-1 models re-predicted with every span's score kept.

### F8 — After SUK training the pilot loses the persons of SlavicNER · supporting F6

- **Summary**: Trained with SUK, the pilot scores 41.3 points of SlavicNER strict span F1 against SloBERTa's 84.7; zero-shot, at picked thresholds, both scored about 73.
- **Result**: [Strict span F1 per label on the SlavicNER test documents, every round-2 variant](tables/train-backbone-suk-added-slavicner-f1-by-label.csv)
- **Reading**:
  - **Persons account for the drop.** Over its ten seeds the SUK-trained pilot reaches 4.0 points of person F1 on SlavicNER, against SloBERTa's 91.6; zero-shot both reach 80 points. Its locations hold at 87.4, and reach 94.0 under SUK's labels ([F9]). Persons are 3,867 of SlavicNER's 6,823 gold spans.
  - **This qualifies [F6]: the equivalence holds under SUK's label set, not under every prompt.** SlavicNER alone among the test sets is prompted with another label set: event and product in place of miscellaneous and name-derived adjective. ssj500k and Janes-Tag share SUK's labels and show no drop. Every SUK training record carries the same five labels in one order, so the pilot may have tied persons to that prompt. SloBERTa, trained with SUK the same way, keeps 84.7 on SlavicNER, so SUK training alone does not cause the drop.
  - **A re-prediction of SlavicNER under SUK's labels that still missed persons would overturn the prompt reading.** The other explanation, the persons themselves, would then remain: SlavicNER's persons are mostly inflected foreign surnames.
- **Implication**: before the pilot is fine-tuned on one label set and used under another, the label prompt must vary in training or be checked at test.
- **History**:
  - 2026-12-16 (after R2) first version.
  - 2026-12-16 (after R3) the prompt reading tested by [C5]: under SUK's labels the persons return, so its overturn condition did not occur ([F9]).

### F9 — Prompted with SUK's labels, the SUK-trained pilot finds SlavicNER's persons again · supporting F6

- **Summary**: Prompted with SUK's five labels in SUK's order, the SUK-trained pilot reaches 90.2 points of SlavicNER person F1, against 4.0 under SlavicNER's own.
- **Result**: [Person strict span F1 on the SlavicNER test documents for the SUK-trained models under each label list, and the pilot minus SloBERTa under SUK's labels](tables/train-backbone-suk-prompt-slavicner-person-f1-by-variant.csv)
- **Reading**:
  - **The lost persons follow the prompt.** Under SUK's labels the pilot finds 83% of SlavicNER's 3,867 gold persons; under SlavicNER's own it finds 2%. SloBERTa scores 91.6 and 91.7 under the two lists. The pilot's locations and organisations rise too, from 87.4 to 94.0 and from 49.7 to 53.0 ([per label](tables/train-backbone-suk-prompt-slavicner-f1-by-label.csv)). [C5] is answered: as a diagnostic clause it explains [F8] and leaves the verdict to [C3].
  - **Under SlavicNER's labels half of the pilot's seeds never predict the persons.** Even at the 0.05 floor, five of its ten seeds recall under 12% of them, and all but one score them under the threshold ([per model](tables/train-backbone-suk-prompt-slavicner-person-f1-by-run.csv)). Under SUK's labels every seed recalls at least 84% there. The tie to the prompt varies with the seed.
  - **Under SUK's labels the pilot sits 1.6 points below SloBERTa on persons**, with a 95% interval from −3.1 to −0.4 (paired bootstrap). The gap is in recall. One news topic, whose documents repeat names, and five SloBERTa seeds likely make the interval too narrow; persons have no equivalence margin.
  - **Scope.** Both lists are read at round-2 thresholds. SUK's list replaces event and product and swaps location and organisation, so which change restores the persons is open. Events and products cannot be prompted under SUK's list and count as misses.
  - **A second test topic on which the pilot, prompted with SUK's labels, again missed persons would overturn the prompt reading.**
- **Implication**: a backbone fine-tuned on one fixed label list can be tied to it; before the pilot is fine-tuned for a domain, its label lists and their order should vary in training, a fix untested here.
- **History**:
  - 2026-12-16 (after R3) first version.
