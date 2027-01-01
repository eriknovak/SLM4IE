---
title: Does longer ModernBERT pretraining improve Slovene grammar after entity recognition gains diminish?
slug: modernbert-length-tasks
short: Duration across tasks
category: methods
branch: exp/modernbert-length-tasks
base_commit: f1d43f6
status: concluded
kind:
ticket: "#107"
pr: https://github.com/eriknovak/SLM4IE/pull/110
mlflow: http://localhost:5555/#/experiments/23
builds_on: [modernbert-corpus-length-slovenian]
varies: [pretraining-recipes/over-training-small-models]
uses: [encoder-transformers/modernbert, pretraining-recipes/pretrain-then-finetune, subword-tokenizers/byte-level-bpe]
tests: []
evidence:
  F1: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F2: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F3: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F4: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F6: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F7: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F8: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F9: {kind: downstream, measured_on: encoder-transformers/modernbert}
types: [ablation]
concluded: 2027-01-01
---

# Does longer ModernBERT pretraining improve Slovene grammar after entity recognition gains diminish?

The [design](DESIGN.md) describes the checkpoints, splits and scoring.

## Hypothesis

- **Question**: Does longer ModernBERT pretraining improve Slovene grammar after entity recognition gains diminish?
- **Builds on**:
  - `modernbert-corpus-length-slovenian`: masked-token loss kept falling while pooled entity scores stayed similar. Direct tagging and dependency parsing remained untested.
- **Disclosure**: numbers seen: earlier pooled GLiNER results and masked-token losses for the same checkpoints. Before Round 2, Round 1 test scores, the Janes-Tag four-pass seed-1 outlier and the validation-to-test reversal were seen and informed Round 2's rate grid, epoch caps, metrics and split-seed control.
- **Statement**: Extending pretraining from four to six passes improves tagging and parsing while exact entity gains shrink.
- **Rationale**:
  - **The training objective still improved.** Lower masked-token loss may reflect grammatical distinctions that entity boundaries rarely require.
  - **The splits support paired comparisons.** The [scoping table](tables/scoping-splits.csv) counts documents for resampling. Three matched seeds per task expose fine-tuning variability.
- **Predictions**: Compare all pairs on the same documents. Report paired 95% intervals across documents, then across documents and seeds jointly.
  - **C1 · measured — How exact entity F1 changes with training duration**: measures recognition and transfer ([D2]; measured by [M2]).
    - read on SUK and Janes-Tag separately
    - reported as exact and relaxed typed span F1 differences with paired intervals
  - **C2 · measured — How tagging accuracy changes with training duration**: measures grammatical categories ([D2]; measured by [M2]).
    - read on Slovenian-SSJ
    - reported as word accuracy differences with paired intervals and per-tag scores
  - **C3 · measured — How attachment changes with training duration**: measures grammatical relationships ([D2]; measured by [M2]).
    - read on Slovenian-SSJ
    - reported as labeled and unlabeled attachment differences with paired intervals
  - **Q1 · measured — Which measured duration covers every task within one paired standard error**: guides the pretraining schedule ([D3]; measured by [M3]).
    - read on validation scores averaged across matched seeds
    - reported as the shortest common choice or separate choices, with sensitivity to resampling seeds
  - **C4 · measured · R2 — How strict micro, macro and partial entity F1 change across durations after rate tuning**: separates pretraining length from learning-rate mismatch on entities ([D4]; measured by [M2]).
    - read on SUK and Janes-Tag separately across five seeds
    - reported as all pairwise differences in strict micro F1, five-label and three-label (`PER`, `LOC`, `ORG`) macro F1, relaxed F1 and partial F1 with document and independent-seed 95% intervals
  - **C5 · measured · R2 — How tagging micro and macro scores change across durations after rate tuning**: exposes per-tag changes beyond the universal tagging ceiling ([D4]; measured by [M2]).
    - read on Slovenian-SSJ across five seeds
    - reported as all pairwise differences in word accuracy (micro F1), supported-tag macro F1 (tags in at least 10 test documents), full 17-tag macro F1 and per-tag scores with document and independent-seed 95% intervals
  - **C6 · measured · R2 — How labeled and unlabeled attachment change across durations after rate tuning**: tests syntactic gains without learning-rate or epoch-cap bias ([D4]; measured by [M2]).
    - read on Slovenian-SSJ across five seeds
    - reported as all pairwise differences in labeled and unlabeled attachment with document and independent-seed 95% intervals
  - **Q2 · measured · R2 — Which tuned duration leads on validation and whether in-domain test rankings agree**: tests whether rate tuning removes the validation-to-test reversal ([D3], [D4]; measured by [M3]).
    - read on validation one-standard-error retention (excluding `four-pass-control`) beside top-1 and pairwise held-out test rankings on SUK and Slovenian-SSJ
    - reported as the shortest retained validation choice, top-1 validation-to-test agreement, primary 12-pair Holm–Bonferroni sensitivity and the five-seed split control on `four-pass-tuned` across all three tasks
  - **Read beside the clauses, not as clauses**: training curves, per-checkpoint learning-rate sweep tables, checkpoint identity, representable boundaries and runtime estimates.

## Answer

- **Answer**: Fine-tuning changes coincided with larger gains than longer pretraining on SUK entity recognition and parsing [C4], [C6], [F6], [F8], [F9]. Six passes showed a suggestive parsing advantage, but no primary difference survived adjustment and 2.36 passes remained competitive on all validation tasks [C5], [Q2], [F7], [F8], [F9].
- **Limitations**:
  - Shared trajectory — The checkpoints share early training ([D1]). The duration choices ([Q1], [Q2]) cannot generalize across pretraining seeds or tokenizers.
  - Selection — The same validation split selected the encoder rate, epoch and duration ([D3], [M6], [M7]). The intervals in [F6]–[F9] omit uncertainty from repeating selection. Reusing validation scores may overstate performance.
  - Fixed rate in Round 1 — Holding encoder learning rate at 2e-5 ([D2]) slowed adaptation on longer checkpoints, confounding [F1]–[F4] with fine-tuning plasticity ([F5]).
  - Single-seed rate selection — Tuning encoder rates on seed zero ([M6]) picked 1.6e-4 (above the fixed 1e-4 head rate) on six-pass entities and four-pass tagging (by 0.026 points, about seven words), confounding duration with rate choice in [F6] and [F7].
  - Parsing early stopping — Patience five stopped all five four-pass parsing runs at epochs 15 to 24 while four of five six-pass runs trained to epoch 30 ([F8]). The stopping rule [M6] cannot distinguish faster convergence from missed gains.
  - Tagging ceiling — Slovenian-SSJ universal tagging sits near 99.1% accuracy, matching SloBERTa [@ulcar2021sloberta] and leaving about 226 test errors to separate checkpoints ([F2]).

## Findings

### F1 — Entity transfer peaks before the longest schedule · key

- **Summary**: On SUK test, four passes reached 94.90 strict F1 against 94.36 at 2.36 passes and 94.65 at six; Janes-Tag peaked at 24.97.
- **Runs**: `b273b4393f5d46198d3aa735261b2478`, `eada366022704d3c87d30242760f759e`, `86e9d9771a3b4955b8c4850a94209f37`, `ce9029779044428e9e6e3669198dc25e`, `ec7af267f29044cd9a35ea7ac5de69cf`, `dc0bb44a6bb7420fba46497cac6e0434`, `f44a7804bc384a43b3283f24b77dbc97`, `7994c49ceaef433798b24d41a7c330a6`, `574e1f8eb6a94211b061b1e36c0a64da`
- **Result**: [Paired score differences in points with document and joint 95% intervals](tables/difference-by-duration.csv)
- **Reading**:
  - **Four passes led both test sets, while six passes dropped.** [C1] is answered. On SUK, four passes beat 2.36 passes by 0.54 points and six passes still beat 2.36 passes in all three seeds; six minus four spanned −0.94 to +0.44 points. On Janes-Tag, four passes beat 2.36 passes by 3.20 points (21.77 to 24.97) and dropped to 21.02 at six passes (−7.62 to −0.77).
  - **Boundary mismatch and one outlier seed dominate Janes-Tag.** Partial-overlap F1 sat near double strict F1 (44.75, 51.74 and 45.62), showing boundary convention mismatch on social media. Four-pass seed 1 scored 28.95 against 23.45 and 22.50 on seeds 2 and 3 ([scores for each fit](tables/score-by-run.csv)), driving most of the reported drop to six passes.
  - **Per-checkpoint rate tuning and more seeds could change the ranking.** The [change in gain per pass](tables/gain-change-by-task.csv) includes zero on SUK after resampling seeds, and the [seed comparisons](tables/seed-control-by-duration.csv) span 6.45 points at four passes on Janes-Tag.
- **History**:
  - 2026-12-31 Compared all three durations using [scores for each fit](tables/score-by-run.csv).
  - 2026-12-31 Added 2.36-pass test baselines, partial-overlap F1 and the Janes-Tag four-pass seed 1 outlier.

### F2 — Longer training shows no clear tagging gain · key

- **Summary**: Slovenian-SSJ test accuracy was 99.11% at 2.36 passes, 99.11% at four passes and 99.06% at six.
- **Runs**: `390477a300944f15943f37ad38e80a1d`, `9f92fcfd8d6a4b09a86dbc19a11fac30`, `af8f5426ee4d4c47a0fb52c316e81383`, `4da4b3c1aa0f46e68573a1a26d848882`, `a0ed5c5c39444efd98c17e194c8ca519`, `71d38aa976d54aa195e90e1b456536d7`, `5e99931a98064527a8515684d801708a`, `04be0f99367c49f8931a6ca085591362`, `fe5f7e0b70b74ebe971ec15b78243a23`
- **Result**: [Word accuracy and per-tag scores with document coverage and uncertainty](tables/score-by-duration.csv)
- **Reading**:
  - **All three checkpoints sit at a ceiling.** [C2] is answered. The [paired difference](tables/difference-by-duration.csv) between four and six passes spans −0.15 to +0.05 percentage points, and 2.36 and four passes tie on test (99.113% against 99.112%). Only about 226 errors remain in 25,442 test words, matching the 99.1% SloBERTa saturation reported by Ulčar and Robnik-Šikonja [@ulcar2021sloberta].
  - **Macro tagging and sparse tags remain unmeasured.** Only one test document contains interjections, and high-frequency closed classes mask errors on proper nouns and unknown tokens.
- **History**:
  - 2026-12-31 Measured all syntactic words, including punctuation.
  - 2026-12-31 Added 2.36-pass test baseline and noted the 99.1% universal tagging ceiling against SloBERTa.

### F3 — Longer training shows no clear attachment gain · key

- **Summary**: Slovenian-SSJ test labeled attachment was 94.28% at 2.36 passes, 94.31% at four passes and 94.17% at six.
- **Runs**: `22f3430c9de6402d848a7df84d632d48`, `def39b8ed7db40338883ca71e30a7831`, `a1c73a05ea1344b79c481daef1e7df5f`, `7de31511003a4417843015dbe774be9f`, `42ab56a658174564b78067b176929d62`, `29b485dac18f414b8499e9e808bab264`, `839f2ce05ef1491a9824fdeef0608878`, `16e55e043f104a47a52b5b3a3a2399a6`, `7006bdb5a3fd4825b089ed7562e45165`
- **Result**: [Labeled and unlabeled attachment differences by duration and seed](tables/difference-by-duration.csv)
- **Reading**:
  - **Four passes edged past 2.36 passes on test, while six passes trailed in every seed.** [C3] is answered. Six minus four spans −0.46 to +0.12 percentage points across documents and seeds. Validation showed the opposite order, with 2.36 passes beating four passes by 0.22 points.
  - **Unlabeled attachment shows the same pattern.** [Unlabeled attachment](tables/score-by-duration.csv) was 95.62% at 2.36 passes, 95.68% at four passes and 95.59% at six, with all paired joint intervals including zero.
- **History**:
  - 2026-12-31 Scored each predicted tree against the same base relations.
  - 2026-12-31 Added 2.36-pass test baseline and noted the validation-to-test rank reversal.

### F4 — The shortest schedule leads every validation task · key

- **Summary**: Validation selected 2.36 passes under both uncertainty methods. Four passes led on entity and parsing tests.
- **Runs**: `b273b4393f5d46198d3aa735261b2478`, `eada366022704d3c87d30242760f759e`, `86e9d9771a3b4955b8c4850a94209f37`, `ce9029779044428e9e6e3669198dc25e`, `ec7af267f29044cd9a35ea7ac5de69cf`, `dc0bb44a6bb7420fba46497cac6e0434`, `f44a7804bc384a43b3283f24b77dbc97`, `7994c49ceaef433798b24d41a7c330a6`, `574e1f8eb6a94211b061b1e36c0a64da`, `390477a300944f15943f37ad38e80a1d`, `9f92fcfd8d6a4b09a86dbc19a11fac30`, `af8f5426ee4d4c47a0fb52c316e81383`, `4da4b3c1aa0f46e68573a1a26d848882`, `a0ed5c5c39444efd98c17e194c8ca519`, `71d38aa976d54aa195e90e1b456536d7`, `5e99931a98064527a8515684d801708a`, `04be0f99367c49f8931a6ca085591362`, `fe5f7e0b70b74ebe971ec15b78243a23`, `22f3430c9de6402d848a7df84d632d48`, `def39b8ed7db40338883ca71e30a7831`, `a1c73a05ea1344b79c481daef1e7df5f`, `7de31511003a4417843015dbe774be9f`, `42ab56a658174564b78067b176929d62`, `29b485dac18f414b8499e9e808bab264`, `839f2ce05ef1491a9824fdeef0608878`, `16e55e043f104a47a52b5b3a3a2399a6`, `7006bdb5a3fd4825b089ed7562e45165`
- **Result**: [Shortest duration by task and across tasks under both resampling methods](tables/recommendation-by-task.csv)
- **Reading**:
  - **Rankings differed on two tasks.** [Q1] is answered. The [one standard error rule](tables/retention-by-duration.csv) retained only 2.36 passes on tagging and parsing validation. The shortest duration led tagging on both splits. Its test accuracy was 99.113% against 99.112% at four passes ([F2]).
  - **Adaptation speed and three-seed resampling weaken the validation choice.** Longer checkpoints adapted slower at the fixed 2e-5 encoder rate ([F5]). Resampling only three matched seeds underestimates seed spread and assumes pairing across checkpoints.
  - **Per-checkpoint rate tuning with five independent seeds would test whether validation and test align.**
- **Implication**: Do not adopt 2.36 passes from Round 1 validation alone; pivot to Round 2 with per-checkpoint rate tuning and five seeds ([F5]).
- **History**:
  - 2026-12-31 Reproduced the validation decision after scoring the held-out documents.
  - 2026-12-31 Qualified the validation selection against held-out test rankings and replaced the 2.36-pass recommendation with a Round 2 pivot.
  - 2026-12-31 Used unrounded test scores to distinguish the tagging ranks.

### F5 — Longer pretraining slows fine-tuning adaptation under one encoder rate · supporting F4

- **Summary**: At a common 2e-5 encoder rate, epoch-one validation fell monotonically from 2.36 to six passes on every task.
- **Result**: [Epoch-one validation, peak epoch and training loss for every tracked fit](tables/training-curves-by-run.csv)
- **Reading**:
  - **Longer checkpoints adapted slower on every task.** Mean epoch-one validation fell from 81.37% to 71.25% to 68.95% on entity recognition, from 80.55% to 77.31% to 76.26% on parsing, and from 98.71% to 98.55% to 98.38% on tagging. Training loss stayed higher at six passes across epochs.
  - **Fixed-rate fine-tuning confounds [F4] and [F1]–[F3].** Five of nine entity fits peaked at epochs 9–10 of 10 and five of nine parsing fits peaked at epochs 17–20 of 20. The parent experiment's sweep picked 4e-5 and showed steeper drops for six passes at lower rates.
  - **Sweeping encoder learning rates per checkpoint with higher epoch caps will separate pretraining quality from plasticity.**
- **Implication**: Round 2 sweeps encoder learning rates per checkpoint and task, raises entity and parsing epoch caps, and runs five seeds.
- **History**:
  - 2026-12-31 Extracted epoch histories for all 27 tracked runs from MLflow.

### F6 — Tuned entity scores change little beyond four passes · key

- **Summary**: SUK exact F1 rose from 95.41 (2.36 passes) to 95.79 (four) and 95.94 (six). Janes-Tag moved from 22.92 to 22.44 and 22.35.
- **Runs**: `328b57d249904886b622631e78d38537`, `d0cec890c80e4fb39454101b3f2654ee`, `ef35926f184e4af284eb59d62947dcee`, `99c0543010204ebdbfe23610eb575f26`, `c69f5c7624bc4412943639bdfc003bf1`, `c3e712f828a7407fbbe83acfe45fa7be`, `f41e7cce7815479d8b3aa0ce5dfc2222`, `b884025294ff43e485ebbaf8d0d8b91c`, `f0427c36668e43419f756c7c420bb93a`, `052eba49a88745fc802d5e3485a5ac51`, `b8c6335bc83b4616b1cfd0919bea6491`, `1e16b094f6a840309e6c5253a7776e7b`, `afc056db92b349879708a7e23fa49712`, `bb4f06ede7a441f2b7923a192201ffcb`, `e44263c69e134c45930fd668b353aef6`
- **Result**: [Tuned entity scores, label support and macro averages](tables/r2-score-by-duration.csv)
- **Reading**:
  - **The earlier transfer drop did not recur, while SUK rose from 2.36 to six passes.** [C4] is answered. On SUK, six passes beat 2.36 passes by 0.54 points (`+0.003` to `+1.12` unadjusted, p = 0.048, Holm p = 0.532 in [paired differences](tables/r2-difference-by-duration.csv)). Six minus four spans −0.29 to +0.61 points on SUK and −2.46 to +2.07 on Janes-Tag.
  - **Giving labels equal weight leaves the difference uncertain.** Both macro intervals include zero on both datasets. Only five Janes-Tag documents contain [derived person names](tables/r2-label-counts-by-split.csv). More examples could change their contribution.
  - **Partial overlap fell at six passes, confounded with rate choice.** Janes-Tag partial F1 dropped from 54.78 at 2.36 passes to 48.74 at six (−10.43 to −1.76 points, unadjusted p = 0.0054). Six passes hit the top of the [sweep grid](tables/r2-sweep-by-rate.csv) at 1.6e-4, above the fixed 1e-4 head rate, so higher-rate overfitting cannot be separated from pretraining length. This secondary comparison is exploratory.
- **History**:
  - 2027-01-01 Compared [individual runs](tables/r2-score-by-run.csv) after rate selection. The [boundary audit](tables/r2-boundary-alignment-by-split.csv) retains all references.
  - 2027-01-01 Added 2.36-pass baselines, the six-minus-2.36 SUK comparison and the 1.6e-4 grid-edge rate confound.
  - 2027-01-01 Marked partial overlap as exploratory outside the twelve primary comparisons.

### F7 — Tuned tagging accuracy remains near its ceiling · key

- **Summary**: Slovenian-SSJ test accuracy was 99.153% at 2.36 passes, 99.107% at four and 99.142% at six. Supported-tag macro F1 was 97.15, 96.95 and 97.06.
- **Runs**: `20c1133819264002b8e3add6e1dc5942`, `3775f4b8935b46e09554d5e64b8c8d14`, `997104525a4c477bbb10245bfb702f42`, `4f3cd8da75074539ab7016851fbd186e`, `13d9adad25d54d328046f20e25549bbe`, `571c1cc80ac0451d8e6a7d1a0ebd654d`, `4be6d63c4da04ff0aacc50198823cd34`, `15e6097751e64b508a58dc97654ffdd0`, `f440f84a0be045618b12c68d64a58c26`, `32e200dfcc2a41be896b515b65617513`, `52643701799c47fbbf044618cc101e73`, `b184c54d98c3414b9d4c0a67ecb0c2ac`, `eaf69a56b687448ca7291bb50b224fab`, `4bdf6ee1b74a4a30a1834859e456b50f`, `fb40998a754f4f0fb66ee68ad3645755`
- **Result**: [Per-tag and macro scores with valid resampling counts](tables/r2-score-by-duration.csv)
- **Reading**:
  - **Neither overall measure resolves a gain.** [C5] is answered. The [independent-seed intervals](tables/r2-difference-by-duration.csv) span −0.05 to +0.13 percentage points for accuracy and −0.27 to +0.56 points for supported-tag macro F1 between four and six passes.
  - **Single-seed rate selection confounds the dip at four passes.** Four passes picked 1.6e-4 over 8e-5 on seed zero by 0.026 points (about seven words) in the [rate sweep](tables/r2-sweep-by-rate.csv), then finished last across five test seeds while 2.36 and six passes used 8e-5.
  - **Individual tag differences are exploratory.** The 102 [test comparisons by tag](tables/r2-difference-by-duration.csv) use unadjusted p-values. Proper-noun F1 (48 documents) dropped from 95.09% at 2.36 passes to 94.25% at four (p = 0.048) and 94.37% at six (p = 0.054, observed seed ranges did not overlap). Particle accuracy (50 documents) rose at six passes by 0.58 points over 2.36 (p = 0.009) and 0.33 over four (p = 0.031). Macro F1 across all 17 tags fell from 97.08 to 96.71. Only 6,301 of 10,000 draws contained every tag because interjections occurred in one document.
- **History**:
  - 2027-01-01 The supported average gives equal weight to the 15 tags present in at least ten test documents.
  - 2027-01-01 Added 2.36-pass baselines, per-tag proper-noun and particle shifts, and the four-pass 1.6e-4 rate confound.
  - 2027-01-01 Distinguished exploratory tag tests and conditional intervals from the primary comparison.

### F8 — Tuned parsing gains depend on comparison adjustment · key

- **Summary**: Labeled attachment was 94.89% (2.36 passes), 94.85% (four) and 95.13% (six). Six minus four spanned +0.04 to +0.50 points unadjusted.
- **Runs**: `ff3a77e2fe024bc987a4430e78938c28`, `3fd4014c6a994def9b9f36af8af670f4`, `66253ede1a3547bb9c8364f1411ccf8a`, `fe17892ac76a4bb1ae62f428d0db31f7`, `0b334eb5a546492892d432c053bff619`, `ee28687ca5254a55814bb598c4e19e54`, `440cb657cf764d7cb2c141b98413837f`, `ee3ab4d7ecd44f1196eb5a6f713d5c68`, `27640d75038d460681e0c649975ff4ed`, `cf8fe0f5ef90436ba41e9225d72318e5`, `54eb2906c8384e3da6fec1c62fd36d44`, `960d6d021c874ac09caee851159c54b6`, `d1bc7e64afbd4fcb9d376d7d40130457`, `787095cbc4c5475091272388f5c3d1c9`, `afcf4e3e6dea42e384e58c98f4716eca`
- **Result**: [Attachment differences with paired documents, independent seeds and adjustment across primary comparisons](tables/r2-difference-by-duration.csv)
- **Reading**:
  - **The gain is suggestive.** [C6] is answered. The Holm adjustment across twelve primary comparisons gives p = 0.286. The simultaneous interval spans −0.08 to +0.62 percentage points.
  - **The comparison depends on the reference.** Six passes against 2.36 gives an interval from −0.03 to +0.53 points. [Unlabeled attachment](tables/r2-score-by-duration.csv) rose from 96.05% at 2.36 passes and 96.10% at four to 96.28% at six. All independent-seed intervals included zero. Document-only intervals excluded zero for both six-pass comparisons.
  - **The observed gap varies across seed groups.** All five four-pass fits stopped at epochs 15 to 24 while four of five six-pass fits reached epoch 30, with one peaking there ([training curves](tables/r2-training-curves-by-run.csv)). Four-pass [control seeds](tables/r2-control-by-task.csv) reached 94.92% test labeled attachment against 94.85% for seeds one to five, shrinking six minus four from 0.28 to 0.21 points. Earlier stopping could reflect faster convergence. These fits cannot establish whether stopping hurt accuracy.
- **History**:
  - 2027-01-01 Compared tuned models on the same [document splits](tables/r2-ssj-overlap-by-split.csv).
  - 2027-01-01 Added 2.36-pass baseline, four-pass early-stopping epochs and split-seed control comparison.
  - 2027-01-01 Separated observed seed variation from possible effects of stopping. Clarified which unlabeled attachment intervals included zero.

### F9 — The longest schedule leads validation but the shortest qualifies · key

- **Summary**: Six passes led all three validation means. Both uncertainty estimates retained 2.36 passes across all tasks.
- **Runs**: `328b57d249904886b622631e78d38537`, `d0cec890c80e4fb39454101b3f2654ee`, `ef35926f184e4af284eb59d62947dcee`, `99c0543010204ebdbfe23610eb575f26`, `c69f5c7624bc4412943639bdfc003bf1`, `c3e712f828a7407fbbe83acfe45fa7be`, `f41e7cce7815479d8b3aa0ce5dfc2222`, `b884025294ff43e485ebbaf8d0d8b91c`, `f0427c36668e43419f756c7c420bb93a`, `052eba49a88745fc802d5e3485a5ac51`, `b8c6335bc83b4616b1cfd0919bea6491`, `1e16b094f6a840309e6c5253a7776e7b`, `afc056db92b349879708a7e23fa49712`, `bb4f06ede7a441f2b7923a192201ffcb`, `e44263c69e134c45930fd668b353aef6`, `e28f891efcb6407cbfd27960bb4dfa9f`, `2c45bb7829e241adac10404151548732`, `232e7713db1044f69439d0e634db1bb9`, `9a602935cb7f4d4b8ab713ec40b65788`, `2812b53b74ce4c3dabbcaf8661abda9c`, `20c1133819264002b8e3add6e1dc5942`, `3775f4b8935b46e09554d5e64b8c8d14`, `997104525a4c477bbb10245bfb702f42`, `4f3cd8da75074539ab7016851fbd186e`, `13d9adad25d54d328046f20e25549bbe`, `571c1cc80ac0451d8e6a7d1a0ebd654d`, `4be6d63c4da04ff0aacc50198823cd34`, `15e6097751e64b508a58dc97654ffdd0`, `f440f84a0be045618b12c68d64a58c26`, `32e200dfcc2a41be896b515b65617513`, `52643701799c47fbbf044618cc101e73`, `b184c54d98c3414b9d4c0a67ecb0c2ac`, `eaf69a56b687448ca7291bb50b224fab`, `4bdf6ee1b74a4a30a1834859e456b50f`, `fb40998a754f4f0fb66ee68ad3645755`, `74ab74d18d4b494f9dbc27c2401cd5c9`, `b96c8506591a4b728b3199d766a10bac`, `bc66f0bec80440d7b43945d5109ff95e`, `11267b039f574ef288f413028d3073be`, `97524834df7a4357bcb533aaa8a15982`, `ff3a77e2fe024bc987a4430e78938c28`, `3fd4014c6a994def9b9f36af8af670f4`, `66253ede1a3547bb9c8364f1411ccf8a`, `fe17892ac76a4bb1ae62f428d0db31f7`, `0b334eb5a546492892d432c053bff619`, `ee28687ca5254a55814bb598c4e19e54`, `440cb657cf764d7cb2c141b98413837f`, `ee3ab4d7ecd44f1196eb5a6f713d5c68`, `27640d75038d460681e0c649975ff4ed`, `cf8fe0f5ef90436ba41e9225d72318e5`, `54eb2906c8384e3da6fec1c62fd36d44`, `960d6d021c874ac09caee851159c54b6`, `d1bc7e64afbd4fcb9d376d7d40130457`, `787095cbc4c5475091272388f5c3d1c9`, `afcf4e3e6dea42e384e58c98f4716eca`, `69529fc015714c6e9ff706467debcbf0`, `91e70ce69d8443178f5c8c25b2102f3b`, `270d6881b02c43be872c268ddd31345f`, `6ec9ce403c904d7b90ee9a907153655e`, `c80ca29d3b2b4c70bbdc6187391fa7be`
- **Result**: [Validation leaders, shortest retained schedules and test leaders](tables/r2-validation-test-agreement-by-task.csv)
- **Reading**:
  - **Validation and test leaders agreed on two tasks.** [Q2] is answered. Six passes led on SUK and parsing, winning [73.4% of SUK and 94.6% of parsing test resamples](tables/r2-rank-frequency-by-duration.csv). The shortest checkpoint led tagging on test.
  - **Validation gaps were too small to exclude the cheapest checkpoint.** Six minus 2.36 passes was 0.01 to 0.06 points on validation against 0.24 points on parsing test, so 2.36 passes stayed [within one standard error](tables/r2-retention-by-duration.csv) of each leader and won the [common choice](tables/r2-recommendation-by-task.csv). This rule favors lower cost without establishing equivalence.
  - **Resampling documents alone understated uncertainty here.** All 25 [control intervals with independent seeds](tables/r2-control-by-task.csv) included zero. Document-only intervals excluded zero for Janes-Tag macro F1 across five labels (+0.15 to +5.05) and three core labels (+0.24 to +3.14). These related controls cannot establish calibration. No primary difference survived the [Holm adjustment](tables/r2-difference-by-duration.csv).
  - **The ranking depends on fine-tuning.** At each checkpoint, observed changes between rounds exceeded the tuned duration spread for SUK and parsing ([F10], [test means](tables/recipe-gains-by-duration.csv)). Repeating [rate selection](tables/r2-sweep-by-rate.csv) with another seed could change the ordering.
- **History**:
  - 2027-01-01 Compared the combined recipe against the earlier ranking [F4]. Learning rates, epoch limits, patience and seed count changed together.
  - 2027-01-01 Added SUK test rank share, validation-versus-test gap scale and document-only false positives on the split-seed control.
  - 2027-01-01 Reported both control exceptions and checked changes between rounds on shared seeds.

### F10 — Observed differences between rounds exceed tuned duration differences · supporting F9

- **Summary**: At each duration, SUK exact F1 rose by 0.89–1.29 points between rounds. Parsing labeled attachment rose by 0.54–0.96 points.
- **Result**: [Test means and differences by checkpoint using all seeds and shared seed IDs](tables/recipe-gains-by-duration.csv)
- **Reading**:
  - **Both tasks scored higher in the tuned round.** Moving from fixed 2e-5 ([F1], [F3]) to tuned rates and raised epoch caps ([F6], [F8]) lifted SUK strict F1 from 94.36, 94.90 and 94.65 to 95.41, 95.79 and 95.94. Parsing labeled attachment rose from 94.28%, 94.31% and 94.17% to 94.89%, 94.85% and 95.13%.
  - **The largest tuned duration differences were smaller.** SUK spanned 0.54 points from 2.36 to six passes. Parsing spanned 0.28 points from four to six passes and rose 0.24 points from 2.36 to six.
  - **Restricting both rounds to seeds 1–3 preserves the pattern.** SUK gains ranged from 0.95 to 1.25 points. Parsing gains ranged from 0.55 to 0.97 points. These are descriptive comparisons.
  - **Combined recipe changes limit attribution.** Rates, epoch caps, patience and seed count changed together between rounds, and single-seed tuning picked 1.6e-4 on two of nine cells ([sweep scores](tables/r2-sweep-by-rate.csv)); multi-seed tuning could shift individual rankings.
- **History**:
  - 2027-01-01 Compared Round 1 fixed-rate test scores against Round 2 tuned test scores from the verified clause readings.
  - 2027-01-01 Corrected the parsing reference and compared the same three seed IDs across rounds.
