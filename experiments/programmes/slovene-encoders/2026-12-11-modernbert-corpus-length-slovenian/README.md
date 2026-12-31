---
title: Does ModernBERT-base pretrained longer on the rebuilt Slovene corpus make a better GLiNER backbone than the pilot, and do six passes beat four?
slug: modernbert-corpus-length-slovenian
short: ModernBERT corpus and length
category: methods
branch: exp/modernbert-corpus-length-slovenian
base_commit: 6e9a993
status: concluded
kind:
ticket: "#103"
pr: https://github.com/eriknovak/SLM4IE/pull/109
mlflow: http://localhost:5555/#/experiments/22
builds_on: [modernbert-pilot-slovenian, modernbert-gliner-slovenian]
varies: [pretraining-recipes/over-training-small-models]
uses: [encoder-transformers/modernbert, subword-tokenizers/byte-level-bpe]
tests: []
evidence:
  F1: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F2: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F3: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F4: {kind: direct}
  F5: {kind: direct}
  F6: {kind: downstream, measured_on: encoder-transformers/modernbert}
  F8: {kind: downstream, measured_on: encoder-transformers/modernbert}
types: [baseline]
concluded: 2026-12-31
---

# Does ModernBERT-base pretrained longer on the rebuilt Slovene corpus make a better GLiNER backbone than the pilot, and do six passes beat four?

How it was built and measured (rounds, design, datasets, methods, decisions,
reproduce) is in [DESIGN.md](DESIGN.md).

## Hypothesis

- **Question**: When ModernBERT-base is pretrained for six passes over the rebuilt Slovene corpus, does it make a better zero-shot GLiNER backbone than the pilot model, and does it beat the same run stopped at four passes?
- **Builds on**:
  - `modernbert-pilot-slovenian`: the pilot's validation loss still fell over its fourth pass, beyond the noise band, so a longer run might help; it was never scored on a downstream task, and it trained on the corpus before the looser filters.
  - `modernbert-gliner-slovenian`: it scored the pilot as a GLiNER backbone on the same test documents. At the fixed threshold of 0.5 the pilot trailed SloBERTa by 4.5 points of strict span F1; at thresholds picked on validation the two tied, 72.9 against 73.1 [modernbert-gliner-slovenian:F7]. It left open whether a longer run or another corpus moves the pilot's score, and its study picked the GLiNER settings this experiment reuses.
- **Disclosure**: numbers seen: the pilot reached a validation loss of 0.987 and 78.1% masked-token accuracy on the old validation split. The pilot's GLiNER score was seen after the plan was approved: 72.9 points of pooled test strict span F1 at thresholds picked on validation, 68.6 at 0.5, with seeds 0 to 4 on the training host [modernbert-gliner-slovenian:F7]. No checkpoint of the new run exists, so no score of the new model has been seen.
- **Statement**: Pretrained for six passes over the rebuilt corpus with the pilot's recipe, ModernBERT-base scores higher than the pilot as a zero-shot GLiNER backbone by more than the margin set from the measured interval width of strict span F1, and higher than the same run decayed at four passes by more than that margin.
- **Rationale**:
  - **The pilot was still improving when it stopped.** Its validation loss fell by 0.016 over the fourth pass at constant learning rate, more than the 0.011 width of the bootstrap interval of its final loss [modernbert-pilot-slovenian:F1].
  - **The rebuilt corpus holds more text, and more of it edited.** The looser per-source filters kept 32.0 million documents and 10.1 billion words, against 22.8 million and 6.6 billion, and most of the added text is academic, medical and edited prose the old filters dropped.
  - **Repeated passes return less each time.** Muennighoff et al. found up to about four passes over the same data almost as useful as new data, and less after; six passes over a corpus 1.5 times larger still sees each document fewer times per new token than more passes over the old one.
  - **The data can carry the comparisons, by the counts on disk.** The pooled test splits hold 530 documents. On them, the paired interval between two encoders was 3.8 to 4.3 points wide, mostly from resampling documents, since seeds varied by only 0.4 to 0.7 points; the margin is therefore set from a measured width before the clauses freeze ([D6]). Pretraining costs about 247 GPU-hours at the 28.4 billion training tokens per pass the conversion counted, and the backbone runs about 30, as the pilot's settings study is reused ([D3]) ([scoping table](tables/scoping-pretraining-budget.csv)).
- **Predictions**: Every clause is read on the pooled test documents of `ner/ssj500k` and `ner/suk`, cut into the benchmark's sentence windows, with fixed label strings as prompts, as the backbone experiment of the zero-shot extraction programme scored them. Each checkpoint trains a GLiNER model on English Pile-NER over five seeds, at the settings the pilot's study picked in modernbert-gliner-slovenian ([D3]). Each run predicts at the threshold that scores the highest pooled strict span F1 on the ssj500k and SUK validation documents ([D7]). Intervals are 95% paired bootstraps over test documents and seeds; they do not cover the spread between pretraining runs, since each corpus has one run.
  - **C1 — the six-pass model against the pilot on strict span F1**: better if the interval of the difference lies above +Δ; worse if it lies below −Δ, Δ = 1.5 points, the margin set from the measured interval width — equivalent inside ±Δ, undecided when it straddles; better means the new model replaces the pilot ([D3], [D6]; measured by [M4]).
  - **C2 — the six-pass model against the four-pass branch on strict span F1**: better if the interval of the difference lies above +Δ; worse if it lies below −Δ, Δ = 1.5 points, the margin set from the measured interval width — equivalent inside ±Δ, undecided when it straddles; better means the full-scale run plans more than four passes ([D2], [D3], [D6]; measured by [M4]).
  - **C3 — the pilot-length branch against the pilot on strict span F1**: better if the interval of the difference lies above +Δ; worse if it lies below −Δ, Δ = 1.5 points, the margin set from the measured interval width — equivalent inside ±Δ, undecided when it straddles; it says how much of any gain comes from the corpus alone, at the pilot's training length ([D2], [D3], [D6]; measured by [M4]).
  - **Q1 · measured — How masked-token loss falls with tokens on each corpus**: read on a figure of validation loss on the new validation split against tokens seen, the constant-rate curve with the three decayed checkpoints and the pilot marked; reported as each decayed checkpoint's and the pilot's loss, all scored through the exported model, with a 95% bootstrap interval over validation documents, overall and per source for sources with at least 100 validation documents; the curve itself comes from the training log ([D4]; measured by [M3]).
  - **Q2 · measured — Whether the longer run stays stable**: read on the training-dynamics figure of training loss and gradient norm against tokens seen, per-bin maxima beside means; reported as the count of spikes by the pilot's rule over the main run and each branch, batches logged twice after a resume counted once, and the gradient norm's range after warmup ([D1]; measured by [M5]).
  - **C4 · R2 — `six-pass-suk` against `pilot-suk` on pooled strict span F1 after Slovene-only SUK training**: decides whether longer pretraining on the rebuilt corpus beats the pilot on Slovene supervision ([D8]; measured by [M6]).
    - better if the 95% paired interval lies above +1.0 point
    - worse if it lies below −1.0 point
    - otherwise equivalent inside ±1.0 point, undecided when it straddles a bound
  - **C5 · R2 — `six-pass-suk` against `four-pass-suk` on pooled strict span F1 after Slovene-only SUK training**: decides whether six passes beat four once each checkpoint uses its swept encoder learning rate ([D8]; measured by [M6]).
    - better if the 95% paired interval lies above +1.0 point
    - worse if it lies below −1.0 point
    - otherwise equivalent inside ±1.0 point, undecided when it straddles a bound
  - **C6 · R2 — `pilot-length-suk` against `pilot-suk` on pooled strict span F1 after Slovene-only SUK training**: isolates the rebuilt corpus at the pilot's token budget on Slovene supervision ([D8]; measured by [M6]).
    - better if the 95% paired interval lies above +1.0 point
    - worse if it lies below −1.0 point
    - otherwise equivalent inside ±1.0 point, undecided when it straddles a bound
  - **C7 · R2 — `four-pass-suk` against `pilot-length-suk` on pooled strict span F1 after Slovene-only SUK training**: tests whether extending pretraining from 2.4 passes to four passes pays on the rebuilt corpus ([D8]; measured by [M6]).
    - better if the 95% paired interval lies above +1.0 point
    - worse if it lies below −1.0 point
    - otherwise equivalent inside ±1.0 point, undecided when it straddles a bound
  - **C8 · R2 — `pilot-suk` seeds 6–10 against `pilot-suk` seeds 1–5 on pooled strict span F1**: no-effect control verifying that seed noise and threshold selection stay inside the margin ([D8]; measured by [M6]).
    - equivalent if the 95% paired interval lies inside ±1.0 point
    - better or worse if it lies outside ±1.0 point (control failure)
    - otherwise undecided when it straddles a bound
  - **C9 · measured · R3 — How SlavicNER, ssj500k and SUK shared-label F1 and confusion rates change across prompt order and label inventory**: separates prompt-order overfitting from label competition and domain shift ([D9]; measured by [M7]).
    - read on the 2×2 factorial tables of shared-label (`PER`, `LOC`, `ORG`) F1, dataset-matched per-label F1, full confusion matrices (including `unmatched`) and per-seed collapse counts across all four checkpoints at fixed Round 2 thresholds, 0.5 and 0.05-floor recall
    - reported as per-checkpoint means, medians, ranges, seed-paired within-checkpoint contrasts, Holm–Bonferroni primary SlavicNER `LOC`/`ORG` intervals, `six-pass` minus `pilot` intervals and the `pilot-suk` split-seed control (seeds 6–10 minus 1–5), noting single pretraining runs per corpus
  - **Read beside the clauses, not as clauses**: the four-pass branch against the pilot; every checkpoint's strict span F1 per test set, and at the fixed threshold of 0.5; the pilot's score here beside its 72.9 points in modernbert-gliner-slovenian, and SloBERTa's 73.1 there; the pilot's and the new model's masked-token loss on the old validation split; [tokens per word](tables/tokens-per-word-by-source.csv) of the tokenizer on each source of the new corpus; the count of pilot training documents in the new validation split, expected 0; the count of test documents that share a run of 16 alphanumeric tokens (originally 32 tokens; updated across all four NER sets in [F1], [M6]) with the old and with the new training split; throughput, GPU use and wall-clock hours.

## Answer

- **Answer**: Extending ModernBERT-base pretraining on the rebuilt Slovene corpus from four to six passes lowered masked-token loss ([Q1], [F4]). We compared GLiNER span F1 on the pooled ssj500k and SUK test sets. After Slovene SUK training, six passes were equivalent to both the original pilot and four passes within ±1.0 F1 point ([C4], [C5], [F6]). After English training, four and six passes were equivalent within ±1.5 F1 points ([C2], [F2]). The same margin held when comparing corpora at matched training length ([C3], [F3]). The English zero-shot comparison between six passes and the original pilot remained inconclusive ([C1], [F1]). Restoring the training label order removed the apparent SlavicNER drop along the rebuilt run ([C9], [F8]).
- **Caveat**: Round 1 reused the pilot’s English fine-tuning settings for all checkpoints. Some longer-pretrained checkpoints showed loss spikes during fine-tuning ([D3], [F2]). In Round 2, SUK accounted for 4,304 of 5,335 pooled mentions, with F1 between 96.46 and 96.74 ([F6]).
- **Limitations**: One pretraining run per corpus with branched decays leaves pretraining-seed variance unmeasured ([D2], [F1]–[F6], [F8]); 1,096 early pretraining batches lack logs, leaving Q2 unanswered in full ([M5], [F5]); three near-duplicate news articles span the locked `ner/suk` splits ([M6], [F6]); Round 3 re-predicted one news topic (`ner/slavicner`) at fixed Round 2 thresholds without testing shuffled-prompt training ([D9], [F8]).

## Findings

### F1 — Longer pretraining gives no clear advantage over the pilot · key

- **Summary**: The six-pass model scored 72.53 against the pilot’s 73.12 on pooled test strict span F1.
- **Runs**: `84cea919ed32497b956b51a3c1e27064`, `6a6bbe472ca244faa8af6cd9f3ecd5d4`, `f8c0b0885df446598c865080904322aa`, `a5c85ebde32745d68967598bfdfbcc90`, `d7c17e099a7f4b4387c286ab498957bc`, `4a70b878734647a4984e9381e3ff0a8f`, `20c550596b9c4a3088887fd5eddd2a66`, `7582e3e5d582453794210c68a332f465`, `7b27e982e73145aebd1d5343a12b3268`, `8d0f1df4a217458e8aa4128bfad8a7b0`
- **Result**: [Mean strict span F1 across all four test sets, precision, recall and paired differences with 95% intervals](tables/train-backbone-f1-by-variant.csv)
- **Reading**:
  - **The pilot scored higher on both pooled test sets and on SlavicNER.** Six passes scored lowest across all four test sets pooled (68.69 against 69.85), and four passes also trailed the pilot at 72.38. Here the pilot’s 73.12 supports [modernbert-gliner-slovenian:F7], sitting level with SloBERTa’s 73.1 there at thresholds picked on validation ([D7]).
  - **The comparison with the pilot [C1] is undecided.** The interval for six passes minus pilot spans −1.84 to +0.67 points, excluding a gain beyond the 1.5-point calibrated margin ([D6]) while allowing a loss beyond it. Three of six-pass’s five seeds spiked in training loss during English GLiNER fine-tuning at the pilot’s learning rate, confounding the gap with fine-tuning mismatch ([F2]).
  - **Per-checkpoint learning-rate tuning would separate backbone quality from optimization mismatch.** Round 2 tests Slovene-supervised extraction directly while leaving English-to-Slovene zero-shot transfer at per-checkpoint rates open. Resampling documents and seeds leaves pretraining-seed variance unmeasured. Punctuation-normalized 16-token passages shared with unlabelled pretraining text occur in 226 of 530 pooled test documents for the rebuilt corpus (83 of 88 ssj500k, 143 of 442 SUK) against 195 for the pilot (67 and 128), plus 135 and 134 of 138 SlavicNER documents ([shared passages](tables/test-documents-in-train-by-corpus.csv)).
- **Implication**: Round R2 sweeps encoder learning rates on Slovene-only SUK supervision before deciding whether the pilot stays ([D8]).
- **History**:
  - 2026-12-30 First comparison from the [seeded predictions](tables/train-backbone-f1-by-run.csv).
  - 2026-12-30 Added Janes-Tag, SlavicNER and all-four-set scores, pilot reference against modernbert-gliner-slovenian:F7, and the GLiNER training-loss instability caveat.
  - 2026-12-30 Updated shared-passage counts after normalizing punctuation spacing and adding Janes-Tag and SlavicNER.
  - 2026-12-31 Clarified that Round 2 tests Slovene-supervised extraction rather than English-to-Slovene transfer at per-checkpoint rates.

### F2 — Extra passes leave entity recognition within the equivalence margin · key

- **Summary**: Pooled strict span F1 rose from 72.38 after four passes to 72.53 after six, while both trailed 2.4 passes.
- **Runs**: `aa2a1e73f40d4bfeb727af570d915421`, `023a089ef2804e998f84cf45376fda75`, `101e2c712f2643ee9e35f6b2802511cc`, `a1d4ba2bf4ea479da7f52d867535aabf`, `eceb24f11b784794a1b39c06acc1a02c`, `4a70b878734647a4984e9381e3ff0a8f`, `20c550596b9c4a3088887fd5eddd2a66`, `7582e3e5d582453794210c68a332f465`, `7b27e982e73145aebd1d5343a12b3268`, `8d0f1df4a217458e8aa4128bfad8a7b0`
- **Result**: [Entity recognition after English fine-tuning, comparing the original pilot with 2.4, 4 and 6 passes on the rebuilt corpus](tables/train-backbone-f1-by-variant.csv)
- **Reading**:
  - **The shortest rebuilt checkpoint outscored both longer runs.** The rebuilt model at 2.4 passes led four and six passes on validation F1 (73.43 against 72.30 and 72.03), pooled test F1 (73.02), fixed-threshold F1 (72.60 against 69.67 and 70.49), and ssj500k. Two four-pass seeds and three six-pass seeds spiked to 40.5–72.7 tail training loss on English Pile-NER yet outscored their low-loss seeds (73.13 against 71.89 on four-pass; 73.05 against 71.75 on six-pass), whereas all pilot and pilot-length seeds settled near 36 ([per-seed runs](tables/train-backbone-f1-by-run.csv)).
  - **Four and six passes are equivalent on the pooled comparison [C2].** The interval from −0.90 to +1.18 points stays inside the 1.5-point margin set before training ([D6]). Because the shared learning rate came from the shorter pilot ([D3]) and triggered erratic English fine-tuning on the longer runs, this tie mixes pretraining length with hyperparameter mismatch and English-to-Slovene transfer.
  - **Stable fine-tuning at per-checkpoint learning rates on Slovene labels would overturn this reading.** Both checkpoints share early pretraining and differ in when the learning rate decays ([D2]).
- **Implication**: Round R1 pivots to Round R2 to sweep encoder learning rates per checkpoint on Slovene-only SUK supervision ([D8]).
- **History**:
  - 2026-12-30 First comparison of the two training lengths.
  - 2026-12-30 Added paired comparisons against pilot-length (2.4 passes) and recorded GLiNER training-loss spikes in four-pass and six-pass seeds.

### F3 — The rebuilt corpus matches the pilot at equal token cost · key

- **Summary**: At the pilot’s training length, the rebuilt corpus scored 73.02 against 73.12 on pooled strict span F1.
- **Runs**: `84cea919ed32497b956b51a3c1e27064`, `6a6bbe472ca244faa8af6cd9f3ecd5d4`, `f8c0b0885df446598c865080904322aa`, `a5c85ebde32745d68967598bfdfbcc90`, `d7c17e099a7f4b4387c286ab498957bc`, `a571e10d33a14410ad67ec07d46fdfae`, `9ae9534b4dd34e6c9a7ffc514b48b960`, `3529aed07f8f46deba6aaf1d1967a684`, `cfc4b968959447a79e0103358f20e4f5`, `67292cc2e2ff4e0ea4efdac86e423cb6`
- **Result**: [Strict span F1 at validation-selected and fixed thresholds by checkpoint](tables/train-backbone-f1-by-variant.csv)
- **Reading**:
  - **The threshold and calibration differ.** At the fixed 0.5 threshold, the rebuilt model led the pilot by 2.48 points (72.60 against 70.12, interval +0.60 to +4.50) with tighter seed spread and slightly lower tail training loss (35.95 against 36.37). Choosing thresholds on validation narrowed that gap to 0.10 points ([D7]).
  - **The matched-length models are equivalent on [C3].** The paired interval from −1.28 to +1.10 points sits wholly inside the 1.5-point margin. At 66.8 billion tokens, the rebuilt model saw each document 2.4 times against the pilot’s four passes.
  - **A difference outside the margin on Slovene-supervised training would change this reading.** The fixed threshold answers a calibration question rather than the registered clause.
- **History**:
  - 2026-12-30 First comparison at matched training length.
  - 2026-12-30 Added the paired fixed-threshold difference (+0.60 to +4.50) and GLiNER tail-loss check.

### F4 — Masked-token loss keeps falling after extraction scores level off · key

- **Summary**: Masked-token loss fell from 0.8800 to 0.8580 nats between four and six passes, while accuracy reached 80.70%.
- **Runs**: `0e0b096cf1524a028905c8c2d1085f45`, `e338cf2ef6804ab2b4e44e570c3dfdd6`, `3bde0847517e4a8a99f4f8040eaab32d`, `4672e445cbbf4b1fa2f56d6fef1a791f`
- **Result**: ![Masked-token loss on the rebuilt validation set. Logged 16-bit loss at constant rate as a solid line and during decay as dashed lines, beside 32-bit exported scores for the original pilot as a square and rebuilt checkpoints as circles. The original pilot and the 2.4-pass rebuilt model both saw 66.8 billion tokens. The hollow square and filled circle share the same horizontal position. Bars show 95% intervals from resampling documents. Exported scores sit 0.034 to 0.042 nats below logged decay endpoints.](figures/validation-loss-by-tokens.svg)
- **Reading**:
  - **Loss fell on every eligible source from pilot length through four passes to six passes, but corpus mix shifted at equal compute.** Paired document resampling separates every pooled step: six minus four passes is −0.0219 nats (interval −0.0226 to −0.0213), and logged masked-token accuracy rose from 79.55% to 80.28% and 80.70% ([pooled table](tables/validation-loss-by-tokens.csv)). At matched 66.8 billion tokens, however, the rebuilt model had higher loss than the pilot on 8 of 13 listed sources including news, parliament and Gigafida ([source intervals](tables/validation-loss-by-source.csv)), as web PDFs grew from 7.4% to 20.0% of corpus tokens.
  - **The loss question [Q1] is answered on the rebuilt validation split.** That validation split shares [no document identifiers](tables/validation-documents-in-pilot-train-by-source.csv) with the pilot’s training split. Exported 32-bit scores sit 0.034 to 0.042 nats below logged 16-bit decay values (0.8580 against 0.8923 at six passes), and the 100-document source cutoff omits two large academic thesis sources (81 and 71 validation documents).
  - **At equal token budgets the ranking depends on the validation corpus.** On [the original split](tables/validation-loss-by-split.csv), loss was 1.0013 nats for the rebuilt checkpoint and 0.9771 for the pilot. On the rebuilt split, the respective losses were 0.9174 and 0.9322 nats. Both paired intervals exclude zero in opposite directions. The original split shares [no document identifiers](tables/pilot-validation-documents-in-rebuilt-train-by-source.csv) with rebuilt training.
  - **Additional pretraining reduced loss on both splits.** From four to six passes the original split improved from 0.9611 to 0.9373 nats. The paired difference was −0.0237 nats with a 95% interval from −0.0243 to −0.0232. The direction survives the change of corpus mix. These two corpora cannot establish a gain on every Slovene domain.
- **History**:
  - 2026-12-30 Scored the four exports with identical masking settings.
  - 2026-12-30 Added original-split scores for the same exports and checked document identifiers against rebuilt training.
  - 2026-12-30 Added logged decay curves to separate decay from the 32-bit export offset, paired pooled loss intervals, logged masked-token accuracy, and the matched-length per-source comparison against the pilot.

### F5 — An isolated gradient spike leaves no sustained rise · key

- **Summary**: The main run showed one gradient spike and zero post-warmup loss spikes in complete windows; neither shorter branch showed any.
- **Runs**: `e338cf2ef6804ab2b4e44e570c3dfdd6`, `3bde0847517e4a8a99f4f8040eaab32d`, `4672e445cbbf4b1fa2f56d6fef1a791f`
- **Result**: ![Solid lines show means and dashed lines show maxima in complete windows after warmup. All curves use the rebuilt corpus. The 2.4, 4 and 6 passes correspond to 66.8, 113.5 and 170.2 billion training tokens. The diamond marks a gradient maximum above three times its window mean. One warmup loss descent occurred before the plot.](figures/training-dynamics-by-tokens.svg)
- **Reading**:
  - **Gradient norm peaked at 1.447 at batch 27,480 before the next window mean returned to 0.174.** An earlier 0.495 peak at batch 24,670 reached 2.6 times its window mean, also during passes five and six ([window measurements](tables/training-dynamics-by-tokens.csv)). Zero post-warmup loss spikes occurred; the single warmup loss flag in [the stability table](tables/training-stability-by-variant.csv) is initial loss descent during batches 0 to 500.
  - **The full stability question [Q2] is unanswered.** Three early windows (1,096 batches) lack logs after a tracking-tunnel outage, so the counts are lower bounds. Repeated batches from restarts keep only their latest readings, omitting pre-crash logs.
  - **Complete batch logs over the missing early windows and pre-restart segments could settle the count.** Observed post-warmup dynamics give no evidence of sustained divergence.
- **History**:
  - 2026-12-30 First reading after removing repeated batches from resumed runs.
  - 2026-12-30 Separated post-warmup loss spikes (0) from warmup descent (1), noted the pass-five near-spike at batch 24,670, and recorded post-warmup throughput (416k to 421k tokens/s) in the stability table.

### F6 — Longer pretraining leaves pooled entity recognition within the equivalence margin · key

- **Summary**: After Slovene supervision, the longest run trailed the pilot by 0.12 points of pooled strict span F1.
- **Runs**: `f2edb2cda2e94cb09cc84aba6c9328cb`, `270605d13f99456195c54698c732734c`, `5855a9d58039469986bdf8e05484ee8a`, `55a81fa4380b4dad880f890b69cb5d94`, `85d1e37b0a5446d0a3bb379f2faaacab`, `7eb304b4d9924c57a76a85c63b49a14c`, `3f32b32d247c4f73bb205e53dea40a9d`, `22059fad53664121b7fba0ddae004932`, `8fd88d17853847ec97667045ce215430`, `04dca999be664229b4146065be745249`, `a522b0301ed544a9ababbaf1916bf4ba`, `5d4698e8513d4bcd8d5920a78c209914`, `44a2e9f13f2e4738b8a50bbff2e15250`, `946d5e2eeb974deda047427f17bec819`, `47abe08166d745cc9f95708714193091`, `52dbb5bca46948e98e1c033b5d11f3e4`, `ee9993aa0fbf4c69995a91cd86c63108`, `018d0cc2304648cfaf306344f08cc7e0`, `5955b6f5bade4733a009dc73b241a301`, `039a1fe512fe4800ac04c99ea8311c9d`, `fe15e632eff74ecf82f7a62c879f085d`, `a0feeb192934493c8aac6786dbedac7c`, `0fa1cb2f5b624d0c9ea2ac0c2ac06f5c`, `637a34a9cc904b7f917ad3d08cbf61c9`, `88b183591ab04faa857d0999d0c26d28`, `6bb5922c0b5d4574a303cfdef071cc17`, `6d7e22ae72e84fe1a7f0d3d76060152e`, `32788b9c882a4cc58a96211392c6eb0b`, `8eb3520c8e8d4d10b7f952c20f2f6d2e`, `7136821ffe174cc3a3b3d4d1aaef788a`, `23a6398f1f5743b284f5a506d7b56144`, `cb9cb553fd55484fbf8d4b6144530eb1`, `6d9df058a6e74d5e9c42a280866487b4`, `a67489aecbdb4d5784541ba4c54de52a`, `00c687255b244dc889279c66f19fbb8c`, `d47f98258b8e4ac6b5647ed4e6002bf0`, `43eb8628c3ef45c9a5435e7b9d62df08`, `b44d2db9a6bf409bbd02f57e6e1eedb3`, `caae57fe98f946628f8d4728193173a7`, `3897cc54779145f4a27c7372041660bc`
- **Result**: ![All paired 95% intervals lie inside the shaded one-point margin. Each row subtracts the second model’s score from the first. The original pilot and the 2.4-pass rebuilt model both saw 66.8 billion tokens. The last row compares original pilot seed groups. Intervals resample test documents and fine-tuning seeds.](figures/suk-f1-by-comparison.svg) [Scores, thresholds and training losses per run](tables/suk-f1-by-run.csv) · [Original seed-zero learning rate sweep](tables/suk-sweep-f1-by-rate.csv)
- **Reading**:
  - **All four checkpoints averaged above 92 points, near ceiling on in-domain SUK.** The [pilot scored 92.40 against 92.27 after six passes and 92.26 after four](tables/suk-f1-by-variant.csv), with SUK at 96.46 to 96.74 across 4,304 of 5,335 pooled mentions ([dataset counts](tables/dataset-entity-recognition-statistics.csv)) and Janes-Tag at 27.51 to 28.43. Ten of 40 runs hit the 0.95 threshold ceiling, and six-pass seed 1 spiked to 116.46 training loss mid-run before recovering. Exact-text [audits](tables/audit-count-by-check.csv) found zero identical splits, though three near-duplicate SentiCoref news articles (110 gold mentions) spanned SUK train and test.
  - **Six passes were equivalent to the pilot [C4] and four passes [C5], as were the matched-length [C6], four-pass [C7] and pilot split-seed [C8] checks.** Bonferroni-adjusted 98.75% simultaneous intervals and matched-seed draws stayed inside the one-point margin ([comparisons](tables/suk-f1-by-comparison.csv)). Intervals hold pretraining seeds, single-seed rate selection (where pilot rates 1e-5 to 4e-5 sat inside run noise) and validation thresholds fixed.
  - **Removing all documents sharing punctuation-normalized passages with unlabelled pretraining text leaves 304 documents and widens intervals past the margin.** On that [304-document subset](tables/suk-unshared-f1-by-comparison.csv), only six against four passes stays equivalent (−0.87 to +0.94), while C4, C6, C7 and the pilot control C8 turn undecided. On [ssj500k alone](tables/suk-transfer-f1-by-dataset.csv), six minus pilot spans −0.74 to +1.19 points.
- **Implication**: The pooled comparison gives no reason to extend training past four passes for SUK-supervised NER, while leaving non-NER tasks and English-only transfer [F1] open.
- **History**:
  - 2026-12-30 Scored ten seeds per checkpoint with validation-selected thresholds and checked both [pretraining corpora](tables/test-documents-in-train-by-corpus.csv).
  - 2026-12-30 Added MLflow run ids, seed-zero sweep table, training-loss spike audit, near-duplicate SUK caveat, Bonferroni wording, and punctuation-normalized 304-document sensitivity check.

### F7 — SlavicNER prompt-order label flips grow along the rebuilt run · supporting F6

- **Summary**: SlavicNER strict span F1 fell monotonically across rebuilt checkpoints from 82.64 for the pilot to 66.83 after six passes.
- **Result**: [Test scores and intervals by dataset and threshold](tables/suk-transfer-f1-by-dataset.csv) · [Scores per run](tables/suk-f1-by-run.csv) · [SlavicNER label errors](tables/suk-slavicner-errors-by-label.csv)
- **Reading**:
  - **Transfer fell monotonically along the rebuilt pretraining run, starting below the pilot at equal token budget.** Mean SlavicNER strict span F1 dropped from 82.64 (pilot, 4 passes on the original corpus) to 79.38 (rebuilt, 2.4 passes), 75.92 (rebuilt, 4 passes) and 66.83 (rebuilt, 6 passes) ([variant table](tables/suk-f1-by-variant.csv)). Six passes trailed the pilot by 15.81 points (−23.94 to −8.09), lower in nine of ten seeds at picked thresholds and all ten at 0.5.
  - **The drop comes from discrete per-seed flips across two labels, not gradual noise.** On six passes, [location F1 fell from 89.81 to 50.29 and organization F1 from 50.61 to 9.84](tables/suk-f1-by-label.csv), while person F1 stayed near 90. Across seeds, 39.3% of gold locations were labeled as organizations (against 6.7% for the pilot) and 39.5% of gold organizations were labeled as events (against 0.0% for the pilot). Four of ten six-pass seeds scored 51.5–52.3 F1. Three met the stricter definition of collapse in [F8].
  - **This exploratory result qualifies [F6] and points to fixed training prompt order.** Every SUK training window kept the five Slovene labels in fixed order, causing GLiNER to skip label shuffling, while SlavicNER swaps location and organization and replaces the last two slots with event and product. [F8] isolates the effect of swapping those labels while keeping the documents and models fixed.
- **History**:
  - 2026-12-30 Examined label errors after seeing the transfer gap. The pooled comparisons and their thresholds stayed fixed.
  - 2026-12-30 Added the 39.5% organization-to-event collapse, monotonic progression across rebuilt checkpoints, discrete per-seed flips, and the unshuffled training-prompt mechanism.
  - 2026-12-31 Distinguished low scores from the majority-error rule applied in [F8].
  - 2026-12-31 Scoped the title and first bullet to the single rebuilt pretraining trajectory and noted the matched-budget difference against the pilot.

### F8 — Restoring training order recovers SlavicNER performance after longer pretraining · key

- **Summary**: Putting location before organization raised six-pass SlavicNER F1 from 66.83 to 83.41 with the same five labels.
- **Result**: ![This figure scores only people, locations and organizations at the original validation-selected thresholds. The summary scores all five SlavicNER labels. Each row swaps location and organization while keeping the model and label set fixed. Negative values favor the training order, location before organization. The final name identifies the label set. Intervals resample documents and seeds together.](figures/prompt-order-contrasts-by-condition.svg) [Scores by model and prompt](tables/prompt-order-f1-by-condition.csv) · [Prompt and checkpoint comparisons](tables/prompt-order-contrasts-by-condition.csv) · [Seeds and source runs](tables/prompt-order-by-seed.csv)
- **Reading**:
  - **[C9] is answered.** Five-label SlavicNER F1 (pilot versus six passes) was 83.43 versus 83.41 with location first and 82.64 versus 66.83 with organization first.
  - **Order mattered more along the rebuilt run.** Reversal cost 3.52, 6.43 and 14.10 shared F1 points after 2.4, 4 and 6 passes. The six-pass interval was −22.45 to −6.16. The pilot lost 0.79 points. All pilot control intervals included zero.
  - **Exact-boundary errors increased.** With organization-first SlavicNER labels, six-pass errors exceeded the pilot’s by 37.02 percentage points for locations (3.40 to 72.99) and 38.09 for organizations (19.74 to 53.97). All location-first intervals included zero ([label scores](tables/prompt-order-f1-by-label.csv), [confusion counts](tables/prompt-order-errors-by-label.csv)).
  - **Seed pairing mattered for organization-first SUK labels.** Only the independent interval for excess organization errors included zero (see History).
  - **Reversing order raised collapses from zero to three of ten seeds.** Collapse requires wrong exact-boundary labels on over half of both gold types; misses count separately. At 0.5 and 0.05 thresholds, counts were four against zero and 0.05-floor shared recall fell from 82.26% to 66.69%.
  - **Order also mattered on SUK.** Swapping lowered six-pass shared F1 from 97.23 to 58.37 on SUK and from 78.93 to 57.41 on ssj500k. Changing only inventory with location first moved SlavicNER shared F1 by at most 0.02 points across checkpoints (under 0.01 for six-pass).
  - **Inventory changed the errors.** With organization first, SUK labels cut organization misclassifications from 40.68% to 18.51% while misses rose from 50.30% to 71.67%.
- **Implication**: Keep training order fixed when comparing checkpoints. One topic and one pretraining run per corpus limit generalization. Shuffled training remains untested.
- **History**:
  - 2026-12-31 Compared four prompts per saved model. The [audit](tables/audit-count-by-check.csv) verified identical original-prompt spans and scores across all 26,720 document predictions.
  - 2026-12-31 Changed seed resampling across checkpoints after the initial analysis ([M7]). For six passes minus the pilot, [preregistered pairing](https://github.com/eriknovak/SLM4IE/blob/76ee555602e6c137790e0ea524b97f8a4e36ac93/experiments/programmes/slovene-encoders/2026-12-11-modernbert-corpus-length-slovenian/tables/prompt-order-contrasts-by-condition.csv#L85) gave +0.03 to +35.99 percentage points for organization errors with organization first and SUK labels. [Independent resampling](tables/prompt-order-contrasts-by-condition.csv#L85) gave −0.40 to +35.14 percentage points. Both intervals use 99.375% confidence.
  - 2026-12-31 Added 0.05-floor recall and clarified the inventory and rebuilt-run comparisons.
