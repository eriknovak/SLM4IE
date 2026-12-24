# Building the pretraining corpus

`scripts/prepare_datasets.py curate` builds the final pretraining corpus
as a sequence of eight independent, sentinel-skippable stages on top of
[datatrove](https://github.com/huggingface/datatrove). Stage 0 lifts
`extracted/*.jsonl` into datatrove's `Document` shape; stages 1–7 cover language
filtering, adult/SEO-spam removal, Gopher within-document quality and repetition
heuristics, cross-corpus exact and sentence deduplication, and corpus
statistics.

Each stage writes a durable on-disk artifact and a `.complete` sentinel under
`output_dir`, one per dataset for the scoped stages. A rerun rebuilds only what
something output-affecting changed for — config, code, or input documents — and
stops as soon as a rebuilt stage reproduces the same documents (see
[Versioning](#versioning-what-triggers-a-rebuild)). `input_dir` is the folder of
`<key>.jsonl` files from the extract step; `output_dir` is the `curated/` tier.
The datasets are the pretraining entries of
[`configs/data/datasets.yaml`](../configs/data/datasets.yaml) with an `extract:`
block, narrowed by the
[selection](#selection-one-representative-per-containment-group); entries marked
`role: benchmark` (evaluation gold such as SUK) are skipped by `--all` so they
never enter the corpus, and `access: gated` marks licence-bound sources whose
totals are reported separately from the open ones.

The settings are a shared registry, `configs/data/curate.yaml`, so the corpus is
built once and reused by every experiment. An experiment that curates a variant
of its own passes its config with `--config`.

## Install the dependency group

```bash
uv sync --group corpus
```

The `corpus` group includes the `data` group and pulls in `datatrove`,
`lingua-language-detector`, `spacy` (Slovenian word/sentence tokenization),
`classla` (Slovenian lemmatizer for the keyword TF-IDF pass), `orjson`,
`tokenizers`, `xxhash`, `nltk`, and a few smaller helpers. It deliberately skips
datatrove's own `processing` and `multilingual` extras, because those
transitively pull in `fasttext-numpy2-wheel`, which has no Python 3.13 wheel and
would require a C++17 toolchain to build.

## Canonical command

```bash
uv run --group corpus python scripts/prepare_datasets.py curate --all
```

This iterates all eight stages in order, skipping every unit that is current,
and rewrites the lock file `configs/data/curate.lock.yaml`. The final corpus lands at
`<output_dir>/06_sentence_dedup/<dataset>/<rank>.jsonl.gz`; statistics at
`<output_dir>/07_statistics/`.

## Selection: one representative per containment group

`--all` does not curate every dataset. It resolves the dataset catalog
([`configs/data/datasets.yaml`](../configs/data/datasets.yaml)) into a
selection first, so each source document enters the corpus once:

- An entry with another role (`benchmark`, `lexicon`) is `skipped: role <role>`.
- An entry with `enabled: false` (after the gitignored `datasets.local.yaml`
  overlay) is `skipped: disabled`.
- An enabled pretraining entry that another enabled pretraining entry
  `contains`, directly or transitively, is `skipped: contained in <key>`, where
  `<key>` is the group's representative: the outermost entry, which nothing
  enabled contains.
- Everything else is `selected`, and curated when it has an `extract:` block.

`overlaps` never changes the selection. Each selected overlapping pair is
printed as a warning naming the pair and the stages expected to remove what it
shares (exact and sentence dedup), so the duplicate load is visible up front.

Positional keys bypass the selection on purpose: naming a contained member runs
it. The selection is printed at the start of every build and at the top of
`curate --status`, and recorded under `selection:` in the lock file; when the
catalog changes so that a key moves in or out, `--status` adds a `selection
differs from lock: …` line before anything is rebuilt. Overrides are validated
against every pretraining dataset with an `extract:` block, so an override for a
skipped dataset stays valid.

## The eight stages

Each stage reads its predecessor's output and writes a numbered folder. The two
dedup stages are independent: `05_exact_dedup` cleans whole-document duplicates
across the corpus; `06_sentence_dedup` runs sentence-level dedup over that
result.

| CLI name         | Folder               | Operates on | What it does                                                                                                                                            |
| ---------------- | -------------------- | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `convert`        | `00_convert/`        | per-doc     | lift `extracted/<key>.jsonl` into datatrove `Document` shards (`text` / `id` / `metadata`); carries `dataset` and `domain` for source-weighted sampling |
| `language`       | `01_language/`       | per-doc     | lingua-py language detection (tag or filter)                                                                                                            |
| `spam`           | `02_spam/`           | per-doc     | adult/SEO-spam removal via per-language lexicons + URL/domain blocklist + optional model hook                                                           |
| `quality`        | `03_quality/`        | per-doc     | Gopher within-document quality heuristics (length, word lengths, symbol/bullet/ellipsis ratios, stopword floor)                                         |
| `repetition`     | `04_repetition/`     | per-doc     | Gopher within-document repetition heuristics (duplicate paragraphs/lines, top-n-gram saturation, dup-n-gram fractions)                                  |
| `exact_dedup`    | `05_exact_dedup/`    | corpus-wide | whole-document exact dedup (xxhash64 of `doc.text`)                                                                                                     |
| `sentence_dedup` | `06_sentence_dedup/` | corpus-wide | N-sentence sliding-window dedup; drops a trimmed doc below the word, sentence or kept-fraction floor (final corpus)                                     |
| `statistics`     | `07_statistics/`     | corpus-wide | word/n-gram tables and (optional) classla TF-IDF keywords (single-process)                                                                              |

The `spam` stage matches its lexicon by stem, so inflected forms count: an
entry's last token drops one trailing vowel when it has five or more letters
and then accepts up to three more letters (`joške` matches `joškah`,
`joškami`). `min_adult_hits` / `min_spam_hits` count **distinct stems**, so
one word repeated or inflected counts once. Every dropped document is written
with its `metadata.spam_reason` and `metadata.spam_terms` (the matched stems)
to `02_spam/<key>/removed/<rank>.jsonl.gz`. That folder travels with the unit
but is outside its integrity check and document digest, and the next stage
never reads it.

Internally each dedup stage chains three datatrove executors via `depends=`:
signature → find (single-worker reducer over signatures) → filter + write. The
sig/find scratch lives at `<output_dir>/_partial/<stage folder>.scratch/`, beside
the stage's staging folder, and is purged when the stage is promoted. The
statistics stage maps `CorpusStats` over the corpus
into per-task partials and reduces them in one process. The sentence-dedup blocks
use `Languages.slovenian` so datatrove dispatches its bundled Slovenian
`SpaCyTokenizer` for sentence boundaries; its signature step packs hashes into
numpy chunks rather than datatrove's per-sentence Python tuples, which cuts its
memory about tenfold and writes identical files.

The corpus-wide stages read only the roster's datasets (through a symlink view
at `<output_dir>/_inputs/<stage>/`), so folders left upstream by keys dropped
from `datasets.yaml` or marked `role: benchmark` never reach them. They run one
datatrove task per input shard, so a task holds at most one shard in memory and
`--max-workers` only sets how many tasks run at once.

**Resuming a crashed corpus stage.** A corpus stage builds in
`<output_dir>/_partial/<stage folder>/` and records its config hash, stage
version, task count and inputs in `.in_progress.json` there when it starts.
Rerunning the same command after a crash resumes: datatrove skips the tasks it
marked complete under `_logs/<stage>/`, and the dedup scratch is kept. If any of
those values changed, the stage starts fresh and first clears its staging
folder, logs and scratch. The previously promoted output stays in place until
the new one is finished and checked.

## Versioning: what triggers a rebuild

A **unit** is one scoped stage for one dataset (`03_quality/kzb/`) or one corpus
stage (`05_exact_dedup/`). Each unit's sentinel records its lineage:

| Field             | What it is                                                                                         |
| ----------------- | -------------------------------------------------------------------------------------------------- |
| `config_hash`     | hash of the stage's (override-merged) config section, plus the files it names — see below          |
| `stage_version`   | a hash of the stage's module in `slm4ie/data/curate/stages/` (both dedup stages share `dedup.py`); imports are not followed |
| `input_digest`    | the upstream unit's recorded document digest; for `convert`, the size and SHA-256 of the extracted source file(s) |
| `document_digest` | order-independent hash of the documents the unit wrote                                             |
| `shards`          | every file the unit wrote, by relative path and byte size                                          |
| `info`            | git commit, datatrove version, completion time — for reference only, never compared               |

A unit is rebuilt when its config hash, stage version or input digest differs,
when its files on disk no longer match `shards` ("output changed on disk"), or
when it failed its integrity check. Nothing else triggers a rebuild:

- **Worker count, shard layout, compression and mtimes never count.** The
  document digest sums a SHA-256 per document over its canonical JSON, ignoring
  the reader-stamped `metadata.file_path`, so the same documents give the same
  digest however they are split. Copying, `rsync`-ing or `touch`-ing shards or
  extracted files changes nothing; a touched extracted file is rehashed once.
- **Early cutoff.** A stage that reruns — say after a refactor or a comment
  edit changed its code hash — and reproduces the same documents leaves every
  downstream unit current.

The config hash covers the stage's own top-level section. `quality` and
`statistics` also fold in the stopword file, `spam` folds in its lexicon and
domain lists, and the corpus stages fold in the sorted roster, so editing
`stopwords/sl.txt` or a `spam/<code>/*.txt` list, or adding a dataset to
`datasets.yaml`, rebuilds what it should. Scoped stages exclude the roster, so a
new dataset leaves the others' scoped work alone.

**Atomic swap and integrity check.** A unit is written to
`<output_dir>/_partial/<stage folder>/`, then checked: every document id may
appear in the output at most as often as in the input, and the output may hold
no more records than the input. Only then does it replace its old folder by
rename, sentinel included. A failed check raises and keeps the old output and
sentinel; a crash mid-run leaves them intact too. Stray shards from an earlier,
wider run can therefore never survive into a rebuilt unit.

**Re-extracted inputs rebuild automatically.** Re-extracting a dataset (e.g.
`prepare_datasets.py extract <key> --force`) changes its content hash, so a
plain `curate --all` refolds it — and whatever downstream it actually changes. A
dataset whose extracted file is absent is skipped, never emptied.

**Lock file.** After every successful run — a dataset subset, a single stage
or `--all` — `configs/data/curate.lock.yaml` (beside whichever config was
passed; the first run creates it) is rebuilt from the sentinels on disk: one
entry per unit of a selected dataset with its lineage and counts. Orphaned
units stay out of it. It is rewritten only when an entry
changed, so a run that rebuilt nothing leaves it untouched. Committed, it names
the corpus each commit expects.

**Status.** `curate --status` reports every unit as `current`, `stale` with the reason,
or `missing` (nothing to build it from), compares the lock file too, and exits
1 when any unit is stale. It reads no shards and rebuilds nothing.

**Orphaned units.** A built unit whose dataset the selection no longer keeps
(contained in another, disabled, or of another role) is orphaned. `--status`
lists each one with its skip reason and counts them beside the stale units;
they do not fail it. The MLflow funnel and the lock file leave them out. A
`curate --all` keeps them and names them in one warning; `curate --all --prune`
deletes them before the build. A pruned dataset that is selected again is
rebuilt like any missing unit.

**Sentinels from before lineage tracking.** A sentinel written before lineage
tracking lacks the stage version and input digest, so its unit reads as stale
and the next run rebuilds it.

## Per-dataset overrides

An optional top-level `overrides:` block lets a single dataset patch any
**scoped** stage's config without forking the file. It is keyed by dataset, then
by stage, and deep-merges over the global section (unspecified knobs inherit the
default):

```yaml
overrides:
  slovenian_news:
    quality:
      max_ellipsis_lines_ratio: 0   # off: one-line agency teasers end in "…"
```

Only scoped stages (`convert`, `language`, `spam`, `quality`, `repetition`) are
overridable — naming a corpus stage (`exact_dedup` / `sentence_dedup` /
`statistics`) or a global key (`input_dir` / `output_dir` / `stopwords`), an
unknown dataset, or an unknown knob is a hard error at load. Datasets are
bucketed by their effective config: those sharing one run together in a single
executor, so only overridden datasets pay isolation cost. Each dataset's
sentinel hashes its effective (merged) config, so adding or editing an override
re-runs only that dataset's stage plus its downstream and the corpus
dedup/statistics; a dataset with no override is byte-identical to before and
never re-runs spuriously. The `repetition` knobs are datatrove's Gopher
repetition parameters (`dup_line_frac`, `dup_para_frac`, `dup_line_char_frac`,
`dup_para_char_frac`, and `top_n_grams` / `dup_n_grams` as lists of
`[n, fraction]` pairs).

### Pass-through units

Every content stage (`language`, `spam`, `quality`, `repetition`) takes an
`enabled` knob, default `true`. A dataset with `enabled: false` on a stage is a
**pass-through unit**: the stage's executor never sees it, and its output
folder holds symlinks to the upstream unit's shards plus a sentinel of its own.
That sentinel hashes the effective config (with `enabled: false` in it) and
carries the upstream's document digest, so every downstream unit stays current.
`--status` and the run log name such a unit `pass-through`. Setting `enabled`
back to `true` changes the config hash, so the stage rebuilds that dataset.
`convert` cannot be skipped.

```yaml
overrides:
  kas:
    spam:
      enabled: false
```

### Profiles

Once several datasets share a knob set, name it once under `profiles:` and
reference it with `profile:`. The profile applies first, then the dataset's own
knobs deep-merge over it. Profiles are resolved at load time into plain
overrides, so a dataset's effective config — and its hash — is the same whether
its knobs came through a profile or were written inline. An unknown profile, a
corpus stage or an unknown knob inside a profile fails at load.

```yaml
profiles:
  my_profile:
    spam: {enabled: false}

overrides:
  dataset_a:
    profile: my_profile
  dataset_b:
    profile: my_profile
    quality: {min_doc_words: 20}
```

The shared registry declares three profiles, one per kind of dataset. Each
switches off or loosens the filters whose dropped documents were mostly good
text on that kind of dataset:

| Profile            | Datasets                                                                                              | What changes                                                                                                                                       | Why                                                                                                                                                              |
| ------------------ | ----------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `drop_noise`       | Web crawls: `c4`, `cc100`, `classla_web_sl`, `culturax`, `fineweb2`, `hplt`, `macocu_sl`              | The ellipsis-line rule and the repeated 5–10-word phrase limits are off.                                                                           | The language and spam filters mostly drop real foreign text and spam here, so they stay on. The two rules dropped mostly good pages.                             |
| `keep_nearly_all`  | Edited text: `classlawiki_sl`, `coleslaw`, `finepdf`, `gigafida`, `siparl`, `slovenian_news`, `solar` | The language, spam and repetition filters and the stopword rule are off. Documents need 10 words, not 20, and 55% of words with a letter, not 80%. | There is almost no foreign text or spam to remove. The quality rules dropped short texts, results tables and listings that were mostly good.                     |
| `keep_domain_text` | Medical and academic text: `kas`, `kzb`, `oss`, `povejmo_vemo_med`                                    | The spam and repetition filters are off.                                                                                                           | Leaflets repeat dosage lines by design, and the spam filter dropped clean text. The language filter stays on, because theses and papers carry English abstracts. |

Two datasets add a knob of their own. `finepdf` keeps the language filter,
because it is a crawl and most of what that filter drops there is not Slovene.
`slovenian_news` switches off the ellipsis-line rule, because one-line agency
teasers end in "…". A new dataset takes the profile of its kind.

The reasons come from judged samples of each filter's dropped documents, read in
the threshold experiment's record,
[`curation-thresholds-slovenian`](../experiments/programmes/slovene-training-data/2026-10-20-curation-thresholds-slovenian/README.md),
and adopted in issue #95.

## Output layout

```text
<input_dir>/                                upstream input (extract step)
├── <key>.jsonl
└── <key>.annotations.jsonl.gz

<output_dir>/                               `curate` owns this entire tree
├── 00_convert/
│   └── <key>/
│       ├── <rank>.jsonl.gz                 ← datatrove `Document` shards
│       └── .complete                       sentinel: lineage + counts
├── 01_language/
│   └── <key>/{<rank>.jsonl.gz, .complete}  ← post-language-filter shards
├── 02_spam/
│   └── <key>/{<rank>.jsonl.gz, .complete}  ← post-spam-filter shards
│       └── removed/<rank>.jsonl.gz         ← dropped docs + spam_reason
├── 03_quality/
│   └── <key>/{<rank>.jsonl.gz, .complete}
├── 04_repetition/
│   └── <key>/{<rank>.jsonl.gz, .complete}
├── 05_exact_dedup/
│   ├── <key>/<rank>.jsonl.gz               ← post-exact-dedup shards
│   └── .complete
├── 06_sentence_dedup/
│   ├── <key>/<rank>.jsonl.gz               ← final pretraining corpus
│   └── .complete
├── 07_statistics/
│   ├── aggregate.json                      corpus-wide totals + tables
│   ├── per_dataset/<key>.json              per-dataset doc/word breakdowns
│   └── .complete
├── _partial/<stage>/                       staging: a unit builds here, then
│                                           replaces its old folder by rename
├── _partial/<stage>.scratch/               dedup sig/find scratch (purged
│                                           when its stage is promoted)
├── _inputs/<stage>/                        roster view a corpus stage reads
└── _logs/<stage>/                          datatrove per-executor logs and
                                            per-task completion markers
```

## Useful invocations

```bash
# Run all eight stages, rebuilding only stale units.
uv run --group corpus python scripts/prepare_datasets.py curate --all

# What would the next run rebuild, and why? Prints the selection first, builds
# nothing, and exits 1 when anything is stale.
uv run --group corpus python scripts/prepare_datasets.py curate --status

# Run only one stage. Downstream units see its new document digest and
# rebuild on the next --all, unless its documents came out the same.
uv run --group corpus python scripts/prepare_datasets.py curate --all --stage quality

# Force-rebuild from a stage: removes its output and every later stage's, then
# runs that stage. --force without --stage is refused.
uv run --group corpus python scripts/prepare_datasets.py curate --all --force --stage quality

# Single dataset, or a subset: runs the scoped stages for those keys only.
uv run --group corpus python scripts/prepare_datasets.py curate kzb solar

# Parallelism. Default is 1 (serial). 0 = cpu_count // 2.
uv run --group corpus python scripts/prepare_datasets.py curate --all --max-workers 8

# An experiment's own variant of the corpus.
uv run --group corpus python scripts/prepare_datasets.py curate --all --config <curation config>.yaml
```

`--max-workers` is **whole-pipeline**, not per-dataset: every parallel datatrove
executor inside one stage runs that many tasks at once, so the per-dataset log
routing of the other subcommands does not apply here. The default is 1 (serial)
so a casual `--all` invocation does not silently saturate the box.

## Configuration

[`configs/data/curate.yaml`](../configs/data/curate.yaml)
has one top-level section per stage (`convert:`, `language:`, `spam:`,
`quality:`, `repetition:`, `exact_dedup:`, `sentence_dedup:`, `statistics:`)
plus shared `input_dir`, `output_dir`, and a `stopwords:` path used by both
`quality` and `statistics`. Each section is the **exclusive input** to that
stage's config hash, so edits propagate as far downstream as the documents
actually change and no further. Defaults match the Gopher paper for the heuristic filters, 64-bit
xxhash for exact dedup, 3-sentence windows for sentence dedup, and top-5000
word / bigram / trigram + top-200 TF-IDF keyword tables for statistics. The slow
classla-lemmatized keyword pass is toggled in the YAML with
`statistics.compute_keywords`.

One quality rule departs from datatrove's Gopher filter.
`alpha_words_skip_punctuation: true` leaves punctuation marks out of the share
of words that must hold a letter (`max_non_alpha_words_ratio`). Gopher split
words on whitespace, so a mark joined the word before it. datatrove's word
tokenizer makes each mark a word of its own, which lowered the share for
ordinary prose.

The first run of the keyword stage downloads the Slovenian classla model
(~200 MB) under `~/.classla_resources/`.

The `sentence_dedup` block holds three floors a document the stage trimmed
must clear to stay in the corpus. An untouched document is kept whatever its
length. `min_doc_words` and `min_num_sentences` are datatrove's knobs; the
stage defaults them to 50 and 2. `min_kept_fraction` is the lowest share of
the document's original words that may survive, both counts taken with the
stage's word tokenizer. It defaults to 0.5, takes a number in `[0, 1]`, and
`0` switches it off. The web crawls are different filterings of the same
pages, so a page enters the stage several times. The first copy survives
whole; each later copy is cut to its unmatched sentences, a fragment this
floor drops. In the build of 2026-10-28, 17% of one fineweb2 shard's surviving
documents held under 30% of their original text, and a sample found every cut
passage whole in another source (issue #40). The filter step counts each
dropped document under the first floor it failed
(`dropped_below_kept_fraction`, `dropped_below_min_doc_words`,
`dropped_below_min_num_sentences`), or under `dropped_empty` when no text is
left, in its per-task stats under `_logs/sentence_dedup/3_filter/`, which the
MLflow run uploads. The two dedup blocks accept only their known keys, so a
misspelt floor fails at load.
