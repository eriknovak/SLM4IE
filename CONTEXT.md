# SLM4IE

The shared vocabulary of this repository: the nouns the pipelines, configs and
experiment records use for their own concepts. Metrics and reader-facing
abbreviations live in [experiments/GLOSSARY.md](experiments/GLOSSARY.md)
instead.

## Language

### Pipeline shape

**Conversion route**:
One of the four ways the pipeline's data is consumed downstream — pretraining
curation, task conversion, tokenizer quality, pretokenization (which reads a
curated corpus stage). Each owns a disjoint output tree.
_Avoid_: pipeline, path, fork

**Step package**:
One package under `slm4ie/data/` per pipeline step, every one of the same
shape: `config.py` loads the step's registry (`download` and `extract` share
`slm4ie/data/datasets.py`), `run.py` is its run module,
`tracking.py` logs to MLflow, and a backend-registry subpackage holds its
backends.
_Avoid_: route package, stage package, module group

**Run module**:
The argv-free entry point of a step package, `run.py`, called by the script
subcommand of the same name; a stage module exposes `run` for the same reason.
_Avoid_: driver, runner, main

**Data tier**:
One of the eight top-level folders under the data root, each holding the output
of one stretch of the pipeline. A tier is larger than a stage: all eight
curation stages write inside `curated/`.
_Avoid_: layer, level, stage

**Shared data**:
Data any experiment may read, built once at a tier above `experiments/` rather
than rebuilt per experiment.
_Avoid_: shared asset, common data, global data

**Dataset key**:
The short identifier a dataset is declared under in a registry, carried through
every tier as `<key>` and fixed in the filenames it produces.
_Avoid_: dataset id, dataset name, source id

**Digest**:
The content hash identifying one build of an output tree. It changes only when
the set of output shards changes, so a consumer can name the exact corpus it
read.
_Avoid_: checksum, fingerprint, version

### Extraction

**Extractor**:
The backend that reads one input format — CoNLL-U, TEI, JSONL and the rest —
into documents.
_Avoid_: parser, loader, reader

**Download source**:
The backend a raw dataset arrives through, either HTTP or HuggingFace.
_Avoid_: source, provider, origin

**Extracted dataset**:
The normalized form of one downloaded dataset: a text file and, when the source
carries annotations, its sidecar.
_Avoid_: extraction, extracted format, processed dataset

**Document**:
One text record with its provenance and metadata, the unit every route moves.
Curation reshapes it into datatrove's own document shape.
_Avoid_: row, sample, entry

**Source field**:
The provenance field on a document, naming the dataset it came from.
_Avoid_: source, origin, dataset

**Document id**:
The `doc_id` of a document: unique within its dataset and stable across
re-extraction, so that `<dataset key>:<document id>` (the `uid`) is the key
every consumer joins on. It is the native id when the source has one that is
unique within the dataset, else a positional id. Extraction asserts the
uniqueness: a repeat with identical text is dropped, a repeat with different
text fails the build.
_Avoid_: id, key, identifier, document key

**Native id**:
The identifier the raw source itself carries for a document, kept verbatim as
`native_id` for tracing it back; it may repeat and may be absent.
_Avoid_: original id, source id, raw id, external id

**Positional id**:
The document id `<unit>:<ordinal>` minted when a source has no usable native
id: the raw file's path under the dataset dir without its suffix, then the
document's zero-padded position in that file.
_Avoid_: synthetic id, fallback id, line id, index

**Domain**:
The content label a dataset carries onto its documents — web, news, legal,
parliamentary, scientific and so on. Corpus sampling and statistics group by it.
_Avoid_: genre, category, topic

**Annotations sidecar**:
The gzipped per-document annotation file beside an extracted dataset's text,
joined on the fly and never merged into it.
_Avoid_: sidecar, annotation file, labels file

**Stub**:
An annotations line carrying only identifiers, written for a document that has
none so the sidecar stays aligned with the text line for line.
_Avoid_: placeholder, empty record, null row

**Entity span**:
One named entity in a document, recorded in the annotations sidecar as the
character range of its surface text and its upper-case label.
_Avoid_: NER tag, mention, entity annotation, IOB span

**Metadata table**:
The flat per-document TSV or CSV a few datasets ship beside their text, merged
into document metadata during extraction.
_Avoid_: metadata sidecar, sidecar, lookup table

### Pretraining curation

**Stage**:
One of the eight ordered steps of pretraining curation, each writing its own
durable folder.
_Avoid_: step, phase, pass, tier

**Scoped stage**:
A stage that processes one dataset at a time and can run over a subset of them.
_Avoid_: per-dataset stage, partial stage

**Content stage**:
A scoped stage that filters documents: language, spam, quality, repetition.
Every scoped stage except convert, and the only stages a dataset can pass
through.
_Avoid_: filter stage

**Corpus stage**:
A stage that reads every dataset at once and therefore runs only over the full
roster.
_Avoid_: global stage, full-corpus stage

**Shard**:
One gzipped JSONL piece of a stage's output for one dataset.
_Avoid_: chunk, part, batch

**Roster**:
The set of datasets one curation run covers: the selection's selected keys
under `--all`, else the keys named on the command line. Adding or removing a
dataset invalidates every corpus stage.
_Avoid_: dataset list, manifest

**Containment group**:
A dataset together with every dataset its `contains` relation reaches in the
dataset catalog, transitively: corpora that hold the same documents, so only
one of them may enter the corpus.
_Avoid_: family, cluster, duplicate set

**Representative**:
The member of a containment group the selection keeps: the outermost enabled
pretraining dataset, which no other enabled pretraining dataset contains.
_Avoid_: superset (unless it is one), canonical dataset, winner

**Selection**:
The dataset catalog resolved into what `--all` curates: every entry
`selected` or skipped with its reason (contained in its representative,
disabled, or another role), plus a warning per selected `overlaps` pair. It is
printed by `curate --status` and at the start of every run, and recorded in the lock file.
_Avoid_: dataset filter, active set

**Override**:
A per-dataset block that deep-merges onto a scoped stage's defaults, so one
dataset can differ without forking the config. Corpus stages reject them.
_Avoid_: exception, patch, custom config

**Profile**:
A named override set under `profiles:` that a dataset references with
`profile: <name>`, its own knobs merged on top. Resolved into plain overrides
at load, so nothing downstream sees it.
_Avoid_: preset, template

**Pass-through unit**:
A unit whose stage is switched off for its dataset (`enabled: false`): its
output is the upstream unit's shards linked into place, with a sentinel of its
own carrying the upstream's document digest.
_Avoid_: skipped stage, bypass, no-op unit

**Config bucket**:
The datasets of a scoped stage that resolve to the same effective config and
so run together in one executor, named by that config's hash. Each bucket
keeps its own log folder.
_Avoid_: group, batch, partition

**Unit**:
One stage for one dataset (a scoped stage) or one corpus stage: the smallest
piece of the pipeline that is built, versioned and rebuilt on its own.
_Avoid_: job, step, task

**Orphaned unit**:
A built unit of a scoped stage whose dataset the selection does not keep:
contained in another, disabled, or of another role. It is outside the funnel
and the lock file, and is kept on disk until a run prunes it.
_Avoid_: stale unit, leftover, dangling unit

**Sentinel**:
The completion marker a stage writes, carrying the config hash, stage version
and input digest that produced it plus the document digest of what it wrote.
Any mismatch invalidates that stage and every stage after it.
_Avoid_: checkpoint, marker, lock, cache

**Stage version**:
A hash of the code that runs a stage, computed automatically. Any edit to that
code — a fix, a refactor, a comment — changes it and reruns the stage.
_Avoid_: revision, version number

**Document digest**:
An order-independent hash over the documents a stage wrote for one dataset. It
ignores shard layout, worker count, compression and timestamps, so it changes
only when the documents do; a rerun that reproduces it leaves downstream
stages current.
_Avoid_: checksum, fingerprint, version

**Input digest**:
What a unit was built from: the upstream units' document digests, or for
`convert` the size and content hash of the extracted source file.
_Avoid_: input fingerprint, upstream hash

**Lock file**:
The committed record of every selected unit's sentinel hashes and digests, so each commit
names the corpus it expects and `curate --status` can report where the disk differs.
_Avoid_: manifest, snapshot, dvc.lock

**Stem key**:
The form a spam lexicon entry is matched and counted by: its last token minus
one trailing vowel when five letters or longer, accepting up to three more
letters. The spam thresholds count distinct stem keys, not occurrences.
_Avoid_: lemma, root, term count

**Removed shard**:
A shard under a unit's `removed/` folder holding the documents that stage
dropped, each with its drop reason. It moves with the unit but is outside its
integrity check and document digest, and no stage reads it.
_Avoid_: rejects, excluded shard, trash

### Task conversion

**Entry**:
One `<task>/<dataset>` row in the task registry, the unit that names a source, a
converter and a role.
_Avoid_: task, dataset, benchmark

**Entry source**:
The block on an entry naming which keys it reads and where from, and which
keys' documents it excludes by document id. A `finetune_and_eval` and a
`held_out` entry of one task may not share a key, nor may one's key contain the
other's unless excluded.
_Avoid_: source, input

**Source kind**:
Whether an entry reads the extracted tier or goes straight to raw, which
task-native bundles do.
_Avoid_: source type, mode

**Task family**:
A group of entries sharing one example schema, one prediction shape and one
scoring function: spans, part-of-speech tags, sentiment, the SuperGLUE
subtasks, relations, entity sentiment, extractive QA, keyphrases, reading
comprehension and topics.
_Avoid_: task type, benchmark family

**Label-free family**:
A task family whose entries declare no label set, since its answers are text
taken from the input rather than labels: extractive QA and keyphrases.
_Avoid_: unlabelled family, open-label family

**Prediction shape**:
The form every approach answers a task family in, whether a fine-tuned head,
GLiNER, a System One model or a generative LLM: a list of spans, a label, a
choice index, an answer string. The family's scoring function reads only this,
never logits or prompts, so scores from different approaches compare.
_Avoid_: output format, answer format

**Converter**:
The backend that turns entries into their task family's schema: one per family
for document-shaped sources (`spans`, `pos`, `sentiment`), one per task-native
source otherwise (`conllu`, `si_nli`, `slorel`, ...). An entry names it, or takes
its family's default from the registry's `converters:` map.
_Avoid_: adapter, parser, transformer

**Collection**:
A named list of entry keys in the task registry's `collections:` map, such as
`slovene_benchmark`, the entries the showcase reports. One entry may belong to
several; scripts select one with `--collection NAME`.
_Avoid_: suite, benchmark set

**Role**:
The field on an entry that fixes train/test isolation: `finetune_and_eval` keeps
every split, `held_out` drops train, and `finetune_only` keeps train for
per-entry fine-tuning while staying held out from every zero-shot training mix.
The source-isolation check treats `finetune_only` as `held_out`.
_Avoid_: split policy, usage, mode

**Per-entry fine-tuning**:
Training a pretrained encoder with a task head on one entry's train split,
choosing the checkpoint on its val split and scoring it on its test split.
_Avoid_: downstream training, probing, transfer

**Hyperparameter search**:
One Optuna study per encoder and entry that picks the fine-tuning settings on
the val split, by grid or by TPE, and then scores the best setting on the test
split once per seed. Each attempted setting is a trial.
_Avoid_: sweep, tuning run, HPO

**Split policy**:
How a converter's yielded key becomes an output split: hashed across the target
splits by the run loop, or an output split the converter picked itself.
_Avoid_: split strategy, split rule

**Variant**:
Which translation of SuperGLUE-SL an entry reads, human-translated or
machine-translated.
_Avoid_: version, edition, flavor

### Pretokenized corpus

**Pretokenized output**:
One pretokenize registry entry's result: a corpus stage tokenized with one
exported tokenizer at one maximum length, written in each of its output formats
with one manifest.
_Avoid_: pretokenized dataset, shards, tokenized corpus

**Output format**:
A layout of a pretokenized output that one kind of trainer reads (`mds`,
`parquet`), registered as a writer. Every format holds the same
samples in the same order.
_Avoid_: layout writer, export format

**Part**:
What one input shard becomes in one output format and split; parts are numbered
in input-shard order and merged per split. A part is an output, never another
name for the input shard.
_Avoid_: piece, sub-shard

**Chunk**:
A run of whole sentences of one document, at most the maximum length less the
template's special tokens, that becomes one training sample once wrapped. Not a
shard of the corpus.
_Avoid_: window, segment, block

### Configs

**Registry**:
A declarative config the repo owns and many experiments read: the dataset
catalog and the task registry. The in-process name-to-class map is a backend
registry, never bare.
_Avoid_: global config, settings

**Backend**:
One pluggable implementation registered under a name and selected by config.
Always qualified: converter backend, download-source backend, tokenizer backend.
_Avoid_: plugin, driver, engine

**Dials**:
The configs one experiment owns, holding the values it varies.
_Avoid_: experiment config, settings, options

**Local overlay**:
A gitignored `*.local.yaml` sibling deep-merged over a committed config, holding
secrets and machine-specific values.
_Avoid_: override file, secrets file, env file

### Experiments

**Experiment**:
One hypothesis under test, with its own slug, branch, dials and record.
_Avoid_: study, trial, MLflow experiment

**Slug**:
The two to four kebab-case words naming what an experiment puts under test.
Every other name for that experiment derives from it.
_Avoid_: id, name, key

**Category**:
Which of `data`, `methods` or `validation` an experiment belongs to, chosen by
what its hypothesis is about.
_Avoid_: group, area, folder

**Record**:
The one file per experiment carrying its hypothesis, decisions, findings and
verdict.
_Avoid_: report, writeup, log

**Findings book**:
The index of every experiment and what it showed.
_Avoid_: index, summary, changelog

**MLflow run**:
One tracked execution, logged with its params, metrics and artifacts.
_Avoid_: run, job, trial

### Tokenizers

**Sweep**:
The full grid of tokenizer backends by vocabulary size, trained and scored
together.
_Avoid_: ablation, grid search, benchmark

**Sweep run**:
One backend at one vocabulary size, with its own artifacts folder under the
tokenizers tier.
_Avoid_: run, model, variant

**Morpheme lexicon**:
The form-keyed segmentations and morpheme inventory derived from Sloleks,
feeding both the morph-aware backends and the morph metrics.
_Avoid_: dictionary, vocabulary, gold set

**Silver gold**:
The morpheme segmentation the morph metrics score against. It is inflectional
rather than true morphology, so what it feeds are relative comparators.
_Avoid_: gold standard, ground truth, reference segmentation

**Export target**:
What one training project needs from an exported tokenizer: the role of each
special token, the templates that wrap a single text and a pair, and the
model's maximum input length. Each sweep run is exported once per target.
_Avoid_: profile, preset, model config
