# CLAUDE.md

Project-specific guidance for working in SLM4IE. Global Python and writing rules
in `~/.claude/` still apply; this file only records what is specific to this
repository.

## What this project is

Small language models for zero-shot information extraction across European
languages, with emphasis on Slovenian. It is a **collection of experiments**,
not a service: each one tests a hypothesis, they may depend on each other or
stand alone, and the shared machinery exists to run them.

Three kinds of machinery every experiment draws on:

- Pretraining-corpus preparation (download, extract, curate).
- Tokenizer + model training (SLURM-friendly, MLflow-tracked).
- Evaluation on Slovenian benchmarks (NER, SA, SuperGLUE, etc.) driven by
  the `tasks.yaml` registry.

See `experiments/README.md` for what has been tried and what it showed, and
`docs/` for setup, the data pipeline, corpus curation, the tokenizer sweep and
the dataset catalog. `CONTEXT.md` fixes the vocabulary — use its terms rather
than synonyms when writing code, configs or records.

## Environment

- **Python 3.13+** (pinned in `pyproject.toml` and `.python-version`).
- **uv** is the canonical package manager. Use `uv sync` to install and
  `uv run <cmd>` to execute scripts. Do not invoke `pip` directly.
- Dependencies are **named groups**, not extras: `uv sync` gives base + `dev`,
  and each workstream adds its own (`data`, `corpus`, `tokenizers`,
  `pretokenize`, `analysis`; all but `data` pull in `tracking` for MLflow;
  `docs` builds the showcase site). `pretokenize` installs alongside
  `tokenizers`, so one environment exports tokenizers and converts the corpus.
- **Ruff** is configured with `line-length = 120`, `target-version = "py313"`,
  double quotes, `docstring-code-format = true`. Match this when generating
  code; do not raise the line length.
- **pytest** lives under `tests/`. Run the whole suite with
  `uv run python scripts/run_test_suite.py run`. The `evaluation` group
  conflicts with `data`, `corpus`, `tokenizers`, `embeddings` and `pretokenize`,
  so no one environment holds every test's imports;
  the script packs the modules into passes and gives each pass its own
  environment under `.venv-tests/`. `plan` lists the passes (`--json` emits the
  CI matrix), `--pass N` runs one, `--skip-group G` leaves out the modules
  needing `G`, and trailing paths limit the run to the passes holding them.
  End-to-end pipeline runs carry the `slow` marker and run only with `--slow`.
  `uv run pytest <path>` still works for a subset, in an environment that
  holds that subset's groups.
- Every test module declares its dependency groups with
  `pytestmark = pytest.mark.dependency_groups("evaluation")`, or with no
  arguments when it needs only the base install. An undeclared module fails
  the run. CI runs one job per pass and skips the `analysis` group unless
  the `DATACHART_THEMES_TOKEN` secret is set.

## Repository layout

```text
experiments/ The experiments themselves — one folder per hypothesis, plus the
             findings book, glossary, and generated HTML report.
slm4ie/      Library code — importable modules only, no CLI logic.
scripts/     Thin CLI wrappers around slm4ie/. Argument parsing + config load.
             One script per pipeline, named verb + object, with one subcommand
             per step: prepare_datasets, curate_pretraining_corpus,
             sweep_tokenizers, pretokenize_corpus, finetune_encoders.
             run_test_suite is the one non-pipeline script: it runs the tests.
configs/     Shared registries only: the dataset catalogs, the task registry,
             the curation settings, the tokenizer sweep, the pretokenize
             registry and the shared fine-tuning config, each named for
             the subcommand that reads it.
slurm/       SLURM batch scripts for HPC training.
tests/       pytest suite mirroring slm4ie/, scripts/ and website/.
docs/        Operator documentation and agent-skill config (agents/).
website/     The showcase site: MkDocs sources, theme overrides, image assets.
data/        Gitignored symlink to /vault/data/SLM4IE/ (see Data layout).
logs/        Gitignored per-run logs written by the scripts.
```

When adding a new pipeline step, put the logic in `slm4ie/` and add a small
wrapper in `scripts/` that loads a YAML from `configs/`.

## Experiment layout

Records are stored by programme (labflow's programme layout):

```text
experiments/
  README.md                        the findings book: one chapter per programme
  GLOSSARY.md                      metrics, abbreviations, project terms
  report.html                      generated and gitignored; never hand-edited
  tools/                           create_assets.py, table_rules.py (shared helpers)
  reference/                       reference entries on methods and datasets
  programmes/<programme>/
    README.md                      the programme page: question, threads, beliefs
    figures/                       programme figures
    <slug>/
      README.md                    the record: hypothesis → decisions → findings → verdict
      configs/<type>-<factor>.yaml this experiment's dials
      analysis.py                  pulls MLflow runs → tables/ + figures/
      tables/*.csv  figures/*.svg  static, committed, linked from the record
  programmes/unassigned/<slug>/    an experiment in no programme (no page)
```

An experiment belongs to the programme whose folder holds it; the programme page
keeps no member list. The record's `category:` field still says what the
hypothesis is *about*, for PR labels and the `exp(<category>)` commit scope:
`data` (corpora, splits, filtering), `methods` (tokenizers, architectures,
training recipes), `validation` (metrics, benchmarks, evaluation protocol). The
HTML report is built from the labflow skill, never from a copy in the repo.

`pretraining-corpus-slovenian` and `tokenizer-sweep-slovenian` are reserved
slugs awaiting a hypothesis: their former configs are now shared registries
under `configs/`, the prior tokenizer-sweep runs are parked in MLflow under
`slm4ie/archive/`, and the write-ups of those runs live in `docs/notes/`.

Experiments may depend on each other. The dependency is explicit — the record's
frontmatter carries `builds_on: [<parent-slug>]` and its Hypothesis states what
the parent left open. An independent experiment leaves the field empty.

Naming derives from one choice, the slug, so it stays consistent everywhere:

| Thing  | Convention                                       | Example                                    |
| ------ | ------------------------------------------------ | ------------------------------------------ |
| Slug   | 2–4 kebab words naming what is under test        | `tokenizer-sweep-slovenian`                |
| Branch | `exp/<slug>`                                     | `exp/tokenizer-sweep-slovenian`            |
| MLflow | `slm4ie/<slug>`                                  | `slm4ie/tokenizer-sweep-slovenian`         |
| Config | `<type>-<factor>.yaml`, or `<type>-<setting>`    | `sweep-vocab-size.yaml`                    |
| Figure | `<config-stem>-<quantity>-by-<dimension>`        | `sweep-fertility-by-vocab.svg`             |

A dial's name says what the experiment varies (`sweep-vocab-size.yaml`); when
nothing varies it names the setting it fixes (`curation-south-slavic.yaml`).

Records concluded before the move to the programme layout keep their old
`slm4ie/<category>/<slug>` MLflow name, pinned on the record's `slug:` line.

Shared pipeline stages track lineage under `slm4ie/data/<stage>` instead
(`slm4ie/data/extract`, `slm4ie/data/tasks`); those runs belong to no
experiment.

The project's mission is language-specific, so the slug names the language when
it is a **fixed setting** (`tokenizer-sweep-slovenian`) and names a family when
language is the **factor under test** (`tokenizer-sweep-south-slavic`); a
genuinely language-agnostic experiment omits it (`dedup-threshold`). Every run
also carries a `language` tag (`sl`, or `sl,hr,sr`) so MLflow stays exactly
filterable.

## Data layout

Datasets live **outside the repo** at `/vault/data/SLM4IE/`. Never commit
data files; respect the `.gitignore`. `data/` in the repo is a gitignored
symlink to that root, so the paths below are reachable as `data/<tier>/…`. The
tree has eight tiers:

```text
raw/<key>/...                                  # prepare_datasets.py download
extracted/                                     # prepare_datasets.py extract
  <key>.jsonl
  <key>.annotations.jsonl.gz
pretrain/                                      # curate_pretraining_corpus.py run
  00_convert/<key>/*.jsonl.gz                    # datatrove `Document` shape
  01_language/ … 06_sentence_dedup/              # filter/spam/dedup stages
  07_statistics/
tasks/<task>/<dataset>/{train,val,test}.jsonl.gz  # prepare_datasets.py tasks
tokenization/<dataset>.jsonl.gz                # prepare_datasets.py tokenization
tokenizers/<sweep run>/                        # sweep_tokenizers.py artifacts
  _reports/                                      # the sweep comparison report
pretokenized/<corpus>/<tokenizer>-<length>/    # pretokenize_corpus.py run
  <format>/{train,validation}/  manifest.json    # pretokenized outputs for other projects
experiments/<slug>/                            # per-experiment derived data
  raw/ interim/ final/                           # as downloaded / partial / consumed
```

Everything above the `experiments/` tier is **shared data**: many experiments
read the same corpus, so it is never rebuilt per experiment. Only data an
experiment derives for itself goes under the `experiments/` tier. The six
records concluded before the programme layout keep their data under
`experiments/<category>/<slug>/`, where their Reproduce steps point.

Extraction produces two artifacts per dataset under `extracted/`, joined on the
fly downstream — never materialize a merged file:

- `<key>.jsonl` — text + `source` / `domain` / `doc_id` / `metadata`.
- `<key>.annotations.jsonl.gz` — gzipped per-document annotations (parallel
  arrays: `forms`, `lemmas`, `upos`, `feats`, `sentences`, plus `spans` when
  present).

Use `slm4ie.data.extract.records.iter_joined_records` to consume both together.

## Conversion routes — keep them separate

Downstream consumers fork after extraction or, for the pretokenized corpus,
after curation. There are four routes, and they own disjoint output trees:

1. **Pretraining (`curate_pretraining_corpus.py run`):** a thin CLI over
   `slm4ie/data/curate/run.py`, which runs eight sentinel-skippable stages
   (0–7) on top of [datatrove](https://github.com/huggingface/datatrove).
   Each stage is one module under `slm4ie/data/curate/stages/` (both dedup
   stages share `dedup.py`), registered in `stages/__init__.py`; read-only
   tools over a built corpus live in `curate/inspect/`.
   Stage 0 (`convert`) lifts `extracted/<key>.jsonl` into the `Document` shape
   (`text` / `id` / `metadata`, with `dataset` and `domain` for
   source-weighted sampling); stages 1–7 do language filtering, adult/SEO-spam
   removal, Gopher quality + repetition heuristics, exact + sentence dedup,
   and corpus statistics. Output:
   `pretrain/00_convert/ … pretrain/07_statistics/`.
   Driven by `configs/data/curate.yaml`. Each unit's sentinel records its
   lineage (config hash, stage version, input digest, document digest, shard
   set); a unit is rebuilt only when one changed, builds in `_partial/` and is
   swapped in after an integrity check. Every run brings the committed lock
   file `configs/data/curate.lock.yaml` up to date; `status` reports stale
   units and why.
   A stage's version is a hash of its module, so editing a stage's module
   reruns that stage; keep everything that changes a stage's output in it.
   The annotations sidecar is **not** read here — it would desync after any
   datatrove step that rewrites the text.

2. **Tasks (`prepare_datasets.py tasks`):** reads `configs/data/tasks.yaml`,
   a flat registry keyed `<task>/<dataset>`, and routes each entry to the
   converter backend that entry names (`slm4ie/data/tasks/converters/`), so one
   invocation spans every family. Outputs go to
   `tasks/<task>/<dataset>/<split>.jsonl.gz` using task-family schemas defined
   as TypedDicts in `slm4ie/data/schema.py`.
   - `spans` handles every `ner/*` entry and emits GLiNER-style output.
     Requires a `spans` field in the annotations payload.
   - `sentiment` handles `sentiment/*` entries with normalized
     `{negative, neutral, positive}` labels.
   - `pos` handles every `pos/*` entry (`{id, words, tags}`); it refuses
     sentences whose word and tag counts differ.
   - `superglue` handles every SuperGLUE-SL subtask, dissolved into
     `nli/`, `qa/`, `coref/`, `wsd/`, `commonsense/`. The `--variant`
     flag picks `humant` (default) or `googlemt`.

   Train/test isolation is enforced by each entry's `role` field
   (`finetune_and_eval`, `held_out`, or `finetune_only`, which keeps train
   for per-entry fine-tuning but counts as `held_out` in the isolation check),
   **not** by directory placement.
   Document-shaped sources use `source.kind: extracted`; task-native
   bundles (SuperGLUE-SL) bypass `extracted/` via `source.kind: raw`.

3. **Tokenizer quality (`prepare_datasets.py tokenization`):** reads
   `configs/data/tokenization.yaml`, writes `tokenization/<dataset>.jsonl.gz`.
   Lexicon-derived (Sloleks, etc.); never enters the pretraining corpus.

4. **Pretokenized corpus (`pretokenize_corpus.py run`):** reads
   `configs/data/pretokenize.yaml` and writes
   `pretokenized/<corpus>/<tokenizer>-<length>/` (library code in
   `slm4ie/data/pretokenize/`). Model training runs in other projects, so
   this route turns a curated corpus stage into each training project's
   layout: it tokenizes with an exported tokenizer, chunks at sentence
   boundaries, splits by document, and writes every output format an entry
   names from the same samples. Formats are registered writers
   (`formats/`: `mds`, `mds-streaming`, `parquet`); a new trainer's layout
   is a new writer, not a new script. `check` verifies an output against
   its manifest. See `docs/pretokenized-corpus.md`.

All routes skip existing outputs unless `--force` is passed and accept either
positional keys (`<task>/<dataset>` entry keys for the task route) or `--all`.

### Per-entry fine-tuning (shared machinery, not a conversion route)

`scripts/finetune_encoders.py run` fine-tunes pretrained encoders on the
`tasks/` entries (`--dry-run` prints the planned runs; `--all` skips unbuilt
entries). Library code is `slm4ie/finetune/`, which needs the `evaluation`
group. The shared fine-tuning config is `configs/evaluation/finetune.yaml`;
encoders come from `--encoder` or an experiment dial (`--dial`) merged over it.
Each encoder, entry, learning rate and seed is one MLflow run. The `search`
subcommand runs a dial's `search` block instead: one Optuna study per encoder
and entry (grid for ablations, TPE for optimising), picked on val, whose best
setting is rerun over the seeds and scored on test.

### Tokenizer-comparison sweep (shared machinery, not a conversion route)

Its settings are the shared registry `configs/tokenizers/sweep.yaml` and its
deps sit behind the `tokenizers` group. An experiment that varies the sweep
keeps its own dials under its slug's `configs/` and its findings in its record.
`scripts/sweep_tokenizers.py` (subcommands `sample`, `train`, `evaluate`,
`export`; library code in `slm4ie/tokenizers/`) trains six tokenizers across a
vocab sweep, scores them with six metrics, and exports each as a HuggingFace
tokenizer for LM-pretraining. `sample` is optional: it materializes the shared
seeded training sample + morpheme lexicon up front so reruns reuse an identical
persistent sample.

- It is a **consumer**, not a conversion route: it reads the deduplicated
  corpus (`pretrain/06_sentence_dedup/`) for training and
  `tokenization/sloleks.jsonl.gz` for the morpheme-derived gold, and writes
  artifacts + a report under `/vault/data/SLM4IE/tokenizers/`.
- Each backend is faithful to its original work (byte-level BPE, char-level
  charBPE, BERT WordPiece, SentencePiece Unigram, MorphBPE =
  constrained-training/standard-inference, MorphPiece = byte-level BPE +
  MorphTable).
- The morpheme gold is derived from Sloleks (`slm4ie/tokenizers/morphology.py`)
  and is **inflectional silver gold** — the morph metrics are offset-based
  relative comparators, not absolute morphology.
- Morph-Edit-Distance (raw, lower-better) and Morph-Consistency (F1) follow the
  MorphBPE paper (arXiv 2502.00894); MorphScore follows Arnett et al.
- Adding new tokenizers means new `@register_tokenizer` backends under
  `slm4ie/tokenizers/backends/`, not new scripts.

## Documentation style — Google-style docstrings (REQUIRED)

**Every public module, class, function, and method MUST have a Google-style
docstring.** This is the single most enforced rule in this codebase. No
exceptions for "small" or "obvious" functions, no reST syntax leaking in.

Banned (reST / Sphinx — never use):

- `::` literal-block marker, section underlines (`====`, `----`).
- Field lists: `:param x:`, `:returns:`, `:raises:`, `:rtype:`.
- Double backticks (`` ``code`` ``) for inline code — use single backticks.
- Directives like `.. note::`, `.. code-block::`, `.. deprecated::`.

Required shape:

```python
def extract(dataset: str, force: bool = False) -> Path:
    """Extract a raw dataset to unified JSONL.

    Args:
        dataset: Key from configs/data/extract.yaml.
        force: Re-extract even if the output already exists.

    Returns:
        Path to the produced `<key>.jsonl` file.

    Raises:
        KeyError: If `dataset` is not declared in the config.
    """
```

Type hints required on all public signatures. Use builtin generics (`list`,
`dict`, `X | None`); import from `typing` only what has no builtin form (`Any`,
`Callable`, etc.). Docstring `Args:` and `Returns:` omit types the signature
already carries.

### Formatting is enforced

The pre-commit hook (`.githooks/pre-commit`, enabled with
`git config core.hooksPath .githooks`) and CI (`.github/workflows/lint.yaml`)
reject Python that fails `ruff format --check` or `ruff check`, and Markdown
that fails `rumdl check`. Run `uv run ruff format` and `uv run rumdl fmt` on
the files you touched before committing. The report builder runs from the
labflow skill; the repo keeps no copy of it.

### Verify with ruff before claiming Python work is done

Ruff bundles pydocstyle, and `pyproject.toml` already pins
`[tool.ruff.lint.pydocstyle] convention = "google"`. Always run this against the
files you changed (or `slm4ie/ scripts/ experiments/` for a sweep) **before**
reporting a Python change as complete or committing it:

```bash
uv run ruff check --select D <changed-paths>
```

This catches missing docstrings (`D1xx`), formatting drift (`D2xx`), wording
(`D3xx`), section ordering and Google-convention violations (`D4xx`). Fix
every reported issue — do not silence with `# noqa` unless the rule is
genuinely wrong for that file, and then say why in the same line.

If the change touches argument lists or return types, also eyeball that
`Args:` / `Returns:` / `Raises:` still match the new signature; ruff
checks structure but not semantic agreement with the code.

## Conventions worth honoring

- Configs are YAML; never hardcode dataset URLs, paths, or hyperparameters in
  Python. Shared **registries** — anything every experiment reuses — live in
  `configs/`; an experiment's **dials** live in
  `experiments/programmes/<programme>/<slug>/configs/`. A shared registry is named for the
  subcommand that reads it, so `prepare_datasets.py extract` reads
  `configs/data/extract.yaml` and `curate_pretraining_corpus.py run` reads
  `configs/data/curate.yaml`.
- Secrets and ephemeral values (presigned download URLs, machine-local paths) go
  in a gitignored `*.local.yaml` sibling, which `load_yaml` deep-merges over
  the base config. The `.githooks/pre-commit` hook blocks presigned-URL
  credentials; enable it with `git config core.hooksPath .githooks`.
- Branch work happens in a git worktree under `.claude/worktrees/` (devflow
  tasks and labflow experiments alike); the main checkout stays on `main`.
  `.worktreelink` lists the untracked paths each worktree symlinks from the
  main checkout — `data`, `logs/`, `.env`, the `*.local.yaml` overlays — so
  every tree reads the same corpus and writes the same logs. A new shared
  gitignored path is added there.
- Scripts in `scripts/` should stay thin: parse args, load config, dispatch
  into `slm4ie/`. Don't hide library logic inside a script. A new step joins an
  existing script as a subcommand; a new script needs a pipeline of its own.
  Shared argument shapes (selection, workers, config paths, log dirs) come from
  `slm4ie/utils/cli.py`.
- Every data step is one package under `slm4ie/data/` with the same shape:
  `config.py` loads the step's registry from `configs/data/` into a `*Config`
  dataclass, `run.py` is the argv-free entry point the script calls,
  `tracking.py` logs to MLflow where the step tracks, and a backend-registry
  subpackage holds the pluggable implementations (`download/sources/`,
  `extract/extractors/`, `tokenization/lexicons/`, `tasks/converters/`,
  `curate/stages/`). `config.py` is always the YAML loader; `registry` names
  only in-code backend registries. Plumbing that knows nothing of the data
  tiers (`io`, `parallel`, `versioning`, `config`) lives in `slm4ie/utils/`,
  which never imports from `slm4ie/data/`.
- A parallel step's own pool is sized through `choose_workers` in
  `slm4ie/utils/parallel.py`, never from the core count alone (datatrove sizes
  curation stages 1–7 itself, and download stays at 4 threads): it takes the
  smallest of half the cores, the items and 80% of available memory divided by
  the step's memory per worker. That figure and the optional items-per-worker
  limit come from the `workers:` mapping of the step's registry, read by its
  `config.py` through `parse_worker_settings` in `slm4ie/utils/parallel.py`;
  without one it assumes 8 GB. See `docs/data-pipeline.md`, "Worker count by memory".
- Long-running steps show progress with tqdm, unless the library driving
  them already draws a bar (datatrove readers). Inside a parallel pool only
  one task draws it; `workers_quiet()` in `slm4ie/utils/parallel.py` tells
  worker code to stay silent.
- Annotated extractors should keep text and annotations split (see Data
  layout). Don't add a "merged" output without a strong reason.
- Every figure is drawn through `experiments/tools/create_assets.py`: an
  `analysis.py` imports it before building any chart and writes each figure
  with its `save_figure` (a figure or a zero-argument builder). The `slm4ie`
  datachart theme lives in the private `datachart-themes` repo
  (`datachart_themes.slm4ie`), installed with the `analysis` group over HTTPS (private repo, GitHub credentials needed);
  `pyproject.toml` names it in the `datachart.default_theme` entry-point
  group, so datachart starts every session in it and no `set_theme` call is
  made anywhere. Change the palette only in that repo, never switch a chart
  to another theme, and never overwrite `create_assets.py` from the labflow
  skill; `tests/experiments/test_create_assets.py` guards the default and
  the colour-blindness gate.
- Tests mirror the package: `slm4ie/<path>/<module>.py` is tested by
  `tests/<path>/test_<module>.py`, and a package's `__init__` by
  `test_registry.py` in the matching folder. A test that spans modules
  (`test_e2e.py`) sits in the folder of the package it drives.
- Tests under `tests/data/` use small fixtures committed in-tree; do not
  point tests at `/vault/data/SLM4IE/`.
- A test run leaves the repository tree unchanged: MLflow artifacts, run logs
  and every other output go to `tmp_path`, never to `mlruns/` or `logs/`.

## Things to avoid

- Committing data, model checkpoints, or `.env` files.
- Using `pip install` instead of `uv add` / `uv sync`.
- Bumping `line-length` above 120 to fit a long line — refactor instead.
- Cross-importing between `scripts/` modules; share via `slm4ie/`.
- Reintroducing the retired data tiers `processed/`, `final/`, `benchmarks/`,
  or the retired `--schema {gliner|conll|generic}` flag; only the GLiNER task
  schema remains.
- Adding a fifth conversion route alongside pretraining curation / task
  conversion / tokenization / pretokenization without discussing it first —
  the split is intentional. New task families belong as new entries in `tasks.yaml`,
  not as new scripts.

## Agent skills

### Issue tracker

Issues are tracked as GitHub issues in `eriknovak/SLM4IE` via the `gh` CLI.
See `docs/agents/issue-tracker.md`.

### Triage labels

Default canonical labels (`needs-triage`, `needs-info`, `ready-for-agent`,
`ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `CONTEXT.md` at the root is the only domain doc. There is no
`docs/adr/`; delivery decisions go in commit messages and PR bodies, experiment
decisions in the record's `## Decisions`.

## labflow

archetype: project-repo
