# Setup

Everything needed before running any pipeline. See
[data-pipeline.md](data-pipeline.md) for what to run once this is done.

## Requirements

- **Python** ≥ 3.13 (declared in [`pyproject.toml`](../pyproject.toml) and [`.python-version`](../.python-version))
- **[uv](https://docs.astral.sh/uv/)** — the canonical package and environment manager
- **Git** — for cloning the repository and CLARIN.SI dataset access
- **HuggingFace account** — required for gated datasets (e.g., `FineWeb-2`)
- **Disk space** — pretraining corpora total tens of GB; plan accordingly
- **GPU (optional)** — required for tokenizer/model training; CPU sufficient for data preparation

## Install dependencies

Clone the repository and create the virtual environment via `uv`:

```bash
git clone https://github.com/eriknovak/SLM4IE.git
cd SLM4IE
uv sync
```

This creates `.venv/` and installs the base plus the `dev` group, pinned in
`uv.lock` — about 10 packages, enough to read the configs and build
`experiments/report.html`. Every workstream beyond that is a named dependency
group, not an extra, so you install only what you are about to run:

| Group        | Pull in with                 | Needed for                                                                        |
| ------------ | ---------------------------- | --------------------------------------------------------------------------------- |
| `dev`        | (default)                    | `pytest`, `ruff`                                                                   |
| `tracking`   | (included by the four below) | MLflow — experiment runs and data-pipeline lineage                                 |
| `data`       | `uv sync --group data`       | download, extract, task and lexicon conversion (`prepare_datasets.py`)             |
| `corpus`     | `uv sync --group corpus`     | building the pretraining corpus (`prepare_datasets.py curate`, datatrove stack)    |
| `tokenizers` | `uv sync --group tokenizers` | training and scoring tokenizers (`sweep_tokenizers.py`)                            |
| `analysis`   | `uv sync --group analysis`   | an experiment's `analysis.py` — MLflow tables + datachart figures; pulls the private `datachart-themes` repo over HTTPS |

`uv sync --all-groups` installs everything.

Activate the environment for ad-hoc commands:

```bash
source .venv/bin/activate
```

Or prefix individual commands with `uv run` to skip activation.

## Enable the git hooks

The repository ships a pre-commit hook under `.githooks/` that blocks commits
containing presigned-URL credentials (`X-Amz-Signature` / `X-Amz-Credential`)
and refuses staged Python or Markdown that fails the format and lint checks.
Activate it once per clone:

```bash
git config core.hooksPath .githooks
```

The same checks run in CI (`.github/workflows/lint.yaml`) on every push and
pull request. Both read their settings from `pyproject.toml`: `[tool.ruff]` for
Python and `[tool.rumdl]` for Markdown. Fix findings with:

```bash
uv run ruff format <paths>   # Python formatting
uv run ruff check <paths>    # Python lint (docstrings included)
uv run rumdl fmt <paths>     # Markdown formatting and lint
```

The report builder runs from the labflow skill; the repo keeps no copy of it,
and git ignores the built `experiments/report.html`.

Secrets and ephemeral values (such as presigned download URLs) belong in a
gitignored `*.local.yaml` sibling overlay, which `load_yaml` deep-merges
over the matching base config — never in the committed YAML.

## HuggingFace authentication

Some datasets (e.g., `FineWeb-2`, gated corpora) require a HuggingFace access
token. Authenticate once via the unified `hf` CLI (shipped with
`huggingface_hub` ≥ 0.34, which replaces the deprecated `huggingface-cli`):

```bash
hf auth login
```

Paste a token from
[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) when
prompted. The token is stored under `~/.cache/huggingface/` and picked up
automatically by `huggingface_hub` and `datasets` — no `HF_TOKEN` environment
variable or `.env` file needed.

For non-interactive use (e.g., CI, SLURM), pass the token directly:

```bash
hf auth login --token "$HF_TOKEN"
```

To verify:

```bash
hf auth whoami
```

## Tests

The `evaluation` group conflicts with `data`, `corpus`, `tokenizers`,
`embeddings` and `pretokenize`, so the suite runs as two commands, the same
two the CI jobs run. The evaluation tests get an environment of their own:

```bash
# every test but the evaluation ones; tests/experiments needs the analysis group
uv run --group corpus --group data --group pretokenize --group tokenizers --group tracking --group analysis \
    pytest -m "not slow" --ignore=tests/evaluation --ignore=tests/finetune \
    --ignore=tests/scripts/test_evaluate_llms.py --ignore=tests/scripts/test_finetune_encoders.py

# the evaluation tests
UV_PROJECT_ENVIRONMENT=.venv-tests/evaluation uv run --group evaluation \
    pytest -m "not slow" tests/evaluation tests/finetune \
    tests/scripts/test_evaluate_llms.py tests/scripts/test_finetune_encoders.py
```

Without access to the private theme repo, drop `--group analysis` and add
`--ignore=tests/experiments`. Drop `-m "not slow"` to include the end-to-end
pipeline runs. `uv run --group <g> pytest <path>` runs a subset.
