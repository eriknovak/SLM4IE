r"""Rescore the stored LLM answers of ie-benchmark-slovenian on the current test documents (D11, D4).

The two LLMs the benchmark's C1 compared, the picked Claude model and the picked
local model, answered the ssj500k and SUK test splits as they stood then. The
splits were rebuilt since. This script downloads the newest full test run of each
model on each set, keeps only the documents the current test files hold, and
rescores them with the benchmark's own scorer. It then reads the local model minus
the Claude model on the ssj500k documents, the SUK documents and both pooled, with
the benchmark's paired document bootstrap, and applies D11: the margin Δ is 3 points
when the pooled interval is at most 3 points wide, otherwise its width rounded up
to a whole point.

It writes `tables/llm-rescore-pooled-interval-by-test-set.csv`, one row per test
set (ssj500k, suk, pooled), logs the counts of current documents with and without
a stored answer per model, and prints Δ. It starts no MLflow run.

Run it with:

    ~/.claude/skills/exp/scripts/tracking-env.sh -- uv run --group analysis --group evaluation \
        python experiments/programmes/zero-shot-ie-slovenian/2026-11-30-gliner-backbones-slovenian/rescore_llm_answers.py
"""

import argparse
import functools
import csv
import importlib.util
import logging
import math
import sys
from pathlib import Path
from collections.abc import Mapping
from typing import Any

from mlflow.tracking import MlflowClient

from slm4ie.evaluation.run import SplitScore, score_split
from slm4ie.evaluation.scoring import Counts, DocumentScore, paired_difference_interval

# ===============================
# Logging
# ===============================

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

HERE = Path(__file__).resolve().parent
TABLES_DIR = HERE / "tables"
TABLE_NAME = "llm-rescore-pooled-interval-by-test-set"
BENCHMARK_DIR = HERE.parent / "2026-11-06-ie-benchmark-slovenian"
BENCHMARK_ANALYSIS = BENCHMARK_DIR / "analysis.py"
BENCHMARK_PICKS = BENCHMARK_DIR / "tables" / "benchmark-models-picks-by-model.csv"
# the two arms C1 of the benchmark compared
ARMS = ("local", "claude")
# the benchmark's test sets D4 pools, by table name
POOLED_SETS = ("ssj500k", "suk")
POOLED = "pooled"
POINTS_PER_UNIT = 100
# D11: the margin in points when the pooled interval is no wider than this
DEFAULT_MARGIN_POINTS = 3
# the width in points is rounded here before it is rounded up, so float noise cannot add a point
WIDTH_DECIMALS = 6

# ===============================
# Helpers
# ===============================


@functools.cache
def benchmark() -> Any:
    """Import the benchmark's `analysis.py`, whose run selection and answer reading this script reuses.

    Returns:
        The imported module.

    Raises:
        FileNotFoundError: If the benchmark's analysis script is missing.
    """
    if not BENCHMARK_ANALYSIS.is_file():
        raise FileNotFoundError(f"benchmark analysis {BENCHMARK_ANALYSIS} is missing")
    spec = importlib.util.spec_from_file_location("ie_benchmark_analysis", BENCHMARK_ANALYSIS)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load benchmark analysis {BENCHMARK_ANALYSIS}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def picked_models() -> dict[str, str]:
    """Read the model each arm picked for C1 from the benchmark's picks table.

    Returns:
        Arm -> picked model key, for `ARMS`.

    Raises:
        ValueError: If an arm has not exactly one picked model.
    """
    with BENCHMARK_PICKS.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    picks = {arm: [r["model"] for r in rows if r["arm"] == arm and r["picked"] == "True"] for arm in ARMS}
    for arm, models in picks.items():
        if len(models) != 1:
            raise ValueError(f"arm {arm!r} has {len(models)} picked models in {BENCHMARK_PICKS.name}: {models}")
    return {arm: models[0] for arm, models in picks.items()}


def newest_test_runs(client: MlflowClient, models: dict[str, str]) -> dict[tuple[str, str], Any]:
    """Select the newest full test run of each picked model on each pooled test set, as the benchmark does.

    Args:
        client: An MLflow client on the tracking server.
        models: Arm -> picked model key.

    Returns:
        `(model key, entry)` -> the run, for each picked model and each pooled test set's entry.

    Raises:
        KeyError: If a run's backend and model are not in the benchmark's model list.
        RuntimeError: If a picked model has no full test run on a pooled test set.
    """
    index = benchmark().model_index(benchmark().MODELS_CONFIG)
    entries = {benchmark().TEST_SETS[name] for name in POOLED_SETS}
    wanted = {(model, entry) for model in models.values() for entry in entries}
    runs: dict[tuple[str, str], Any] = {}
    for run in benchmark().finished_tracked_runs(client):
        params, tags = run.data.params, run.data.tags
        if params.get("split") != "test" or params.get("entry") not in entries:
            continue
        if params.get("window_budget") != benchmark().NO_BUDGET or tags.get("examples") != benchmark().CLAUSE_EXAMPLES:
            continue
        backend_model = (params["backend"], params["model"])
        if backend_model not in index:
            raise KeyError(f"run {run.info.run_id} ran {backend_model}, which the model list does not hold")

        # runs come newest first, so the first run of a cell is the newest
        cell = (index[backend_model][0], params["entry"])
        if cell in wanted:
            runs.setdefault(cell, run)

    if wanted - runs.keys():
        raise RuntimeError(f"no full test run for {sorted(wanted - runs.keys())}")
    return runs


def rescore(client: MlflowClient, runs: dict[tuple[str, str], Any], model_key: str, entry: str) -> SplitScore:
    """Rescore one model's stored answers on the current test documents of an entry.

    Args:
        client: An MLflow client on the tracking server.
        runs: The runs of `newest_test_runs`.
        model_key: The model's key in the benchmark's model list.
        entry: Task registry entry, such as `ner/suk`.

    Returns:
        The counts per current document the model has an answer for; answers of documents no longer in the
        test file are left out by the scorer.
    """
    run = runs[(model_key, entry)]
    documents = benchmark().read_split(entry, "test")
    answers = benchmark().read_answers(client, run.info.run_id)
    logger.info("model=%s entry=%s run=%s answers=%d", model_key, entry, run.info.run_id, len(answers))
    return score_split(documents, answers, benchmark().entry_labels()[entry])


def interval_row(
    test_set: str, current: int, local: Mapping[str, DocumentScore], claude: Mapping[str, DocumentScore]
) -> dict[str, Any]:
    """Score both models on the documents both answered and bootstrap local minus Claude on strict F1.

    Args:
        test_set: The row's name: `ssj500k`, `suk` or `pooled`.
        current: The number of current test documents in the set.
        local: The local model's counts per answered document.
        claude: The Claude model's counts per answered document.

    Returns:
        The table row, with strict, relaxed and partial-overlap F1 per model.
    """
    both = local.keys() & claude.keys()
    local_counts = {doc: local[doc].strict for doc in both}
    claude_counts = {doc: claude[doc].strict for doc in both}
    difference = paired_difference_interval(local_counts, claude_counts)
    f1 = {
        f"{arm}_{rule}_f1": sum((getattr(scores[doc], rule) for doc in both), Counts()).f1
        for arm, scores in (("local", local), ("claude", claude))
        for rule in ("strict", "relaxed", "partial")
    }
    return {
        "test_set": test_set,
        "documents": current,
        "local_documents_answered": len(local),
        "claude_documents_answered": len(claude),
        "documents_scored": len(both),
        **f1,
        "difference": difference.estimate,
        "difference_low": difference.low,
        "difference_high": difference.high,
        "interval_width": difference.high - difference.low,
    }


def margin_points(width: float) -> int:
    """Apply D11 to an interval width.

    Args:
        width: The pooled interval's width in strict F1 units, a share and not points.

    Returns:
        3 when the width is at most 3 points, otherwise the width in points rounded up to a whole point.
    """
    points = round(width * POINTS_PER_UNIT, WIDTH_DECIMALS)
    return DEFAULT_MARGIN_POINTS if points <= DEFAULT_MARGIN_POINTS else math.ceil(points)


# ===============================
# Main function
# ===============================


def rescore_llm_answers() -> list[dict[str, Any]]:
    """Rescore the picked LLMs' stored answers on the current test files and bootstrap their difference.

    Returns:
        The table rows: ssj500k, suk and pooled.
    """
    # read the picks and select their newest test runs
    models = picked_models()
    client = MlflowClient()
    runs = newest_test_runs(client, models)

    # score each set apart, and pool the documents under entry-prefixed ids
    rows = []
    pooled: dict[str, dict[str, DocumentScore]] = {arm: {} for arm in ARMS}
    pooled_current = 0
    for name in POOLED_SETS:
        entry = benchmark().TEST_SETS[name]
        current = {d["id"] for d in benchmark().read_split(entry, "test")}
        scores = {arm: rescore(client, runs, models[arm], entry) for arm in ARMS}
        for arm in ARMS:
            logger.info(
                "set=%s model=%s current=%d answered=%d lacking=%d",
                name,
                models[arm],
                len(current),
                len(scores[arm].documents),
                len(current - scores[arm].documents.keys()),
            )
            pooled[arm].update({f"{entry}:{doc}": s for doc, s in scores[arm].documents.items()})
        rows.append(interval_row(name, len(current), scores["local"].documents, scores["claude"].documents))
        pooled_current += len(current)

    # read the pooled documents
    rows.append(interval_row(POOLED, pooled_current, pooled["local"], pooled["claude"]))
    return rows


def get_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed arguments.
    """
    return argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0]).parse_args()


def main(args: argparse.Namespace) -> None:
    """Write the table, log each row and print the margin.

    Args:
        args: Parsed command-line arguments.
    """
    rows = rescore_llm_answers()

    # write the table
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    benchmark().save_table(rows, TABLES_DIR / f"{TABLE_NAME}.csv", columns=list(rows[0]))

    # report each row, then the margin D11 sets from the pooled width
    for row in rows:
        logger.info(
            "set=%s scored=%d local=%.4f claude=%.4f diff=%.4f [%.4f, %.4f] width=%.2f points",
            row["test_set"],
            row["documents_scored"],
            row["local_strict_f1"],
            row["claude_strict_f1"],
            row["difference"],
            row["difference_low"],
            row["difference_high"],
            row["interval_width"] * POINTS_PER_UNIT,
        )
    width = rows[-1]["interval_width"]
    print(f"pooled interval width {width * POINTS_PER_UNIT:.2f} points")
    print(f"Δ = {margin_points(width)} points")


if __name__ == "__main__":
    main(get_args())
