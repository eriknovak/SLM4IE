"""Analysis code more than one experiment's analysis.py shares.

Two groups. The GLiNER helpers serve the experiments that train GLiNER models
through `slm4ie/evaluation/gliner_training.py`: each finds its tracked seeded
runs, downloads the predictions they saved once, scores them per document, and
reads a comparison's paired interval against its margin. The pretraining
helpers table a pretokenized corpus and a run's training settings.

An analysis.py imports it through the same lookup as `create_assets`: it walks up
to the `experiments` folder and puts `tools/` on the import path.
"""

import gzip
import hashlib
import json
import statistics
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from create_assets import save_table
from slm4ie.evaluation.scoring import Counts, DocumentScore, score_document
from slm4ie.utils.mlflow import resolve_tracking_uri

# ===============================
# Constants
# ===============================

# the thresholds a GLiNER run may be picked at on validation: its prediction floor up to
# this, in these steps (modernbert-gliner-slovenian D8)
HIGHEST_THRESHOLD = 0.95
THRESHOLD_STEP = 0.05

# ===============================
# GLiNER runs
# ===============================


def find_runs(mlflow_experiment: str, filter_string: str) -> list[Any]:
    """Find an MLflow experiment's runs that match a filter.

    Args:
        mlflow_experiment: The MLflow experiment name, such as `slm4ie/<slug>`.
        filter_string: The MLflow search filter.

    Returns:
        The matching runs.

    Raises:
        ValueError: If the MLflow experiment does not exist.
    """
    from mlflow import MlflowClient

    client = MlflowClient(resolve_tracking_uri(None))
    experiment = client.get_experiment_by_name(mlflow_experiment)
    if experiment is None:
        raise ValueError(f"MLflow experiment {mlflow_experiment!r} not found at {resolve_tracking_uri(None)}")
    return client.search_runs([experiment.experiment_id], filter_string=filter_string, max_results=10_000)


def seeded_runs(mlflow_experiment: str) -> list[dict[str, Any]]:
    """List an experiment's finished tracked seeded runs, and any unseeded baseline run as seed 0.

    The released model's run of the backbone experiment carries no seed tag, so it is listed as seed 0.

    Args:
        mlflow_experiment: The MLflow experiment name.

    Returns:
        One dict per run: `run_id`, `variant`, `backbone`, `seed`, `params` and `metrics`.
    """
    found = find_runs(
        mlflow_experiment, "tags.tier = 'tracked' and tags.type = 'baseline' and attributes.status = 'FINISHED'"
    )
    return [
        {
            "run_id": run.info.run_id,
            "variant": run.data.tags["variant"],
            "backbone": run.data.tags.get("backbone", run.data.tags["variant"]),
            "seed": int(run.data.tags.get("seed", 0)),
            "params": run.data.params,
            "metrics": run.data.metrics,
        }
        for run in found
    ]


def predictions_dir(run_id: str, data_dir: Path) -> Path:
    """Download a run's saved predictions once, into an experiment's interim folder.

    Args:
        run_id: The MLflow run.
        data_dir: The data folder of the experiment the run belongs to.

    Returns:
        The folder holding the run's `<split>-<dataset>.jsonl.gz` files.
    """
    from mlflow import MlflowClient

    target = data_dir / "interim" / "run-predictions" / run_id
    if not (target / "predictions").is_dir():
        target.mkdir(parents=True, exist_ok=True)
        MlflowClient(resolve_tracking_uri(None)).download_artifacts(run_id, "predictions", str(target))
    return target / "predictions"


def score_predictions(
    folder: Path, gold: Mapping[str, list[dict[str, Any]]], split: str = "test", threshold: float | None = None
) -> dict[str, dict[str, DocumentScore]]:
    """Score one run's saved predictions of one split per document.

    Args:
        folder: The run's predictions folder.
        gold: The split's documents per dataset name.
        split: `test` or `val`.
        threshold: Keep only spans scored over it, for predictions saved down to a floor with their scores;
            every saved span is scored when omitted.

    Returns:
        Per dataset, each document's counts keyed by `<dataset>/<id>`.
    """
    scores = {}
    for dataset, examples in gold.items():
        with gzip.open(folder / f"{split}-{dataset}.jsonl.gz", "rt", encoding="utf-8") as lines:
            predicted = {line["id"]: line["spans"] for line in map(json.loads, lines)}
        if threshold is not None:
            predicted = {key: [s for s in spans if s["score"] > threshold] for key, spans in predicted.items()}
        scores[dataset] = {
            f"{dataset}/{example['id']}": score_document(predicted[example["id"]], example["spans"])
            for example in examples
        }
    return scores


def strict_counts(scores: Mapping[str, dict[str, DocumentScore]], datasets: list[str]) -> dict[str, Counts]:
    """Gather the strict counts of the documents of some datasets.

    Args:
        scores: One run's document scores per dataset.
        datasets: The datasets to pool.

    Returns:
        Strict counts keyed by document.
    """
    return {key: score.strict for dataset in datasets for key, score in scores[dataset].items()}


def pooled_counts(scores: Mapping[str, dict[str, DocumentScore]], datasets: list[str], rule: str = "strict") -> Counts:
    """Pool one run's counts over the documents of some datasets.

    Args:
        scores: One run's document scores per dataset.
        datasets: The datasets to pool.
        rule: `strict`, `relaxed` or `partial`.

    Returns:
        The pooled counts, whose F1 is the micro F1.
    """
    return sum((getattr(s, rule) for d in datasets for s in scores[d].values()), Counts())


def mean_sd(values: list[float]) -> tuple[float, float | None]:
    """Mean and sample standard deviation; no deviation for one value.

    Args:
        values: The per-seed values.

    Returns:
        The mean and the deviation.
    """
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def comparison_outcome(low: float, high: float, margin: float) -> str:
    """Read a comparison clause's interval against its margin.

    Args:
        low: The interval's lower bound.
        high: The interval's upper bound.
        margin: The margin, in the interval's unit.

    Returns:
        better, worse, equivalent or undecided.
    """
    if low > margin:
        return "better"
    if high < -margin:
        return "worse"
    if -margin <= low and high <= margin:
        return "equivalent"
    return "undecided"


def normalised_hash(text: str) -> str:
    """Hash a text after folding case and whitespace, to find a document shared between splits.

    Args:
        text: The document text.

    Returns:
        The hex digest.
    """
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


def threshold_grid(floor: float) -> list[float]:
    """List the thresholds a run may be picked at, from the prediction floor up.

    Args:
        floor: The lowest score the predictions were saved down to.

    Returns:
        The thresholds, rounded to the grid's step.
    """
    count = round((HIGHEST_THRESHOLD - floor) / THRESHOLD_STEP) + 1
    return [round(floor + index * THRESHOLD_STEP, 2) for index in range(count)]


def pick_threshold(
    folder: Path, val_gold: dict[str, list[dict[str, Any]]], pooled: list[str], grid: list[float]
) -> tuple[float, float]:
    """Pick the threshold with the highest pooled validation strict span F1, the lower on a tie.

    Args:
        folder: The run's predictions folder.
        val_gold: The pooled validation documents per dataset name.
        pooled: The validation sets pooled for the pick.
        grid: The thresholds to try, in ascending order.

    Returns:
        The picked threshold and its pooled validation strict span F1.
    """
    best, best_f1 = grid[0], -1.0
    for threshold in grid:
        f1 = pooled_counts(score_predictions(folder, val_gold, "val", threshold), pooled).f1
        if f1 > best_f1:
            best, best_f1 = threshold, f1
    return best, best_f1


# ===============================
# Pretraining corpus and run settings
# ===============================


def corpus_dataset_tables(manifest: dict, name: str, tables: Path) -> None:
    """Write the summary, fields and per-source statistics tables of a pretokenized corpus.

    Args:
        manifest: The corpus's pretokenize manifest, with `totals` and per-source `counts`.
        name: The dataset name the tables carry, `dataset-<name>-<kind>.csv`.
        tables: The record's tables folder.
    """
    totals = manifest["totals"]
    save_table(
        [
            {"statistic": "documents", "value": totals["train"]["documents"], "note": "training split"},
            {"statistic": "sources", "value": len(manifest["counts"]), "note": ""},
            {"statistic": "tokens", "value": totals["train"]["tokens"], "note": "training split"},
            {"statistic": "samples", "value": totals["train"]["samples"], "note": "1,024-token sequences"},
            {
                "statistic": "validation documents",
                "value": totals["validation"]["documents"],
                "note": "held out by document",
            },
            {"statistic": "validation tokens", "value": totals["validation"]["tokens"], "note": ""},
        ],
        tables / f"dataset-{name}-summary.csv",
    )
    save_table(
        [
            {
                "field": "input_ids",
                "type": "numeric",
                "distinct": "",
                "values": "",
            },
            {
                "field": "source",
                "type": "categorical",
                "distinct": len(manifest["counts"]),
                "values": ", ".join(sorted(manifest["counts"])[:5]),
            },
            {"field": "split", "type": "categorical", "distinct": 2, "values": "train, validation"},
        ],
        tables / f"dataset-{name}-fields.csv",
    )
    rows = [
        {
            "source": source,
            "documents": counts["train"]["documents"],
            "tokens": counts["train"]["tokens"],
            "validation_documents": counts["validation"]["documents"],
            "validation_tokens": counts["validation"]["tokens"],
        }
        for source, counts in manifest["counts"].items()
    ]
    save_table(sorted(rows, key=lambda row: -row["documents"]), tables / f"dataset-{name}-statistics.csv")


def training_settings(config: dict, keys: tuple[str, ...]) -> list[dict[str, object]]:
    """Read the training settings a record cites from a run's resolved config.

    Args:
        config: The run's resolved training config.
        keys: The dotted keys to read, such as `optimizer.lr`.

    Returns:
        One row per setting, its dotted key and its value as written.
    """
    rows = []
    for key in keys:
        value = config
        for part in key.split("."):
            value = value[part]
        rows.append({"key": key, "value": str(value)})
    return rows
