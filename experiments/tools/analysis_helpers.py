"""Read tracked GLiNER runs from MLflow and score their saved test predictions.

Shared by the analysis scripts of the experiments that train GLiNER models
through `slm4ie/evaluation/gliner_training.py`: each finds its tracked seeded
runs, downloads the predictions they saved once, scores them per document, and
reads a comparison's paired interval against its margin.
"""

import gzip
import hashlib
import json
import statistics
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from slm4ie.evaluation.scoring import Counts, DocumentScore, score_document
from slm4ie.utils.mlflow import resolve_tracking_uri

# ===============================
# Helpers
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
