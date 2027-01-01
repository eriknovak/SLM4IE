"""Compare matched fine-tuning runs in percentage points.

Args:
    --results: Folder of task/variant/seed directories with counts.csv and run_id.txt.
    --output: Destination for the comparison tables.
    --validation-only: Ignore test rows and select durations on validation alone.

Example:
    python compare_scores.py --results runs --output tables --validation-only
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from table_rules import save_table  # noqa: E402

# ===============================
# Defaults
# ===============================

# observed exports in the corpus-length record's validation-loss-by-tokens.csv
TOKENS = {"pilot-length": 66_838_751_852, "four-pass": 113_481_152_741, "six-pass": 170_219_472_619}
VARIANTS = tuple(TOKENS)
SEEDS = (1, 2, 3)
PRIMARY = {"ner": "strict_f1", "pos": "accuracy", "parse": "las"}
BOOTSTRAP_SEED = 107
DEFAULT_DRAWS = 10_000

# ===============================
# Helper Functions
# ===============================


def verify_identity(folder, task, variant, seed):
    """Reject misplaced models before reusing a fit or attributing its scores."""
    metadata = json.loads((folder / "model.json").read_text())
    if (metadata["task"], metadata["variant"], metadata["seed"]) != (task, variant, seed):
        raise ValueError(f"Model identity mismatch at {folder}")


def _expected_cells(task: str, validation_only: bool):
    if task == "ner":
        splits = [("val", "suk")]
        if not validation_only:
            splits.extend([("test", "suk"), ("test", "janes_tag")])
        metrics = ["strict_f1", "relaxed_f1", "partial_f1"]
    else:
        splits = [("val", "ssj_ud")] if validation_only else [("val", "ssj_ud"), ("test", "ssj_ud")]
        metrics = ["las", "uas"]
        if task == "pos":
            registry = Path(__file__).resolve().parents[4] / "configs/data/tasks.yaml"
            tags = yaml.safe_load(registry.read_text())["entries"]["pos/ssj_ud"]["labels"]
            metrics = ["accuracy", *(f"accuracy_{tag}" for tag in tags)]
    return {(split, dataset, metric) for split, dataset in splits for metric in metrics}


def _read_run(folder: Path, validation_only: bool, expected, groups):
    counts = defaultdict(dict)
    with (folder / "counts.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if validation_only and row["split"] == "test":
                continue
            key = row["split"], row["dataset"], row["metric"]
            document = row["document"]
            numerator, denominator = int(row["numerator"]), int(row["denominator"])
            if not document or document in counts[key] or not 0 <= numerator <= denominator:
                raise ValueError(f"{folder}: invalid or repeated counts for {key} document {document!r}")
            counts[key][document] = numerator, denominator

    # all metrics and both grammar tasks must use the same documents
    if counts.keys() != expected:
        raise ValueError(f"{folder}: missing or unexpected metric cells: {counts.keys() ^ expected}")
    for (split, dataset, metric), rows in counts.items():
        ids = groups.setdefault((split, dataset), set(rows))
        if rows.keys() != ids:
            raise ValueError(f"{folder}: unpaired documents on {split} {dataset} {metric}")
    return counts


def _resample(counts: np.ndarray, draws: int):
    # identical draws for every metric on the same ordered document set
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    size = len(counts)
    weights = rng.multinomial(size, np.full(size, 1 / size), size=draws).astype(float)
    totals = (weights @ counts.reshape(size, -1)).reshape(draws, len(VARIANTS), len(SEEDS), 2)

    # rare tags can disappear from a draw, omit it for every variant
    totals = totals[(totals[..., 1] > 0).all(axis=(1, 2))]
    scores = 100 * totals[..., 0] / totals[..., 1]
    seeds = rng.integers(len(SEEDS), size=(len(scores), 1, len(SEEDS)))
    return scores.mean(axis=2), np.take_along_axis(scores, seeds, axis=2).mean(axis=2)


def _interval(samples: np.ndarray, name: str):
    low, high = np.quantile(samples, [0.025, 0.975]) if len(samples) else (None, None)
    error = samples.std(ddof=1) if len(samples) > 1 else None
    return {f"{name}_low": low, f"{name}_high": high, f"{name}_se": error}


def _summary(values: np.ndarray, documents: np.ndarray, joint: np.ndarray):
    return {
        **_interval(documents, "document"),
        **_interval(joint, "joint"),
        "valid_draws": len(documents),
        "seed_sd": values.std(ddof=1),
        "seed_min": values.min(),
        "seed_max": values.max(),
    }


def _report_metric(tables, key, counts, run_ids, draws):
    # sum document counts before computing each seed's score
    totals = counts.sum(axis=0)
    if (totals[..., 1] == 0).any():
        raise ValueError(f"Zero denominator in {key}")
    scores = 100 * totals[..., 0] / totals[..., 1]
    documents, joint = _resample(counts, draws)
    if key["task"] == "pos":
        key = dict(key, documents_with_targets=int((counts[:, 0, 0, 1] > 0).sum()))
    else:
        key = dict(key, documents_with_targets=None)

    # scale both intervals by the same tokens per corpus pass
    if key["metric"] == PRIMARY[key["task"]]:
        lengths = np.diff(list(TOKENS.values())) / (TOKENS["six-pass"] / 6)
        early, late = np.diff(scores.mean(axis=1)) / lengths
        tables["gain-change-by-task"].append(
            {
                **key,
                "early_points_per_pass": early,
                "late_points_per_pass": late,
                "change_points_per_pass": late - early,
                **_interval(np.diff(np.diff(documents, axis=1) / lengths, axis=1).ravel(), "document"),
                **_interval(np.diff(np.diff(joint, axis=1) / lengths, axis=1).ravel(), "joint"),
            }
        )

    # report each run and the mean across seeds
    for i, variant in enumerate(VARIANTS):
        row = {**key, "variant": variant, "pretraining_tokens": TOKENS[variant]}
        if key["metric"] == PRIMARY[key["task"]]:
            noise = np.diff(scores[i])
            tables["seed-control-by-duration"].append(
                {
                    **row,
                    "seed_two_minus_one": noise[0],
                    "seed_three_minus_two": noise[1],
                    "seed_three_minus_one": scores[i, 2] - scores[i, 0],
                }
            )
        for j, seed in enumerate(SEEDS):
            tables["score-by-run"].append(
                {**row, "seed": seed, "score_points": scores[i, j], "run_id": run_ids[variant, seed]}
            )
        tables["score-by-duration"].append(
            {**row, "score_points": scores[i].mean(), **_summary(scores[i], documents[:, i], joint[:, i])}
        )

    # subtract the shorter duration within each matched seed and draw
    for i, j in combinations(range(len(VARIANTS)), 2):
        delta = scores[j] - scores[i]
        tables["difference-by-duration"].append(
            {
                **key,
                "variant": VARIANTS[j],
                "reference": VARIANTS[i],
                "difference_points": delta.mean(),
                **_summary(delta, documents[:, j] - documents[:, i], joint[:, j] - joint[:, i]),
                **{f"seed_{seed}": value for seed, value in zip(SEEDS, delta)},
                "same_direction": bool((delta > 0).all() or (delta < 0).all()),
            }
        )

    # keep the observed validation winner fixed when measuring its paired error
    if key["split"] == "val" and key["metric"] == PRIMARY[key["task"]]:
        for method, samples in (("document", documents), ("joint", joint)):
            _retain(tables, key, scores.mean(axis=1), method, samples)


def _retain(tables, key, means, method, samples):
    if len(samples) < 2:
        raise ValueError(f"Too few finite bootstrap draws for {key}")

    best = means.argmax()
    errors = (samples[:, [best]] - samples).std(axis=0, ddof=1)
    for i, variant in enumerate(VARIANTS):
        gap = means[best] - means[i]
        tables["retention-by-duration"].append(
            {
                **key,
                "resampling": method,
                "variant": variant,
                "best": VARIANTS[best],
                "score_points": means[i],
                "gap_points": gap,
                "paired_se": errors[i],
                "retained": bool(gap <= errors[i]),
            }
        )


def _recommend(tables):
    for method in ("document", "joint"):
        retained = {task: [] for task in PRIMARY}
        for row in tables["retention-by-duration"]:
            if row["resampling"] == method and row["retained"]:
                retained[row["task"]].append(row["variant"])

        # read every list in increasing order of pretraining cost
        common = next((v for v in VARIANTS if all(v in choices for choices in retained.values())), None)
        for task, choices in retained.items():
            tables["recommendation-by-task"].append(
                {
                    "task": task,
                    "metric": PRIMARY[task],
                    "resampling": method,
                    "task_choice": choices[0],
                    "task_tokens": TOKENS[choices[0]],
                    "common_choice": common,
                    "common_tokens": TOKENS.get(common),
                }
            )


# ===============================
# Main Function
# ===============================


def compare(results: Path, output: Path, draws: int = DEFAULT_DRAWS, *, validation_only: bool = False) -> None:
    """Write all paired comparisons, raising ValueError for unpaired input.

    Args:
        results: Root of the three tasks' run folders.
        output: Directory named tables for scores, differences in points and recommendations.
        draws: Number of paired bootstrap replicates.
        validation_only: Ignore all test counts.
    """
    if draws < 2:
        raise ValueError(f"At least two bootstrap replicates required, got {draws}")

    tables, groups, seen = defaultdict(list), {}, set()
    for task in PRIMARY:
        expected = _expected_cells(task, validation_only)
        folders = {(v, s): results / task / v / str(s) for v, s in product(VARIANTS, SEEDS)}
        runs = {run: _read_run(folder, validation_only, expected, groups) for run, folder in folders.items()}
        run_ids = {run: (folder / "run_id.txt").read_text().strip() for run, folder in folders.items()}
        for (variant, seed), folder in folders.items():
            verify_identity(folder, task, variant, seed)
            run_id = run_ids[variant, seed]
            if not run_id or run_id in seen:
                raise ValueError(f"{folder}: missing or repeated run ID {run_id!r}")
            seen.add(run_id)

        # align documents across the nine runs before drawing weights
        for cell, rows in next(iter(runs.values())).items():
            documents = sorted(rows)
            raw = [[run[cell][document] for run in runs.values()] for document in documents]
            counts = np.asarray(raw, dtype=float).reshape(len(documents), len(VARIANTS), len(SEEDS), 2)
            split, dataset, metric = cell
            key = dict(task=task, split=split, dataset=dataset, metric=metric, documents=len(documents))
            _report_metric(tables, key, counts, run_ids, draws)

    _recommend(tables)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        save_table(rows, output / f"{name}.csv")


def get_args():
    parser = argparse.ArgumentParser(description="Compare matched duration runs.")
    parser.add_argument("--results", required=True, type=Path, help="Root of the task run directories")
    parser.add_argument("--output", required=True, type=Path, help="Output table directory")
    parser.add_argument("--validation-only", action="store_true", help="Ignore test rows")
    return parser.parse_args()


def main():
    args = get_args()
    compare(args.results, args.output, validation_only=args.validation_only)


if __name__ == "__main__":
    main()
