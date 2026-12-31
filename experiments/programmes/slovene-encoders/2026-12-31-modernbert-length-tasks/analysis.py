"""Report the matched ModernBERT duration comparison and its frozen datasets.

Args:
    --final: Frozen data directory (default: experiment final directory).
    --results: Run directory (default: experiment interim/round-one).
    --datasets-only: Prepare split statistics before training (default: false).
Example:
    python experiments/programmes/slovene-encoders/2026-12-31-modernbert-length-tasks/analysis.py
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import mlflow
from datachart.charts import Histogram

from compare_scores import PRIMARY, SEEDS, VARIANTS, compare
from prepare_tasks import HERE, PROJECT, SLUG, digest, read_rows

EXPERIMENTS = next(p for p in HERE.parents if p.name == "experiments")
sys.path.insert(0, str(EXPERIMENTS / "tools"))
from create_assets import ONE_COLUMN, save_figure, save_table  # noqa: E402

REGISTERED = "64e47137b8eb16119290c28d218129be75d6a75d"
DATA = PROJECT / "data/experiments" / SLUG

# ===============================
# Dataset statistics
# ===============================


def statistics(final: Path, tables: Path) -> None:
    """Summarise the exact model inputs, grouped by split and document."""
    tables.mkdir(parents=True, exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    manifest = json.loads((final / "manifest.json").read_text())
    scope = []
    for dataset in ("suk", "janes_tag", "ssj_ud"):
        grammar = dataset == "ssj_ud"
        item = "sentences" if grammar else "documents"
        name = dataset.replace("_", "-")
        counts = []
        items = []
        for path, metadata in manifest.items():
            if not path.startswith(dataset + "/"):
                continue
            if digest(final / path) != metadata["sha256"]:
                raise ValueError(f"Changed input {path}")
            rows = read_rows(final / path)
            items.extend(rows)
            split = Path(path).name.split(".")[0]
            if grammar and split == "test":
                lengths = Counter()
                for sentence in rows:
                    lengths[sentence["document"]] += len(sentence["words"])
                save_figure(
                    lambda: Histogram(
                        [dict(x=n) for n in lengths.values()],
                        num_bins=15,
                        title="Slovenian-SSJ test documents",
                        xlabel="Document length (words)",
                        ylabel="Documents (count)",
                        figsize=ONE_COLUMN,
                    ),
                    HERE / "figures/dataset-ssj-ud-documents-by-length.svg",
                )
            documents = len({r["document"] for r in rows})
            units = sum(len(row["words" if grammar else "spans"]) for row in rows)
            counts.append(
                {"split": split, item: len(rows), "documents": documents, "words" if grammar else "entities": units}
            )
            scope.append(dict(dataset=dataset, split=split, items=len(rows), documents=documents, targets=units))

        # describe each item without putting source text in the report
        summary = [
            dict(statistic=item, value=len(items), note=""),
            dict(
                statistic="documents" if grammar else "splits",
                value=len({r["document"] for r in items}) if grammar else len(counts),
                note="",
            ),
        ]
        fields = []
        for key in items[0]:
            values = {json.dumps(r[key], sort_keys=True) for r in items}
            fields.append(dict(field=key, type="text", distinct=len(values), values=""))
        for suffix, records in [("summary", summary), ("fields", fields), ("statistics", counts)]:
            save_table(records, tables / f"dataset-{name}-{suffix}.csv")
    save_table(scope, tables / "scoping-splits.csv")


# ===============================
# Tracked comparisons
# ===============================


def read_table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def tracked_runs(results):
    """Resolve source identifiers after remote sync and verify every fit's tags."""
    tags = dict(tier="tracked", branch=f"exp/{SLUG}", base_commit=REGISTERED, type="ablation", round="R1")
    runs = mlflow.search_runs(
        experiment_names=[f"slm4ie/{SLUG}"],
        filter_string=" AND ".join(f"tags.{key} = '{value}'" for key, value in tags.items()),
        output_format="list",
    )
    index = {r.data.tags.get("labflow.source_run", r.info.run_id): r for r in runs if r.info.status == "FINISHED"}
    matched = {}
    for task, variant, seed in product(PRIMARY, VARIANTS, SEEDS):
        folder = results / task / variant / str(seed)
        source = (folder / "run_id.txt").read_text().strip()
        run = index[source]
        identity = tuple(run.data.tags[key] for key in ("task", "variant", "seed"))
        if identity != (task, variant, str(seed)) or (folder / "commit.txt").read_text().strip() != REGISTERED:
            raise ValueError(f"Tracking mismatch for {folder}")
        matched[source] = run
    return matched


def duration_readings(results, tables):
    """Rebuild round one from document counts and cross-check the original validation choice."""
    runs = tracked_runs(results)
    compare(results, tables)
    for name in ("retention-by-duration.csv", "recommendation-by-task.csv"):
        if read_table(tables / name) != read_table(results / "validation" / "tables" / name):
            raise ValueError(f"Changed validation choice in {name}")

    # cite the server identifier and check validation against the original fit
    path = tables / "score-by-run.csv"
    scores = read_table(path)
    for row in scores:
        run = runs[row["run_id"]]
        row["run_id"] = run.info.run_id
        metric = "_".join(row[key] for key in ("split", "dataset", "metric"))
        logged = run.data.metrics.get(metric)
        if row["split"] == "val" and row["metric"] == PRIMARY[row["task"]]:
            logged = run.data.metrics["best_validation"]
        if logged is not None and not math.isclose(100 * logged, float(row["score_points"]), abs_tol=1e-8):
            raise ValueError(f"Score mismatch for {run.info.run_id} {metric}")
    save_table(scores, path)

    # report document support, including sparse tags
    groups = {(r.data.tags["task"], r.data.tags["variant"]) for r in runs.values()}
    seeds = min(
        len({r.data.tags["seed"] for r in runs.values() if (r.data.tags["task"], r.data.tags["variant"]) == group})
        for group in groups
    )
    fewest = min(int(row["documents_with_targets"] or row["documents"]) for row in scores)
    save_table(
        [
            dict(
                check="rows shared between splits",
                count=None,
                expected=None,
                note="Prior split review outside this comparison",
            ),
            dict(check="fewest rows per cell", count=fewest, expected=None, note="Documents with targets"),
            dict(check="fewest seeds per configuration", count=seeds, expected=len(SEEDS), note=""),
            dict(check="tracked runs", count=len(runs), expected=len(PRIMARY) * len(VARIANTS) * len(SEEDS), note=""),
            dict(check="scratch runs", count=0, expected=None, note=""),
        ],
        tables / "audit-count-by-check.csv",
    )

    # measured clauses report scores without a decision threshold
    clauses = {"ner": "C1", "pos": "C2", "parse": "C3"}
    readings = []
    for row in read_table(tables / "score-by-duration.csv"):
        if row["split"] != "test" or row["metric"] != PRIMARY[row["task"]]:
            continue
        readings.append(
            dict(
                clause=clauses[row["task"]],
                qualifier=row["variant"] + " " + row["dataset"],
                value=row["score_points"],
                ci_low=row["document_low"],
                ci_high=row["document_high"],
                bar=None,
                margin=None,
                outcome="answered",
            )
        )
    for row in read_table(tables / "recommendation-by-task.csv"):
        readings.append(
            dict(
                clause="Q1",
                qualifier=row["resampling"] + " " + row["task"] + " " + row["task_choice"],
                value=row["task_tokens"],
                ci_low=None,
                ci_high=None,
                bar=None,
                margin=None,
                outcome="answered",
            )
        )
    return readings


# ===============================
# Main
# ===============================


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--final",
        type=Path,
        default=PROJECT / "data/experiments" / SLUG / "final",
        help="Directory holding the frozen splits",
    )
    parser.add_argument("--results", type=Path, default=DATA / "interim/round-one", help="Root of the completed fits")
    parser.add_argument("--datasets-only", action="store_true", help="Count inputs before launching any fits")
    return parser.parse_args()


def main():
    args = get_args()
    tables = HERE / "tables"
    statistics(args.final, tables)
    if not args.datasets_only:
        save_table(duration_readings(args.results, tables), tables / "clause-readings.csv")


if __name__ == "__main__":
    main()
