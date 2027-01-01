"""Report the matched ModernBERT duration comparison and its frozen datasets.

Args:
    --final: Frozen data directory (default: experiment final directory).
    --results: Round 1 run directory (default: experiment interim/round-one).
    --results-r2: Optional Round 2 run directory (default: experiment interim/round-two when present).
    --commit-r2: Pre-registered Round 2 git commit SHA for MLflow verification.
    --datasets-only: Prepare split statistics before training (default: false).
    --curves-only: Export MLflow training curve summaries without reading local results (default: false).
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
from statistics import mean

import mlflow
from datachart.charts import Histogram

from compare_scores import PRIMARY, SEEDS, VARIANTS, compare
from compare_scores_r2 import (
    CONFIG_R2,
    CONTROL_PARENT,
    CONTROL_SEEDS,
    CONTROL_VARIANT,
    SEEDS_R2,
    VARIANTS_R2,
    compare_r2,
)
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


def tracked_runs(results=None):
    """Resolve source identifiers after remote sync and verify every fit's tags."""
    tags = dict(tier="tracked", branch=f"exp/{SLUG}", base_commit=REGISTERED, type="ablation", round="R1")
    runs = mlflow.search_runs(
        experiment_names=[f"slm4ie/{SLUG}"],
        filter_string=" AND ".join(f"tags.{key} = '{value}'" for key, value in tags.items()),
        output_format="list",
    )
    index = {r.data.tags.get("labflow.source_run", r.info.run_id): r for r in runs if r.info.status == "FINISHED"}
    if results is None:
        by_key = {(r.data.tags["task"], r.data.tags["variant"], r.data.tags["seed"]): r for r in index.values()}
        return {
            by_key[(task, variant, str(seed))].info.run_id: by_key[(task, variant, str(seed))]
            for task, variant, seed in product(PRIMARY, VARIANTS, SEEDS)
        }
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


def training_curves(runs, tables: Path) -> None:
    """Summarise epoch-one speed, peak epoch and training loss for every tracked fit."""
    client = mlflow.MlflowClient()
    rows = []
    for run in runs.values():
        rid = run.info.run_id
        val_history = sorted(client.get_metric_history(rid, "validation"), key=lambda m: m.step)
        loss_history = sorted(client.get_metric_history(rid, "loss"), key=lambda m: m.step)
        rows.append(
            dict(
                task=run.data.tags["task"],
                variant=run.data.tags["variant"],
                seed=int(run.data.tags["seed"]),
                run_id=rid,
                epoch1_validation=100 * val_history[0].value,
                best_epoch=int(run.data.metrics["best_epoch"]),
                epochs_run=len(val_history),
                max_epochs=int(run.data.params["epochs"]),
                best_validation=100 * run.data.metrics["best_validation"],
                epoch2_loss=loss_history[1].value,
                final_loss=loss_history[-1].value,
                fit_seconds=run.data.metrics["fit_seconds"],
            )
        )
    order = {variant: i for i, variant in enumerate(VARIANTS)}
    rows.sort(key=lambda r: (list(PRIMARY).index(r["task"]), order[r["variant"]], r["seed"]))
    save_table(rows, tables / "training-curves-by-run.csv")


def duration_readings(results, tables):
    """Rebuild round one from document counts and cross-check the original validation choice."""
    runs = tracked_runs(results)
    training_curves(runs, tables)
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


def verify_sweep(root, tables):
    """Reconstruct every seed-zero selection from validation and resolve the remote runs."""
    sweep = root / "round-two-sweep"
    selected = json.loads((sweep / "selected-rates.json").read_text())
    rows = read_table(sweep / "tables/r2-sweep-by-rate.csv")
    revisions = {row["commit"] for row in rows}
    if len(revisions) != 1:
        raise ValueError("Mixed sweep revisions")
    revision = revisions.pop()
    tags = dict(tier="scratch", branch=f"exp/{SLUG}", type="tuning", round="R2", base_commit=revision)
    runs = mlflow.search_runs(
        experiment_names=[f"slm4ie/{SLUG}"],
        filter_string=" AND ".join(f"tags.{k} = '{v}'" for k, v in tags.items()),
        output_format="list",
    )
    index = {r.data.tags.get("labflow.source_run", r.info.run_id): r for r in runs if r.info.status == "FINISHED"}
    for row in rows:
        run = index[row["run_id"]]
        if (
            any(run.data.tags[key] != row[key] for key in ("task", "variant", "seed"))
            or int(row["seed"]) != CONFIG_R2["sweep_seed"]
        ):
            raise ValueError("Incorrect sweep identity")
        if float(run.data.params["encoder_lr"]) != float(row["encoder_lr"]) or not math.isclose(
            100 * run.data.metrics["best_validation"], float(row["best_validation_points"])
        ):
            raise ValueError("Incorrect sweep rate or score")
        row["run_id"] = run.info.run_id

    # compare the initial grid, one permitted extension and the final choice
    for task, variant in product(PRIMARY, VARIANTS_R2):
        group = [r for r in rows if (r["task"], r["variant"]) == (task, variant)]
        scores = {float(r["encoder_lr"]): float(r["best_validation_points"]) for r in group}
        grid = set(CONFIG_R2["sweep_rates"])
        first = max(sorted(grid), key=scores.get)
        if first in CONFIG_R2["sweep_edge_extensions"]:
            grid.add(CONFIG_R2["sweep_edge_extensions"][first])
        winner = max(sorted(scores), key=scores.get)
        marked = [float(r["encoder_lr"]) for r in group if r["selected"] == "True"]
        if set(scores) != grid or len(group) != len(grid) or winner != selected[task][variant] or marked != [winner]:
            raise ValueError(f"Incorrect sweep selection for {task} {variant}")
    save_table(rows, tables / "r2-sweep-by-rate.csv")
    return selected


def tuned_duration_readings(results_r2: Path, tables: Path, commit_r2: str | None = None):
    """Rebuild Round 2 from document counts, verify against MLflow and return R2 clause rows."""
    tags = dict(tier="tracked", branch=f"exp/{SLUG}", type="ablation", round="R2")
    selected = verify_sweep(results_r2.parent, tables)
    if json.loads((results_r2 / "selected-rates.json").read_text()) != selected:
        raise ValueError("Frozen training rates differ from validation selection")
    for name in ("r2-ssj-overlap-by-split.csv", "r2-label-counts-by-split.csv", "r2-boundary-alignment-by-split.csv"):
        save_table(read_table(results_r2.parent / "round-two-audit" / "tables" / name), tables / name)
    if not commit_r2:
        commit_r2 = (results_r2 / "ner" / VARIANTS_R2[0] / str(SEEDS_R2[0]) / "commit.txt").read_text().strip()
    if commit_r2:
        tags["base_commit"] = commit_r2
    runs = mlflow.search_runs(
        experiment_names=[f"slm4ie/{SLUG}"],
        filter_string=" AND ".join(f"tags.{key} = '{value}'" for key, value in tags.items()),
        output_format="list",
    )
    index = {r.data.tags.get("labflow.source_run", r.info.run_id): r for r in runs if r.info.status == "FINISHED"}
    matched = {}
    for task in PRIMARY:
        pairs = list(product(VARIANTS_R2, SEEDS_R2)) + [(CONTROL_VARIANT, s) for s in CONTROL_SEEDS]
        for variant, seed in pairs:
            folder = results_r2 / task / variant / str(seed)
            source = (folder / "run_id.txt").read_text().strip()
            run = index[source]
            identity = tuple(run.data.tags[key] for key in ("task", "variant", "seed"))
            if identity != (task, variant, str(seed)):
                raise ValueError(f"Round 2 tracking mismatch for {folder}")
            parent = CONTROL_PARENT if variant == CONTROL_VARIANT else variant
            if float(run.data.params["encoder_lr"]) != selected[task][parent]:
                raise ValueError(f"Incorrect trained rate for {folder}")
            dataset = "suk" if task == "ner" else "ssj_ud"
            for split in ("val", "test"):
                metric = f"{split}_{dataset}_{PRIMARY[task]}"
                if metric not in run.data.metrics:
                    raise ValueError(f"Missing tracked {metric} for {folder}")
            if commit_r2 and (folder / "commit.txt").read_text().strip() != commit_r2:
                raise ValueError(f"Round 2 commit mismatch for {folder}")
            matched[source] = run

    compare_r2(results_r2, tables)
    # verify the source scores and link the public table to the synced runs
    path = tables / "r2-score-by-run.csv"
    rows = read_table(path)
    for row in rows:
        run = matched[row["run_id"]]
        row["run_id"] = run.info.run_id
        if row["metric"].startswith("macro_"):
            continue
        metric = "_".join(row[k] for k in ("split", "dataset", "metric"))
        logged = run.data.metrics[metric]
        if not math.isclose(100 * logged, float(row["score_points"]), abs_tol=1e-8):
            raise ValueError(f"Incorrect tracked score for {metric} in {run.info.run_id}")
    save_table(rows, path)
    for name in ("r2-retention-by-duration.csv", "r2-recommendation-by-task.csv"):
        if read_table(tables / name) != read_table(results_r2 / "validation" / "tables" / name):
            raise ValueError(f"Changed Round 2 validation choice in {name}")

    # export Round 2 epoch curves from MLflow
    client = mlflow.MlflowClient()
    curve_rows = []
    for run in matched.values():
        rid = run.info.run_id
        val_history = sorted(client.get_metric_history(rid, "validation"), key=lambda m: m.step)
        loss_history = sorted(client.get_metric_history(rid, "loss"), key=lambda m: m.step)
        curve_rows.append(
            dict(
                task=run.data.tags["task"],
                variant=run.data.tags["variant"],
                seed=int(run.data.tags["seed"]),
                encoder_lr=float(run.data.params["encoder_lr"]),
                run_id=rid,
                epoch1_validation=100 * val_history[0].value,
                best_epoch=int(run.data.metrics["best_epoch"]),
                epochs_run=len(val_history),
                max_epochs=int(run.data.params["epochs"]),
                best_validation=100 * run.data.metrics["best_validation"],
                epoch2_loss=loss_history[1].value if len(loss_history) > 1 else loss_history[0].value,
                final_loss=loss_history[-1].value,
                fit_seconds=run.data.metrics["fit_seconds"],
            )
        )
    save_table(curve_rows, tables / "r2-training-curves-by-run.csv")
    audit = read_table(tables / "audit-count-by-check.csv")
    audit[2].update(
        count=min(
            sum(r["task"] == task and r["variant"] == variant for r in curve_rows)
            for task, variant in product(PRIMARY, (*VARIANTS_R2, CONTROL_VARIANT))
        ),
        expected=len(SEEDS_R2),
        note="Round 2",
    )
    audit[3].update(
        count=len(matched),
        expected=len(PRIMARY) * (len(SEEDS_R2) * len(VARIANTS_R2) + len(CONTROL_SEEDS)),
        note="Round 2",
    )
    audit[4].update(count=len(read_table(tables / "r2-sweep-by-rate.csv")), note="Round 2 tuning only")
    save_table(audit, tables / "audit-count-by-check.csv")

    clauses = {"ner": "C4", "pos": "C5", "parse": "C6"}
    readings = []
    for row in read_table(tables / "r2-score-by-duration.csv"):
        if row["split"] != "test" or row["metric"] != PRIMARY[row["task"]]:
            continue
        readings.append(
            dict(
                clause=clauses[row["task"]],
                qualifier=row["variant"] + " " + row["dataset"],
                value=row["score_points"],
                ci_low=row["independent_low"],
                ci_high=row["independent_high"],
                bar=None,
                margin=None,
                outcome="answered",
            )
        )
    for row in read_table(tables / "r2-recommendation-by-task.csv"):
        readings.append(
            dict(
                clause="Q2",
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


def recipe_gains(tables: Path) -> None:
    """Compare test means across rounds, also restricting both to the same seed IDs."""
    # index verified scores
    scores = {}
    for filename in ("score-by-run.csv", "r2-score-by-run.csv"):
        for row in read_table(tables / filename):
            task = row["task"]
            if row["split"] != "test" or row["metric"] != PRIMARY[task]:
                continue
            key = (task, row["dataset"], row["variant"])
            seed = int(row["seed"])
            values = scores.setdefault(key, {})
            if seed in values:
                raise ValueError(f"Duplicate score for {key} seed {seed}")
            values[seed] = float(row["score_points"])

    # compare the full and shared seed sets
    rows = []
    for (task, dataset), variant in product((("ner", "suk"), ("parse", "ssj_ud")), VARIANTS):
        fixed = scores[task, dataset, variant]
        tuned = scores[task, dataset, f"{variant}-tuned"]
        if set(fixed) != set(SEEDS) or set(tuned) != set(SEEDS_R2) or not fixed.keys() <= tuned.keys():
            raise ValueError(f"Incomplete seed coverage for {task} {variant}")
        baseline = mean(fixed.values())
        full = mean(tuned.values())
        shared = mean(tuned[seed] for seed in fixed)
        rows.append(
            dict(
                task=task,
                dataset=dataset,
                metric=PRIMARY[task],
                variant=variant,
                round_one_points=baseline,
                round_two_points=full,
                gain_points=full - baseline,
                round_two_shared_points=shared,
                shared_gain_points=shared - baseline,
            )
        )
    save_table(rows, tables / "recipe-gains-by-duration.csv")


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
    parser.add_argument("--results", type=Path, default=DATA / "interim/round-one", help="Root of Round 1 fits")
    parser.add_argument("--results-r2", type=Path, help="Root of Round 2 fits")
    parser.add_argument("--commit-r2", type=str, default=None, help="Pre-registered Round 2 git commit SHA")
    parser.add_argument("--datasets-only", action="store_true", help="Count inputs before launching any fits")
    parser.add_argument(
        "--curves-only", action="store_true", help="Export MLflow training curve summaries without local results"
    )
    return parser.parse_args()


def main():
    args = get_args()
    tables = HERE / "tables"
    if args.curves_only:
        training_curves(tracked_runs(), tables)
        return

    # protect existing comparisons before writing any table
    results_r2 = args.results_r2 or DATA / "interim/round-two"
    needs_r2 = args.results_r2 is not None or args.commit_r2 is not None or (tables / "r2-score-by-run.csv").exists()
    if not args.datasets_only and needs_r2 and not results_r2.is_dir():
        raise FileNotFoundError(f"Missing Round 2 results: {results_r2}")

    statistics(args.final, tables)
    if not args.datasets_only:
        readings = duration_readings(args.results, tables)
        if results_r2.is_dir():
            readings.extend(tuned_duration_readings(results_r2, tables, args.commit_r2))
            recipe_gains(tables)
        save_table(readings, tables / "clause-readings.csv")


if __name__ == "__main__":
    main()
