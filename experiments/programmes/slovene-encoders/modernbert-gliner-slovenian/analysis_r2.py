r"""Read round R2 of modernbert-gliner-slovenian: SUK training at thresholds picked on validation.

Round R2 retrained the pilot (ten seeds) and SloBERTa (five) on ijs-black with
the SUK training split added, and re-predicted the ten round-1 models. Every
one of these runs saved its predictions with each span's score down to a floor
of 0.05 (D8). For each run this script picks the threshold that scores the
highest pooled strict span F1 on the ssj500k and SUK validation documents, then
scores every test set at it (M6), and writes:

- the picked threshold and the scores of every run, with a check that each
  re-predicted model reproduces its round-1 run's validation score at 0.5;
- each round-2 variant's test scores at its picked thresholds, with the
  pilot's difference from SloBERTa: on the SUK test split after SUK training
  (C3) and on the pooled test documents zero-shot (C4);
- strict span F1 per label on the SlavicNER test documents, the one test set
  prompted with another label set than SUK's;
- the C3 figure, the pilot minus SloBERTa after SUK training per test set.

Its clause, verdict and audit rows go back to `analysis.py`, which writes the
shared tables; run that script, which runs this one:

    MLFLOW_TRACKING_URI=http://localhost:5555 uv run --group analysis --group evaluation \
        python experiments/programmes/slovene-encoders/modernbert-gliner-slovenian/analysis.py
"""

import math
import statistics
from typing import Any

from analysis import (
    EXPERIMENT,
    F1_POINTS,
    FIGURES_DIR,
    MINUS,
    PILOT,
    REFERENCE,
    difference,
    label_rows,
    logger,
    write_table,
)
from analysis_helpers import (
    comparison_outcome,
    mean_sd,
    normalised_hash,
    pooled_counts,
    predictions_dir,
    score_predictions,
    seeded_runs,
)
from create_assets import ONE_COLUMN, Claim, save_figure
from datachart.charts import ForestChart
from datachart.constants import LEGEND_LOCATION, LINE_STYLE, SHOW_GRID

from slm4ie.evaluation.gliner_training import POOLED_METRIC, SUK_TRAIN_ENTRY, load_split

# ===============================
# Defaults
# ===============================

PILOT_SUK = f"{PILOT}-suk"
REFERENCE_SUK = f"{REFERENCE}-suk"
PILOT_VAL = f"{PILOT}-val-threshold"
REFERENCE_VAL = f"{REFERENCE}-val-threshold"
VARIANTS = (PILOT_SUK, REFERENCE_SUK, PILOT_VAL, REFERENCE_VAL)
# the margin of C3, as a fraction of F1 (D7)
SUK_MARGIN = 0.02
SUK = "suk"
SLAVICNER = "slavicner"
# the thresholds a run may be picked at: the floor up to this, in these steps (D8)
HIGHEST_THRESHOLD = 0.95
THRESHOLD_STEP = 0.05
# the threshold every round-1 run predicted at, against which a re-predicted model is checked
ROUND_ONE_THRESHOLD = 0.5
# the runs the round's run plan launched: ten pilot and five SloBERTa seeds, ten re-predictions
LAUNCHED_RUNS = 25
C3_FIGURE = "train-suk-added-difference-by-test-set"
# the C3 figure's axis, in points: wide enough for the margin and every interval but SlavicNER's
C3_AXIS = 6.0
TEST_SET_NAMES = {"ssj500k": "ssj500k", "suk": "SUK", "janes_tag": "Janes-Tag", "slavicner": "SlavicNER"}

# ===============================
# Helpers
# ===============================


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
    folder: Any, val_gold: dict[str, list[dict[str, Any]]], pooled: list[str], grid: list[float]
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


def runs_at_picked_thresholds(
    config: dict[str, Any], test_gold: dict[str, list[dict[str, Any]]], pooled: list[str]
) -> dict[str, list[dict[str, Any]]]:
    """Pick each round-2 run's threshold on validation and score its test predictions at it.

    Args:
        config: The experiment config.
        test_gold: The test documents per dataset name.
        pooled: The datasets pooled for the pick and for C4.

    Returns:
        The runs of each round-2 variant, sorted by seed, each with its pick and its test document scores.
    """
    val_gold = {dataset: load_split(f"ner/{dataset}", "val") for dataset in pooled}
    grid = threshold_grid(config["prediction_floor"])
    groups: dict[str, list[dict[str, Any]]] = {}
    for run in seeded_runs(EXPERIMENT.mlflow_experiment):
        if run["variant"] not in VARIANTS:
            continue
        folder = predictions_dir(run["run_id"], EXPERIMENT.data_dir)
        run["threshold"], run["val_f1_at_threshold"] = pick_threshold(folder, val_gold, pooled, grid)
        run["val_f1_at_0_5"] = pooled_counts(score_predictions(folder, val_gold, "val", ROUND_ONE_THRESHOLD), pooled).f1
        run["scores"] = score_predictions(folder, test_gold, "test", run["threshold"])
        groups.setdefault(run["variant"], []).append(run)
    for runs in groups.values():
        runs.sort(key=lambda run: run["seed"])
    logger.info("round 2 scored %s", {variant: len(runs) for variant, runs in groups.items()})
    return groups


def source_metric(run: dict[str, Any]) -> float | None:
    """Read the logged pooled validation F1 at 0.5 of the round-1 run a re-prediction came from.

    Args:
        run: A round-2 run.

    Returns:
        The source run's metric; none for a run that re-predicts nothing.
    """
    from mlflow import MlflowClient

    from slm4ie.utils.mlflow import resolve_tracking_uri

    source = run["params"].get("source_run_id")
    if source is None:
        return None
    return MlflowClient(resolve_tracking_uri(None)).get_run(source).data.metrics[POOLED_METRIC]


def threshold_rows(groups: dict[str, list[dict[str, Any]]], pooled: list[str]) -> list[dict[str, Any]]:
    """Build one row per round-2 run: its picked threshold, its scores, and the re-prediction check.

    Args:
        groups: The round-2 runs of each variant.
        pooled: The datasets pooled for the pick.

    Returns:
        One row per run, grouped by variant, in seed order.
    """
    rows = []
    for variant, group in groups.items():
        for run in group:
            source = source_metric(run)
            counts = pooled_counts(run["scores"], pooled)
            rows.append(
                {
                    "run": f"{variant} seed {run['seed']}",
                    "variant": variant,
                    "seed": run["seed"],
                    "run_id": run["run_id"],
                    "source_run_id": run["params"].get("source_run_id"),
                    "picked_threshold": run["threshold"],
                    "val_pooled_strict_f1_at_picked": run["val_f1_at_threshold"],
                    "val_pooled_strict_f1_at_0_5": run["val_f1_at_0_5"],
                    "matches_source_at_0_5": None
                    if source is None
                    else ("yes" if math.isclose(source, run["val_f1_at_0_5"], abs_tol=1e-9) else "no"),
                    "pooled_strict_f1": counts.f1,
                    "pooled_strict_precision": counts.precision,
                    "pooled_strict_recall": counts.recall,
                    "suk_strict_f1": pooled_counts(run["scores"], [SUK]).f1,
                }
            )
    return rows


def variant_rows(
    groups: dict[str, list[dict[str, Any]]], datasets: list[str], pooled: list[str], c1: dict[str, Any]
) -> list[dict[str, Any]]:
    """Build one row per round-2 variant: test scores at the picked thresholds and the pilot's difference.

    The pilot's SUK-trained row carries C3, its difference from SloBERTa on the SUK test split; its
    re-predicted row carries C4, its difference on the pooled test documents, beside C1's reading at 0.5.

    Args:
        groups: The round-2 runs of each variant.
        datasets: Every test set.
        pooled: The datasets pooled for C4.
        c1: Round 1's variants-table row of the pilot, for C1's reading at 0.5.

    Returns:
        The rows, SUK-trained first.
    """
    references = {PILOT_SUK: (REFERENCE_SUK, [SUK], SUK_MARGIN), PILOT_VAL: (REFERENCE_VAL, pooled, None)}
    rows = []
    for variant in VARIANTS:
        group = groups.get(variant, [])
        if not group:
            continue
        thresholds = [run["threshold"] for run in group]
        pooled_f1, pooled_sd = mean_sd([pooled_counts(r["scores"], pooled).f1 for r in group])
        row: dict[str, Any] = {
            "variant": variant,
            "seeds": len(group),
            "threshold_mean": statistics.mean(thresholds),
            "threshold_min": min(thresholds),
            "threshold_max": max(thresholds),
            "pooled_strict_f1": pooled_f1,
            "pooled_strict_f1_sd": pooled_sd,
            "pooled_strict_precision": statistics.mean(pooled_counts(r["scores"], pooled).precision for r in group),
            "pooled_strict_recall": statistics.mean(pooled_counts(r["scores"], pooled).recall for r in group),
            "suk_strict_precision": statistics.mean(pooled_counts(r["scores"], [SUK]).precision for r in group),
            "suk_strict_recall": statistics.mean(pooled_counts(r["scores"], [SUK]).recall for r in group),
        }
        for dataset in datasets:
            row[f"{dataset}_strict_f1"] = statistics.mean(pooled_counts(r["scores"], [dataset]).f1 for r in group)
        reference, sets, margin = references.get(variant, (None, None, None))
        interval = difference(group, groups[reference], sets) if reference in groups else None
        row |= {
            "compared_on": "+".join(sets) if sets else None,
            "minus_reference": interval.estimate if interval else None,
            "minus_reference_low": interval.low if interval else None,
            "minus_reference_high": interval.high if interval else None,
            "margin": margin,
            "minus_reference_at_0_5": c1["minus_reference"] if variant == PILOT_VAL else None,
            "minus_reference_at_0_5_low": c1["minus_reference_low"] if variant == PILOT_VAL else None,
            "minus_reference_at_0_5_high": c1["minus_reference_high"] if variant == PILOT_VAL else None,
        }
        rows.append(row)
    return rows


def test_set_rows(groups: dict[str, list[dict[str, Any]]], datasets: list[str]) -> list[dict[str, Any]]:
    """Build the C3 figure's rows: the SUK-trained pilot minus SloBERTa on each test set.

    Args:
        groups: The round-2 runs of each variant.
        datasets: Every test set.

    Returns:
        One row per test set, SUK first, then the others by their difference, highest first.
    """
    rows = []
    for dataset in datasets:
        interval = difference(groups[PILOT_SUK], groups[REFERENCE_SUK], [dataset])
        rows.append(
            {
                "test_set": dataset,
                "name": TEST_SET_NAMES[dataset],
                "reference_strict_f1": statistics.mean(
                    pooled_counts(r["scores"], [dataset]).f1 for r in groups[REFERENCE_SUK]
                ),
                "minus_reference": interval.estimate,
                "minus_reference_low": interval.low,
                "minus_reference_high": interval.high,
                "margin": SUK_MARGIN if dataset == SUK else None,
            }
        )
    return sorted(rows, key=lambda row: (row["test_set"] != SUK, -row["minus_reference"]))


# ===============================
# Figures
# ===============================


def row_label(row: dict[str, Any]) -> str:
    """Name a test set's row in the C3 figure: its name and SloBERTa's own strict F1 on it.

    Args:
        row: A row of the C3 figure's table.

    Returns:
        The row name.
    """
    return f"{row['name']} ({F1_POINTS * row['reference_strict_f1']:.1f})"


def suk_difference_figure(rows: list[dict[str, Any]]) -> Any:
    """Draw the SUK-trained pilot minus SloBERTa per test set against the 2-point margin (C3).

    A forest chart: one row per test set with its two-level paired-bootstrap
    interval, SUK highlighted since C3 reads it and the others muted, against
    the equivalence band C3 sets for SUK alone. The axis spans the margin and
    the intervals near it; a row past its edge keeps its numbers in the value
    column.

    Args:
        rows: The rows of the C3 figure's table.

    Returns:
        The datachart figure.
    """
    records = [
        {
            "label": row_label(r),
            "estimate": F1_POINTS * r["minus_reference"],
            "low": F1_POINTS * r["minus_reference_low"],
            "high": F1_POINTS * r["minus_reference_high"],
            "emphasis": "highlight" if r["test_set"] == SUK else "background",
        }
        for r in rows
    ]
    margin = F1_POINTS * SUK_MARGIN

    # the margin band, the zero line, and both margin bounds as strong as the zero line
    bound = {"plot_vline_style": LINE_STYLE.DASHED, "plot_vline_alpha": 1.0}
    figure = ForestChart(
        records,
        title="ModernBERT pilot minus SloBERTa, SUK-trained",
        xlabel="Test strict span F1 difference (points)",
        ylabel="Test set (SloBERTa's F1, points)",
        vspans={"xmin": -margin, "xmax": margin, "label": f"equivalence margin for SUK (±{margin:.0f} points)"},
        vlines=[
            {"x": 0.0, "label": "SloBERTa, SUK-trained"},
            {"x": -margin, "style": bound},
            {"x": margin, "style": bound},
        ],
        show_values=True,
        values_title="Difference [95% interval]",
        value_format="{x:.1f}",
        style={"plot_forest_interval_width": 1.5},
        xmin=-C3_AXIS,
        xmax=C3_AXIS,
        figsize=ONE_COLUMN,
        show_grid=SHOW_GRID.X,
        show_legend=True,
        legend={"location": LEGEND_LOCATION.OUTSIDE_BOTTOM},
    )

    # a tick at every margin step, so both bounds are labelled
    ticks = [-2 * margin, -margin, 0.0, margin, 2 * margin]
    figure.axes[0].set_xticks(ticks, [f"{tick:+.0f}".replace("-", MINUS) if tick else "0" for tick in ticks])
    return figure


# ===============================
# The round's readings
# ===============================


def suk_trained_readings(
    config: dict[str, Any],
    test_gold: dict[str, list[dict[str, Any]]],
    datasets: list[str],
    pooled: list[str],
    c1: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Write round 2's tables and figure, and return its clause, verdict and audit rows.

    Args:
        config: The experiment config.
        test_gold: The test documents per dataset name.
        datasets: Every test set.
        pooled: The datasets pooled for the pick and for C4.
        c1: Round 1's variants-table row of the pilot, for C1's reading at 0.5.

    Returns:
        `clauses`, `verdict` and `audit` rows for the shared tables `analysis.py` writes.
    """
    # pick every run's threshold, then the run and variant tables
    groups = runs_at_picked_thresholds(config, test_gold, pooled)
    runs = threshold_rows(groups, pooled)
    write_table("threshold-picked-by-run", runs)
    rows = variant_rows(groups, datasets, pooled, c1)
    write_table("train-suk-added-test-f1-by-variant", rows)
    write_table("train-suk-added-slavicner-f1-by-label", label_rows(groups, test_gold, [SLAVICNER]))
    by_variant = {row["variant"]: row for row in rows}

    # the C3 figure and the table it draws
    figure_rows = test_set_rows(groups, datasets)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    write_table(C3_FIGURE, figure_rows)
    claim = Claim("C3", "strict span F1 minus SloBERTa after SUK training, points", threshold=-F1_POINTS * SUK_MARGIN)
    save_figure(lambda: suk_difference_figure(figure_rows), FIGURES_DIR / f"{C3_FIGURE}.svg", claim=claim)

    # the clause readings
    c3, c4 = by_variant[PILOT_SUK], by_variant[PILOT_VAL]
    c3_outcome = comparison_outcome(c3["minus_reference_low"], c3["minus_reference_high"], SUK_MARGIN)
    clauses = [
        {
            "clause": "C3",
            "qualifier": SUK,
            "value": c3["minus_reference"],
            "ci_low": c3["minus_reference_low"],
            "ci_high": c3["minus_reference_high"],
            "bar": None,
            "margin": SUK_MARGIN,
            "outcome": c3_outcome,
        },
        {
            "clause": "C4",
            "qualifier": "pooled",
            "value": c4["minus_reference"],
            "ci_low": c4["minus_reference_low"],
            "ci_high": c4["minus_reference_high"],
            "bar": None,
            "margin": None,
            "outcome": "answered",
        },
    ]
    logger.info(
        "C3 %s: %.4f [%.4f, %.4f]",
        c3_outcome,
        c3["minus_reference"],
        c3["minus_reference_low"],
        c3["minus_reference_high"],
    )
    logger.info(
        "C4 pilot minus SloBERTa at picked thresholds: %.4f [%.4f, %.4f]",
        c4["minus_reference"],
        c4["minus_reference_low"],
        c4["minus_reference_high"],
    )
    # the baseline row names no clause, since C3 reads the pilot against it
    verdict = [
        {
            "variant": variant,
            "clause": clause,
            "role": role,
            "adopted": "no",
            "test_split": SUK,
            "strict_f1": by_variant[variant]["suk_strict_f1"],
            "minus_reference": by_variant[variant]["minus_reference"],
            "minus_reference_low": by_variant[variant]["minus_reference_low"],
            "minus_reference_high": by_variant[variant]["minus_reference_high"],
        }
        for variant, clause, role in ((PILOT_SUK, "C3", "variant"), (REFERENCE_SUK, "", "baseline"))
    ]

    # the audit counts: SUK training documents in the test and validation splits, the cell, seeds, runs
    training = {normalised_hash(example["text"]) for example in load_split(SUK_TRAIN_ENTRY, "train")}
    shared = sum(1 for dataset in datasets for e in test_gold[dataset] if normalised_hash(e["text"]) in training)
    tuning = sum(
        1 for dataset in pooled for e in load_split(f"ner/{dataset}", "val") if normalised_hash(e["text"]) in training
    )
    repredicted = [row for row in runs if row["matches_source_at_0_5"] is not None]
    seeds = {variant: len(group) for variant, group in groups.items()}
    audit = [
        {
            "check": "round 2: test documents in the SUK training split",
            "count": shared,
            "expected": 0,
            "note": "" if not shared else "test documents whose text sits in the SUK training split",
        },
        {
            "check": "round 2: validation documents in the SUK training split",
            "count": tuning,
            "expected": 0,
            "note": "" if not tuning else "pooled validation documents the threshold pick reads that SUK training saw",
        },
        {
            "check": "round 2: fewest rows per cell",
            "count": len(test_gold[SUK]),
            "expected": None,
            "note": "documents in the SUK test split, the cell C3 reads",
        },
        {
            "check": "round 2: fewest seeds per configuration",
            "count": min(seeds.values()),
            "expected": len(config["seeds"]["compared"]),
            "note": "ten for the SUK-trained pilot, five for every other configuration",
        },
        {
            "check": "round 2: tracked runs",
            "count": sum(seeds.values()),
            "expected": LAUNCHED_RUNS,
            "note": "the SUK-trained seeds and the re-predicted round-1 models",
        },
        {
            "check": "round 2: re-predictions matching their round-1 run at 0.5",
            "count": sum(row["matches_source_at_0_5"] == "yes" for row in repredicted),
            "expected": len(repredicted),
            "note": "pooled validation strict span F1 from the saved predictions against the source run's metric",
        },
    ]
    return {"clauses": clauses, "verdict": verdict, "audit": audit}
