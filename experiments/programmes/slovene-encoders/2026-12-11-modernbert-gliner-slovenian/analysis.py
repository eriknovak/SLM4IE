r"""Score the runs of modernbert-gliner-slovenian beside the earlier encoders.

Reads the tracked seeded runs of this experiment (the pilot and SloBERTa, both
trained on ijs-black) and the stored seeded runs of the four encoders of
gliner-backbones-slovenian, rescores every run from the test predictions it
saved, and writes:

- every encoder's strict, relaxed and partial span F1 on each test set and on
  the pooled ssj500k and SUK test documents, with its memory and speed, and its
  difference from SloBERTa on ijs-black with a two-level paired bootstrap;
- the clause readings (C1 against SloBERTa on ijs-black, C2 against
  mmBERT-base) and the verdict table;
- strict span F1 per label on the pooled test documents;
- the pilot's Optuna trials, their validation scores by step and their
  settings against the ends of the search range;
- the audit counts, and the C1 figure.

It then runs round R2's `analysis_r2.py` and round R3's `analysis_r3.py`, whose
clause, verdict and audit rows join round 1's in the shared tables.

The dataset tables the record's `## Datasets` rows link are the backbone
experiment's, whose inputs these runs read byte for byte; that experiment's
`analysis.py data` writes them.

Run it with:

    MLFLOW_TRACKING_URI=http://localhost:5555 uv run --group analysis --group evaluation \
        python experiments/programmes/slovene-encoders/2026-12-11-modernbert-gliner-slovenian/analysis.py
"""

import argparse
import logging
import math
import statistics
import sys
from pathlib import Path
from typing import Any

from datachart.charts import ForestChart
from datachart.constants import LEGEND_LOCATION, LINE_STYLE, SHOW_GRID, SORT

from slm4ie.evaluation.gliner_training import POOLED_METRIC, GlinerExperiment, load_split, task_entry
from slm4ie.evaluation.scoring import Counts, seeded_paired_difference_interval
from slm4ie.utils.config import load_yaml
from slm4ie.utils.mlflow import resolve_tracking_uri

# find the shared report helpers in experiments/tools/
EXPERIMENTS = next(p for p in Path(__file__).resolve().parents if p.name == "experiments")
sys.path.insert(0, str(EXPERIMENTS / "tools"))
from analysis_helpers import (  # noqa: E402  — path set above
    comparison_outcome,
    find_runs,
    mean_sd,
    normalised_hash,
    pooled_counts,
    predictions_dir,
    score_predictions,
    seeded_runs,
    strict_counts,
)
from create_assets import ONE_COLUMN, Claim, save_figure, save_table  # noqa: E402  — path set above

# ===============================
# Logging
# ===============================

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

EXPERIMENT = GlinerExperiment.from_script(__file__)
HERE = Path(__file__).resolve().parent
TABLES_DIR = HERE / "tables"
FIGURES_DIR = HERE / "figures"

# the experiment whose stored encoder runs are read beside this one's (D1)
PARENT = "gliner-backbones-slovenian"
PARENT_VARIANTS = ("sloberta", "xlm-r-base", "mdeberta-v3-base", "mmbert-base")
PILOT = "modernbert-pilot"
REFERENCE = "sloberta-ijs-black"
MULTILINGUAL = "mmbert-base"
# the margin of C1, as a fraction of F1 (gliner-backbones-slovenian D11)
MARGIN = 0.05
POOLED = "pooled"
# the seeded runs the run plan launched: five seeds of each of two backbones
LAUNCHED_RUNS = 10
# a setting within this fraction of its range's width from an end sits on the bound
BOUND_FRACTION = 0.05
C1_FIGURE = "train-backbone-pooled-difference-by-variant"
F1_POINTS = 100
MINUS = "−"
NAMES = {
    PILOT: "ModernBERT pilot",
    REFERENCE: "SloBERTa, ijs-black",
    "sloberta": "SloBERTa, stored",
    "xlm-r-base": "XLM-R base",
    "mdeberta-v3-base": "mDeBERTa-v3-base",
    MULTILINGUAL: "mmBERT-base",
}

# ===============================
# Helpers
# ===============================


def write_table(name: str, rows: list[dict[str, Any]]) -> None:
    """Write one table through the shared checker.

    Args:
        name: The table's file stem.
        rows: Its rows.
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    save_table(rows, TABLES_DIR / f"{name}.csv")
    logger.info("wrote %s (%d rows)", name, len(rows))


def scored_runs(gold: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """Score this experiment's seeded runs and the stored encoder runs, grouped by variant.

    Args:
        gold: Test documents per dataset name.

    Returns:
        The runs of each variant, sorted by seed, each with its document scores.
    """
    parent_data = EXPERIMENT.repo_root / "data" / "experiments" / PARENT
    sources = [(EXPERIMENT.mlflow_experiment, EXPERIMENT.data_dir), (f"slm4ie/{PARENT}", parent_data)]
    groups: dict[str, list[dict[str, Any]]] = {}
    for mlflow_experiment, data_dir in sources:
        for run in seeded_runs(mlflow_experiment):
            # round 1's variants only, since round 2's runs predict down to a floor
            ours = mlflow_experiment == EXPERIMENT.mlflow_experiment
            if run["variant"] not in ((PILOT, REFERENCE) if ours else PARENT_VARIANTS):
                continue
            run["source"] = "this experiment" if data_dir == EXPERIMENT.data_dir else "backbone experiment"
            run["scores"] = score_predictions(predictions_dir(run["run_id"], data_dir), gold)
            groups.setdefault(run["variant"], []).append(run)
    for runs in groups.values():
        runs.sort(key=lambda run: run["seed"])
    logger.info("scored %s", {variant: len(runs) for variant, runs in groups.items()})
    return groups


def difference(runs_a: list[dict[str, Any]], runs_b: list[dict[str, Any]], sets: list[str]) -> Any:
    """Bootstrap the seed-mean strict F1 of A minus B over the documents of some test sets.

    Args:
        runs_a: The seeded runs of A.
        runs_b: The seeded runs of B.
        sets: The test sets to pool.

    Returns:
        The difference with its interval.
    """
    return seeded_paired_difference_interval(
        [strict_counts(r["scores"], sets) for r in runs_a], [strict_counts(r["scores"], sets) for r in runs_b]
    )


def variant_rows(
    groups: dict[str, list[dict[str, Any]]], datasets: list[str], pooled: list[str]
) -> list[dict[str, Any]]:
    """Build one row per variant: test F1 per set and pooled, its difference from the reference, cost.

    Args:
        groups: The scored runs of each variant.
        datasets: Every test set.
        pooled: The test sets the clauses pool.

    Returns:
        The rows, highest pooled strict F1 first.
    """
    rows = []
    for variant, group in groups.items():
        pooled_f1, pooled_sd = mean_sd([pooled_counts(r["scores"], pooled).f1 for r in group])
        row: dict[str, Any] = {
            "variant": variant,
            "run_by": group[0]["source"],
            "seeds": len(group),
            "pooled_strict_f1": pooled_f1,
            "pooled_strict_f1_sd": pooled_sd,
            "pooled_relaxed_f1": statistics.mean(pooled_counts(r["scores"], pooled, "relaxed").f1 for r in group),
            "pooled_partial_f1": statistics.mean(pooled_counts(r["scores"], pooled, "partial").f1 for r in group),
            "pooled_strict_precision": statistics.mean(pooled_counts(r["scores"], pooled).precision for r in group),
            "pooled_strict_recall": statistics.mean(pooled_counts(r["scores"], pooled).recall for r in group),
        }
        for dataset in datasets:
            row[f"{dataset}_strict_f1"] = statistics.mean(pooled_counts(r["scores"], [dataset]).f1 for r in group)
        interval = difference(group, groups[REFERENCE], pooled) if variant != REFERENCE else None
        multilingual = difference(group, groups[MULTILINGUAL], pooled) if variant == PILOT else None
        row |= {
            "minus_reference": interval.estimate if interval else None,
            "minus_reference_low": interval.low if interval else None,
            "minus_reference_high": interval.high if interval else None,
            "margin": MARGIN,
            "minus_mmbert_base": multilingual.estimate if multilingual else None,
            "minus_mmbert_base_low": multilingual.low if multilingual else None,
            "minus_mmbert_base_high": multilingual.high if multilingual else None,
            "val_pooled_strict_f1": statistics.mean(r["metrics"][POOLED_METRIC] for r in group),
            "parameters_millions": statistics.mean(r["metrics"]["parameters"] for r in group) / 1e6,
            "peak_inference_memory_gb": statistics.mean(r["metrics"]["peak_inference_memory_gb"] for r in group),
            "documents_per_second": statistics.mean(r["metrics"]["documents_per_second"] for r in group),
            "test_truncated_windows": sum(
                r["metrics"][f"test_{dataset}_truncated_windows"] for r in group for dataset in datasets
            ),
        }
        rows.append(row)
    return sorted(rows, key=lambda row: -row["pooled_strict_f1"])


def label_rows(
    groups: dict[str, list[dict[str, Any]]], gold: dict[str, list[dict[str, Any]]], pooled: list[str]
) -> list[dict[str, Any]]:
    """Build strict F1 per label on the pooled test documents, one column per variant.

    Args:
        groups: The scored runs of each variant.
        gold: Test documents per dataset name.
        pooled: The test sets the clauses pool.

    Returns:
        One row per label, most gold spans first.
    """
    labels = sorted({s["label"] for d in pooled for e in gold[d] for s in e["spans"]})
    rows = []
    for label in labels:
        row: dict[str, Any] = {
            "label": label,
            "gold_spans": sum(1 for d in pooled for e in gold[d] for s in e["spans"] if s["label"] == label),
        }
        for variant, group in groups.items():
            per_seed = [
                sum((s.by_label.get(label, Counts()) for d in pooled for s in r["scores"][d].values()), Counts()).f1
                for r in group
            ]
            row[f"{variant.replace('-', '_')}_f1"] = statistics.mean(per_seed)
        rows.append(row)
    return sorted(rows, key=lambda row: -row["gold_spans"])


def seed_rows(groups: dict[str, list[dict[str, Any]]], pooled: list[str]) -> list[dict[str, Any]]:
    """Build one row per seeded run: its pooled test strict F1, precision and recall, and its validation F1.

    Args:
        groups: The scored runs of each variant.
        pooled: The test sets the clauses pool.

    Returns:
        One row per run, grouped by variant, in seed order.
    """
    rows = []
    for variant, group in groups.items():
        for run in group:
            counts = pooled_counts(run["scores"], pooled)
            rows.append(
                {
                    "run": f"{variant} seed {run['seed']}",
                    "variant": variant,
                    "seed": run["seed"],
                    "run_id": run["run_id"],
                    "pooled_strict_f1": counts.f1,
                    "pooled_strict_precision": counts.precision,
                    "pooled_strict_recall": counts.recall,
                    "val_pooled_strict_f1": run["metrics"][POOLED_METRIC],
                }
            )
    return rows


def near_bound(value: float, low: float, high: float, log_scale: bool) -> str:
    """Say which end of its search range a setting sits on, if any.

    Args:
        value: The setting.
        low: The range's lower end.
        high: The range's upper end.
        log_scale: Whether the range is searched on a log scale.

    Returns:
        `low`, `high` or an empty string.
    """
    scale = math.log if log_scale else float
    position = (scale(value) - scale(low)) / (scale(high) - scale(low))
    return "low" if position < BOUND_FRACTION else "high" if position > 1 - BOUND_FRACTION else ""


def trial_rows(config: dict[str, Any], groups: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Read the pilot's Optuna trials: settings, ends of the range, validation scores by step.

    Args:
        config: The experiment config.
        groups: The scored runs of each variant, for SloBERTa's fixed settings and the pilot's pick.

    Returns:
        One row per trial, in trial order.
    """
    from mlflow import MlflowClient

    client = MlflowClient(resolve_tracking_uri(None))
    space = config["search"]["space"]
    schedule = config["schedule"]
    fixed = config["backbones"][REFERENCE]["settings"]
    picked = groups[PILOT][0]["params"].get("best_trial")
    filter_string = f"tags.tier = 'tracked' and tags.type = 'tuning' and tags.variant = '{PILOT}'"
    rows = []
    for trial in find_runs(EXPERIMENT.mlflow_experiment, filter_string):
        number = trial.info.run_name.rsplit("-", 1)[-1]
        history = {p.step: p.value for p in client.get_metric_history(trial.info.run_id, POOLED_METRIC)}
        settings = {key: float(trial.data.params[key]) for key in space}
        ends = [
            f"{key} {near_bound(value, *space[key])}"
            for key, value in settings.items()
            if near_bound(value, *space[key])
        ]
        rows.append(
            {
                "trial": f"trial {number}",
                "run_id": trial.info.run_id,
                "picked": "yes" if number == picked else "no",
                "state": "complete" if schedule["steps"] in history else "pruned",
                **settings,
                "same_as_sloberta_settings": "yes" if all(math.isclose(settings[k], fixed[k]) for k in fixed) else "no",
                "at_range_end": "; ".join(ends),
                **{
                    f"val_step_{step}": history.get(step)
                    for step in range(schedule["eval_every"], schedule["steps"] + 1, schedule["eval_every"])
                },
            }
        )
    return sorted(rows, key=lambda row: int(row["trial"].split()[-1]))


def clause_row(
    clause: str, qualifier: str, value: float, low: float, high: float, margin: float | None, outcome: str
) -> dict[str, Any]:
    """Build one row of the clause readings table.

    Args:
        clause: The clause id.
        qualifier: What the reading is cut on.
        value: The difference read.
        low: Its interval's lower end.
        high: Its interval's upper end.
        margin: The clause's margin; none for a measured clause.
        outcome: The clause's outcome word.

    Returns:
        The row.
    """
    return {
        "clause": clause,
        "qualifier": qualifier,
        "value": value,
        "ci_low": low,
        "ci_high": high,
        "bar": None,
        "margin": margin,
        "outcome": outcome,
    }


# ===============================
# Figures
# ===============================


def row_name(row: dict[str, Any]) -> str:
    """Name a variant's row in the C1 figure: its display name and its own pooled strict F1.

    Args:
        row: A row of the variants table.

    Returns:
        The row name.
    """
    return f"{NAMES[row['variant']]} ({F1_POINTS * row['pooled_strict_f1']:.1f})"


def difference_forest(
    records: list[dict[str, Any]],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    margin: float,
    band_label: str,
    zero_label: str,
    xlim: tuple[float, float],
    ticks: list[float],
    sort: SORT | None = None,
) -> Any:
    """Draw differences from a reference as a forest chart against an equivalence band.

    The band spans the margin, the zero line names the reference, and both
    bounds are dashed as strong as the zero line. A value column prints each
    difference with its interval, and the given ticks are signed.

    Args:
        records: One record per row, with `label`, `estimate`, `low`, `high` and `emphasis`, in points.
        title: The figure title.
        xlabel: The x-axis label.
        ylabel: The y-axis label.
        margin: The equivalence margin, in points.
        band_label: The band's legend entry.
        zero_label: The zero line's legend entry.
        xlim: The x-axis limits; a row past them keeps its numbers in the value column.
        ticks: The x-axis ticks.
        sort: The row order; the records' own when omitted.

    Returns:
        The datachart figure.
    """
    # the margin band, the zero line, and both margin bounds as strong as the zero line
    bound = {"plot_vline_style": LINE_STYLE.DASHED, "plot_vline_alpha": 1.0}
    figure = ForestChart(
        records,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        vspans={"xmin": -margin, "xmax": margin, "label": band_label},
        vlines=[{"x": 0.0, "label": zero_label}, {"x": -margin, "style": bound}, {"x": margin, "style": bound}],
        sort=sort,
        show_values=True,
        values_title="Difference [95% interval]",
        value_format="{x:.1f}",
        style={"plot_forest_interval_width": 1.5},
        xmin=xlim[0],
        xmax=xlim[1],
        figsize=ONE_COLUMN,
        show_grid=SHOW_GRID.X,
        show_legend=True,
        legend={"location": LEGEND_LOCATION.OUTSIDE_BOTTOM},
    )

    # a tick at every given step, so both bounds are labelled
    figure.axes[0].set_xticks(ticks, [f"{tick:+.0f}".replace("-", MINUS) if tick else "0" for tick in ticks])
    return figure


def c1_figure(rows: list[dict[str, Any]]) -> Any:
    """Draw every encoder's pooled test strict F1 minus SloBERTa on ijs-black against the margin (C1).

    A forest chart: one row per encoder with its two-level paired-bootstrap
    interval, sorted by the difference, the pilot highlighted and the others
    muted, against the equivalence band. The value column prints each
    difference with its interval.

    Args:
        rows: The rows of the variants table, the reference's included.

    Returns:
        The datachart figure.
    """
    # one record per encoder, in points
    records = [
        {
            "label": row_name(r),
            "estimate": F1_POINTS * r["minus_reference"],
            "low": F1_POINTS * r["minus_reference_low"],
            "high": F1_POINTS * r["minus_reference_high"],
            "emphasis": "highlight" if r["variant"] == PILOT else "background",
        }
        for r in rows
        if r["variant"] != REFERENCE
    ]
    baseline = next(r["pooled_strict_f1"] for r in rows if r["variant"] == REFERENCE)
    margin = F1_POINTS * MARGIN

    ticks = [-2 * margin, -margin, 0.0, margin]
    return difference_forest(
        records,
        title="Encoders minus SloBERTa",
        xlabel="Pooled test strict span F1 minus SloBERTa on ijs-black (points)",
        ylabel="Encoder (own F1, points)",
        margin=margin,
        band_label=f"equivalence margin (\u00b1{margin:.0f} points)",
        zero_label=f"{NAMES[REFERENCE]} ({F1_POINTS * baseline:.1f})",
        xlim=(-10.0, margin + 2.5),
        ticks=ticks,
        sort=SORT.DESCENDING,
    )


# ===============================
# Main function
# ===============================


def get_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--config", type=Path, default=EXPERIMENT.config_path, help="the experiment config")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Score every run and write the tables and the C1 figure.

    Args:
        args: Parsed command-line arguments.
    """
    config = load_yaml(args.config)
    entries = config["evaluation"]["entries"]
    datasets = [task_entry(entry).dataset for entry in entries]
    pooled = [task_entry(entry).dataset for entry in config["evaluation"]["pooled"]]

    # load the test documents and score every run
    gold = {task_entry(entry).dataset: load_split(entry, "test") for entry in entries}
    groups = scored_runs(gold)

    # the variants table, per-label F1 and the pilot's trials
    rows = variant_rows(groups, datasets, pooled)
    write_table("train-backbone-test-f1-by-variant", rows)
    write_table("train-backbone-test-f1-by-label", label_rows(groups, gold, pooled))
    write_table("train-backbone-test-f1-by-seed", seed_rows(groups, pooled))
    write_table("search-modernbert-pilot-val-f1-by-trial", trial_rows(config, groups))

    # the later rounds' tables and figures, and their rows for the shared tables
    # imported here: each round script imports this one's helpers
    from analysis_r2 import suk_trained_readings
    from analysis_r3 import suk_prompt_readings

    by_variant = {row["variant"]: row for row in rows}
    round_two = suk_trained_readings(config, gold, datasets, pooled, by_variant[PILOT])
    round_three = suk_prompt_readings(round_two["groups"], gold)

    # the clause readings and the verdict table
    c1 = by_variant[PILOT]
    c2 = difference(groups[PILOT], groups[MULTILINGUAL], pooled)
    c1_outcome = comparison_outcome(c1["minus_reference_low"], c1["minus_reference_high"], MARGIN)
    write_table(
        "clause-readings",
        [
            clause_row(
                "C1",
                POOLED,
                c1["minus_reference"],
                c1["minus_reference_low"],
                c1["minus_reference_high"],
                MARGIN,
                c1_outcome,
            ),
            clause_row("C2", POOLED, c2.estimate, c2.low, c2.high, None, "answered"),
            *round_two["clauses"],
            *round_three["clauses"],
        ],
    )
    # the pilot as C1 read it, then round 2's rows: the amended Verdict rule gives C3 the word
    write_table(
        "verdict-by-variant",
        [
            {
                "variant": PILOT,
                "clause": "C1",
                "role": "variant",
                "adopted": "no",
                "test_split": POOLED,
                "strict_f1": c1["pooled_strict_f1"],
                "minus_reference": c1["minus_reference"],
                "minus_reference_low": c1["minus_reference_low"],
                "minus_reference_high": c1["minus_reference_high"],
            },
            *round_two["verdict"],
        ],
    )
    logger.info(
        "C1 %s: %.4f [%.4f, %.4f]",
        c1_outcome,
        c1["minus_reference"],
        c1["minus_reference_low"],
        c1["minus_reference_high"],
    )
    logger.info("C2 pilot minus mmBERT-base: %.4f [%.4f, %.4f]", c2.estimate, c2.low, c2.high)

    # the C1 figure and the table it draws
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    write_table(
        C1_FIGURE,
        [
            {
                "variant": row["variant"],
                "name": NAMES[row["variant"]],
                "pooled_strict_f1": row["pooled_strict_f1"],
                "minus_reference": row["minus_reference"],
                "minus_reference_low": row["minus_reference_low"],
                "minus_reference_high": row["minus_reference_high"],
                "margin": MARGIN,
            }
            for row in sorted((r for r in rows if r["variant"] != REFERENCE), key=lambda r: -r["minus_reference"])
        ],
    )
    claim = Claim("C1", "strict span F1 minus SloBERTa on ijs-black, points", threshold=-F1_POINTS * MARGIN)
    save_figure(lambda: c1_figure(rows), FIGURES_DIR / f"{C1_FIGURE}.svg", claim=claim)

    # the audit counts
    tuning = {normalised_hash(e["text"]) for entry in config["evaluation"]["pooled"] for e in load_split(entry, "val")}
    shared = sum(1 for d in datasets for e in gold[d] if normalised_hash(e["text"]) in tuning)
    seeds = {variant: len({r["seed"] for r in group}) for variant, group in groups.items()}
    fewest = min(seeds, key=lambda variant: seeds[variant])
    short = sorted(variant for variant, count in seeds.items() if count < len(config["seeds"]["default"]))
    own = sum(len(group) for group in groups.values() if group[0]["source"] == "this experiment")
    stored = sum(len(group) for group in groups.values()) - own
    write_table(
        "audit-count-by-check",
        [
            {
                "check": "rows shared between splits",
                "count": shared,
                "expected": 0,
                "note": "" if not shared else "test documents whose text sits in the pooled validation splits",
            },
            {
                "check": "fewest rows per cell",
                "count": sum(len(gold[d]) for d in pooled),
                "expected": None,
                "note": "documents in the pooled ssj500k and SUK test splits, the one cell both clauses read",
            },
            {
                "check": "fewest seeds per configuration",
                "count": seeds[fewest],
                "expected": len(config["seeds"]["default"]),
                "note": "" if not short else f"{', '.join(short)}: stored runs of the backbone experiment",
            },
            {
                "check": "tracked runs",
                "count": own,
                "expected": LAUNCHED_RUNS,
                "note": f"plus {stored} stored seeded runs of the backbone experiment's encoders",
            },
            {"check": "scratch runs", "count": 0, "expected": None, "note": "the run search reads tracked runs only"},
            *round_two["audit"],
            *round_three["audit"],
        ],
    )


if __name__ == "__main__":
    main(get_args())
