"""Tables and figures of modernbert-corpus-length-slovenian.

One step per subcommand:

- `data` tables the rebuilt corpus from its pretokenize manifest, the tokens per word of each
  source from the manifest and the curated corpus's word counts, and the training settings from
  the six-pass config; all three inputs are copied into configs/ without local paths.
- `margin` sets the comparison margin from the calibration runs (D6): it picks each scratch run
  of the pilot and of its half-length checkpoint at its best threshold on validation (D7), scores
  the pooled test documents at it, and halves the width of the two-level paired interval.

Args:
    step: data, margin, training, figures, or results (default: results, the tracked runs).
        Training and results use the four document-resampled exports in interim/validation-20261229.
        Score each with the pilot's bootstrap_loss.py using --batch-size 16 --by-document
        and --name set to its variant. Figures reads the saved tables without the tracker.

Example:

    uv run --group analysis python \
        experiments/programmes/slovene-encoders/2026-12-11-modernbert-corpus-length-slovenian/analysis.py data

"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from statistics import mean
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from slm4ie.evaluation.gliner_training import GlinerExperiment, load_split
from slm4ie.evaluation.scoring import seeded_paired_difference_interval
from slm4ie.utils.config import load_yaml

EXPERIMENTS = next(p for p in Path(__file__).resolve().parents if p.name == "experiments")
TOOLS = EXPERIMENTS / "tools"
sys.path.insert(0, str(TOOLS if (TOOLS / "create_assets.py").is_file() else EXPERIMENTS))

from analysis_helpers import (  # noqa: E402
    comparison_outcome,
    corpus_dataset_tables,
    find_runs,
    normalised_hash,
    pick_threshold,
    pooled_counts,
    predictions_dir,
    score_predictions,
    strict_counts,
    threshold_grid,
    training_settings,
)
from create_assets import FULL_WIDTH, ONE_COLUMN, Claim, save_figure, save_table  # noqa: E402
from datachart.charts import LineChart  # noqa: E402
from datachart.config import config as chart_config  # noqa: E402
from datachart.typings import LineRecordAttrs  # noqa: E402
from datachart.constants import SHOW_GRID  # noqa: E402
from datachart.utils import Grid  # noqa: E402
from datachart_themes.slm4ie import PALETTE  # noqa: E402

# ===============================
# Constants
# ===============================

RECORD_DIR = Path(__file__).resolve().parent
EXPERIMENT = GlinerExperiment.from_script(__file__)
TABLES = RECORD_DIR / "tables"
MANIFEST = RECORD_DIR / "configs" / "corpus-manifest.json"
WORDS = RECORD_DIR / "configs" / "curated-words-by-source.json"
TRAIN_CONFIG = RECORD_DIR / "configs" / "pretrain-six-pass.yaml"
DATASET = "slm4ie-pretrain-looser"
TRAINING_KEYS = (
    "max_duration",
    "optimizer.lr",
    "global_train_batch_size",
    "mlm_probability",
    "scheduler.t_warmup",
    "scheduler.t_decay",
    "eval_interval",
    "eval_loader.dataset.mlm_probability",
)
# the calibration pair of D6: the pilot against its own constant-rate checkpoint at 33B tokens
CALIBRATED = "pilot"
CALIBRATION_REFERENCE = "pilot-half"
CALIBRATION_RUNS = "tags.tier = 'scratch' and tags.type = 'baseline' and attributes.status = 'FINISHED'"
# D6's rounding: half the interval width, rounded up to this step, and never under the floor
MARGIN_STEP = 0.5
MARGIN_FLOOR = 1.0
VARIANTS = ("pilot", "pilot-length", "four-pass", "six-pass")
TRACKED = "tags.tier = 'tracked' and tags.type = 'baseline' and tags.round = 'R1' and attributes.status = 'FINISHED'"
# detached training snapshots recorded HEAD as the branch
BACKBONES = TRACKED + " and tags.branch = 'HEAD' and tags.base_commit = '9a401674b9f04aa475d15f4ce65703dba21ac98c'"
PRETRAINING = TRACKED + f" and tags.branch = 'exp/{EXPERIMENT.slug}' and tags.base_commit = '720e32a'"
VALIDATION = EXPERIMENT.data_dir / "interim" / "validation-20261229"
PILOT_RUN = "0e0b096cf1524a028905c8c2d1085f45"
BIN_SIZE = 500
GRADIENT_INTERVAL = 10
MIN_DOCUMENTS = 100
WARMUP = 2_000_000_000
DECAY_START = 153_195_300_000
COMPARISONS = (
    ("C1", "six-pass", "pilot"),
    ("C2", "six-pass", "four-pass"),
    ("C3", "pilot-length", "pilot"),
    ("", "four-pass", "pilot"),
)

# ===============================
# Helper functions
# ===============================


def tokens_per_word(manifest: dict, words: dict) -> list[dict[str, Any]]:
    """Divide each source's tokens, both splits, by its words in the curated corpus.

    Args:
        manifest: The pretokenize manifest, with per-source token counts per split.
        words: The curated corpus's word counts per source.

    Returns:
        One row per source with its words, tokens and tokens per word, most words first.

    Raises:
        KeyError: If a source of the manifest has no word count.
    """
    rows = []
    for source, splits in manifest["counts"].items():
        word_count = words["by_dataset"][source]["word_count"]
        token_count = sum(split["tokens"] for split in splits.values())
        rows.append(
            {
                "source": source,
                "words": word_count,
                "tokens": token_count,
                "tokens_per_word": round(token_count / word_count, 3),
            }
        )
    return sorted(rows, key=lambda row: -row["words"])


def margin_from_width(width: float) -> float:
    """Turn a paired interval's width into the comparison margin, as D6 sets it.

    Args:
        width: The width of the 95% paired interval, in points of F1.

    Returns:
        Half the width, rounded up to `MARGIN_STEP` points, and at least `MARGIN_FLOOR`.
    """
    return max(MARGIN_FLOOR, math.ceil(width / 2 / MARGIN_STEP) * MARGIN_STEP)


def scored_runs(pooled: list[str], floor: float, *, calibration: bool) -> dict[str, list[dict[str, Any]]]:
    """Pick each run's threshold on validation and score its test documents at it.

    Args:
        pooled: The datasets pooled for the pick and the comparison.
        floor: The prediction floor the runs saved their spans down to.
        calibration: Select scratch runs for the margin instead of tracked runs.

    Returns:
        Runs grouped by checkpoint and sorted by seed.

    Raises:
        ValueError: If any checkpoint lacks the planned seed set.
    """
    # separate the calibration pair from the tracked comparison
    found = find_runs(EXPERIMENT.mlflow_experiment, CALIBRATION_RUNS if calibration else BACKBONES)
    variants = (CALIBRATED, CALIBRATION_REFERENCE) if calibration else VARIANTS
    val_gold = {dataset: load_split(f"ner/{dataset}", "val") for dataset in pooled}
    test_gold = {dataset: load_split(f"ner/{dataset}", "test") for dataset in pooled}
    grid = threshold_grid(floor)

    # pick each run's threshold on validation, then score test at it
    groups: dict[str, list[dict[str, Any]]] = {name: [] for name in variants}
    for run in found:
        variant = run.data.tags["variant"]
        if variant not in groups:
            continue
        folder = predictions_dir(run.info.run_id, EXPERIMENT.data_dir)
        threshold, val_f1 = pick_threshold(folder, val_gold, pooled, grid)
        groups[variant].append(
            {
                "run_id": run.info.run_id,
                "seed": int(run.data.tags["seed"]),
                "threshold": threshold,
                "val_f1": val_f1,
                "scores": score_predictions(folder, test_gold, "test", threshold),
                "fixed": None if calibration else score_predictions(folder, test_gold, "test", 0.5),
            }
        )

    # repeated launches must not give a seed extra weight
    expected = load_yaml(EXPERIMENT.config_path)["seeds"]["default"]
    for variant, runs in groups.items():
        runs.sort(key=lambda run: run["seed"])
        if [run["seed"] for run in runs] != expected:
            raise ValueError(f"expected seeds {expected} for {variant}, got {[r['seed'] for r in runs]}")
    return groups


def margin_tables(groups: dict[str, list[dict[str, Any]]], pooled: list[str]) -> float:
    """Write the calibration runs' scores and the margin their paired interval sets.

    Args:
        groups: The calibration runs per checkpoint, from `calibration_runs`.
        pooled: The datasets pooled for the comparison.

    Returns:
        The margin, in points of strict span F1.
    """
    # one row per run, at its picked threshold
    save_table(
        [
            {
                "variant": variant,
                "seed": run["seed"],
                "threshold": run["threshold"],
                "val_f1": round(100 * run["val_f1"], 2),
                "test_f1": round(100 * pooled_counts(run["scores"], pooled).f1, 2),
                "run_id": run["run_id"],
            }
            for variant, runs in groups.items()
            for run in runs
        ],
        TABLES / "train-backbone-calibration-f1-by-run.csv",
    )

    # the two-level paired interval of the pilot minus its half-length checkpoint
    interval = seeded_paired_difference_interval(
        [strict_counts(run["scores"], pooled) for run in groups[CALIBRATED]],
        [strict_counts(run["scores"], pooled) for run in groups[CALIBRATION_REFERENCE]],
    )
    width = 100 * (interval.high - interval.low)
    margin = margin_from_width(width)
    save_table(
        [
            {
                "comparison": f"{CALIBRATED} minus {CALIBRATION_REFERENCE}",
                "difference": round(100 * interval.estimate, 2),
                "low": round(100 * interval.low, 2),
                "high": round(100 * interval.high, 2),
                "width": round(width, 2),
                "margin": margin,
            }
        ],
        TABLES / "train-backbone-calibration-margin-by-comparison.csv",
    )
    return margin


def backbone_tables(pooled: list[str], floor: float) -> list[dict[str, Any]]:
    """Score the first round's pooled test sets and return the comparison readings."""
    # keep the margin frozen at its pretraining value
    with (TABLES / "train-backbone-calibration-margin-by-comparison.csv").open() as source:
        margin = float(next(csv.DictReader(source))["margin"])
    groups = scored_runs(pooled, floor, calibration=False)
    rows = []
    summary = {}
    for variant, runs in groups.items():
        seeds = [
            {
                "variant": variant,
                "seed": run["seed"],
                "threshold": run["threshold"],
                "validation_f1": 100 * run["val_f1"],
                "test_f1": 100 * pooled_counts(run["scores"], pooled).f1,
                "fixed_f1": 100 * pooled_counts(run["fixed"], pooled).f1,
                **{f"{name}_f1": 100 * pooled_counts(run["scores"], [name]).f1 for name in pooled},
                "run_id": run["run_id"],
            }
            for run in runs
        ]
        rows.extend(seeds)
        summary[variant] = {key: mean(row[key] for row in seeds) for key in seeds[0] if key.endswith("_f1")}
    save_table(rows, TABLES / "train-backbone-f1-by-run.csv")

    # compare the same test documents, resampling each model's seeds independently
    readings = []
    for clause, variant, reference in COMPARISONS:
        interval = seeded_paired_difference_interval(
            [strict_counts(run["scores"], pooled) for run in groups[variant]],
            [strict_counts(run["scores"], pooled) for run in groups[reference]],
        )
        low, high = 100 * interval.low, 100 * interval.high
        prefix = "vs_four" if reference == "four-pass" else "vs_pilot"
        summary[variant].update({prefix: 100 * interval.estimate, f"{prefix}_low": low, f"{prefix}_high": high})
        if clause:
            readings.append(
                dict(
                    clause=clause,
                    qualifier=variant,
                    value=100 * interval.estimate,
                    ci_low=low,
                    ci_high=high,
                    bar=None,
                    margin=margin,
                    outcome=comparison_outcome(low, high, margin),
                )
            )
    keys = list(summary["six-pass"])
    save_table(
        [{"variant": v, **{k: summary[v].get(k) for k in keys}, "margin": margin} for v in reversed(VARIANTS)],
        TABLES / "train-backbone-f1-by-variant.csv",
    )

    # check test text against both splits used to select thresholds
    tuning = {normalised_hash(e["text"]) for name in pooled for e in load_split(f"ner/{name}", "val")}
    test = [e for name in pooled for e in load_split(f"ner/{name}", "test")]
    shared = sum(normalised_hash(e["text"]) in tuning for e in test)
    save_table(
        [
            dict(check="rows shared between splits", count=shared, expected=0, note="Pooled test versus validation"),
            dict(check="fewest rows per cell", count=len(test), expected=None, note="Pooled test"),
            dict(
                check="fewest seeds per configuration", count=min(map(len, groups.values())), expected=5, note="GLiNER"
            ),
            dict(check="tracked runs", count=len(rows) + len(VARIANTS) - 1, expected=23, note="GLiNER and pretraining"),
            dict(check="scratch runs", count=0, expected=None, note=""),
        ],
        TABLES / "audit-count-by-check.csv",
    )
    return readings


def document_loss(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Resample documents within a source using the validation scorer's seed and masking counts."""
    # aggregate chunks before resampling
    totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for row in rows:
        pair = totals[row["document"]]
        pair[0] += int(row["masked_tokens"])
        pair[1] += float(row["loss_sum"])
    counts, sums = np.array([totals[key] for key in sorted(totals)]).T

    # match the exported scorer, weighting each draw by its masked tokens
    draws = np.random.default_rng(17).integers(0, len(counts), size=(1000, len(counts)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return dict(
        documents=len(counts),
        loss=sums.sum() / counts.sum(),
        ci_low=np.percentile(means, 2.5),
        ci_high=np.percentile(means, 97.5),
    )


def export_rows(variant: str, tokens: float, run_id: str) -> list[dict[str, Any]]:
    """Collect pooled and eligible source intervals for one exported checkpoint."""
    with (VALIDATION / f"bootstrap-final-loss-{variant}.csv").open() as source:
        overall = next(csv.DictReader(source))
    with (VALIDATION / f"validation-sample-loss-{variant}.csv").open() as source:
        samples = list(csv.DictReader(source))
    if len(samples) != int(overall["samples"]) or sum(int(s["masked_tokens"]) for s in samples) != int(
        overall["masked_tokens"]
    ):
        raise ValueError(f"Incomplete validation sample table for {variant}")

    # keep every document in the pooled value, even for small sources
    base = dict(variant=variant, measurement="export", tokens_b=tokens / 1e9, run_id=run_id)
    rows = [
        dict(
            **base,
            source="all",
            documents=len({s["document"] for s in samples}),
            **{k: float(overall[k]) for k in ("loss", "ci_low", "ci_high")},
        )
    ]
    grouped = defaultdict(list)
    for sample in samples:
        grouped[sample["source"]].append(sample)
    for name, group in sorted(grouped.items()):
        if len({s["document"] for s in group}) >= MIN_DOCUMENTS:
            rows.append(dict(**base, source=name, **document_loss(group)))
    return rows


def training_bins(
    variant: str, run_id: str, tokens: dict[int, float], loss: dict[int, float], gradient: dict[int, float]
) -> list[dict[str, Any]]:
    """Count spikes only in windows with every scheduled reading, retaining gaps for the audit."""
    rows = []
    for start in range(min(tokens), max(tokens), BIN_SIZE):
        end = min(start + BIN_SIZE, max(tokens))
        # loss uses the batch start and gradient norm the completed batch
        losses = [loss[i] for i in range(start, end) if i in loss]
        norms = [gradient[i] for i in range(start + GRADIENT_INTERVAL, end + 1, GRADIENT_INTERVAL) if i in gradient]
        complete = len(losses) == end - start
        observed = len(norms) == (end - start) // GRADIENT_INTERVAL and bool(norms)
        rows.append(
            dict(
                variant=variant,
                batch=end,
                tokens_b=tokens[end] / 1e9 if end in tokens else None,
                batches=end - start,
                logged=len(losses),
                gradients=len(norms),
                after_warmup=int(tokens[start] >= WARMUP) if start in tokens else None,
                loss=mean(losses) if complete else None,
                loss_max=max(losses) if complete else None,
                norm=mean(norms) if observed else None,
                norm_max=max(norms) if observed else None,
                norm_min=min(norms) if observed else None,
                loss_spike=int(max(losses) - mean(losses) > 0.5) if complete else None,
                norm_spike=int(max(norms) > 3 * mean(norms)) if observed else None,
                run_id=run_id,
            )
        )
    return rows


def training_tables() -> None:
    """Read the three training histories for round one, keeping the latest observation after restarts."""
    from mlflow import MlflowClient
    from slm4ie.utils.mlflow import resolve_tracking_uri

    client = MlflowClient(resolve_tracking_uri(None))
    runs = find_runs(EXPERIMENT.mlflow_experiment, PRETRAINING)
    if sorted(r.data.tags["variant"] for r in runs) != sorted(VARIANTS[1:]):
        raise ValueError("Expected one pretraining history per rebuilt checkpoint")
    bins = []
    stability = []
    exports = export_rows("pilot", 66_839_400_000, PILOT_RUN)
    curve = []
    for run in sorted(runs, key=lambda r: VARIANTS.index(r.data.tags["variant"])):
        variant, run_id = run.data.tags["variant"], run.info.run_id
        histories = {}
        repeated = {}
        for key in ("time/token", "loss/train/total", "gradient_norms/l2_norm", "metrics/eval/LanguageCrossEntropy"):
            points = client.get_metric_history(run_id, key)
            histories[key] = {p.step: p.value for p in sorted(points, key=lambda p: p.timestamp)}
            repeated[key] = len(points) - len(histories[key])
        tokens = histories["time/token"]
        gradients = histories["gradient_norms/l2_norm"]
        windows = training_bins(variant, run_id, tokens, histories["loss/train/total"], gradients)
        bins.extend(windows)
        after = [norm for step, norm in gradients.items() if tokens.get(step, 0) >= WARMUP]
        stability.append(
            dict(
                variant=variant,
                batches=max(tokens) - min(tokens),
                logged=len(histories["loss/train/total"]),
                repeated_loss=repeated["loss/train/total"],
                repeated_norm=repeated["gradient_norms/l2_norm"],
                incomplete=sum(
                    w["logged"] != w["batches"] or w["gradients"] != w["batches"] // GRADIENT_INTERVAL for w in windows
                ),
                loss_spikes=sum(w["loss_spike"] for w in windows if w["loss_spike"] is not None),
                norm_spikes=sum(w["norm_spike"] for w in windows if w["norm_spike"] is not None),
                norm_min=min(after),
                norm_max=max(after),
                run_id=run_id,
            )
        )
        exports.extend(export_rows(variant, tokens[max(tokens)], run_id))
        if variant == "six-pass":
            curve = [
                dict(
                    variant=variant,
                    measurement="training",
                    tokens_b=tokens[i] / 1e9,
                    run_id=run_id,
                    source="all",
                    documents=None,
                    loss=value,
                    ci_low=None,
                    ci_high=None,
                )
                for i, value in sorted(histories["metrics/eval/LanguageCrossEntropy"].items())
                if WARMUP <= tokens[i] <= DECAY_START
            ]
    save_table(bins, TABLES / "training-dynamics-by-tokens.csv")
    save_table(stability, TABLES / "training-stability-by-variant.csv")
    save_table([row for row in exports if row["source"] == "all"] + curve, TABLES / "validation-loss-by-tokens.csv")
    save_table([row for row in exports if row["source"] != "all"], TABLES / "validation-loss-by-source.csv")


# ===============================
# Figures
# ===============================


def validation_figure(rows: list[dict[str, str]]) -> Any:
    """Mark the exported models separately from the logged constant-rate evaluations."""
    curve: list[LineRecordAttrs] = [
        {"x": float(r["tokens_b"]), "y": float(r["loss"])} for r in rows if r["measurement"] == "training"
    ]
    figure = LineChart(
        curve,
        title="Masked-token validation loss",
        xlabel="Tokens seen (billions)",
        ylabel="Cross-entropy (nats)",
        show_grid=SHOW_GRID.Y,
        figsize=ONE_COLUMN,
    )
    axis = figure.axes[0]
    axis.lines[0].set_label("Constant rate")
    for r in rows:
        if r["measurement"] == "training":
            continue
        pilot = r["variant"] == "pilot"
        value = float(r["loss"])
        axis.errorbar(
            [float(r["tokens_b"]) + {"pilot": -2, "pilot-length": 2}.get(r["variant"], 0)],
            [value],
            yerr=[[value - float(r["ci_low"])], [float(r["ci_high"]) - value]],
            fmt="s" if pilot else "o",
            capsize=3,
            color=PALETTE[3 if pilot else 4],
            label={"pilot": "Pilot", "pilot-length": "Rebuilt corpus"}.get(r["variant"]),
        )
    axis.set_xlim(0, 180)
    axis.set_ylim(0.8, 1.5)
    axis.legend(loc="upper right", frameon=False, fontsize=chart_config.get("plot_legend_font_size"))
    return figure


def dynamics_figure(rows: list[dict[str, str]]) -> Any:
    """Show means and maxima after warmup, separating the branches from the full run."""
    charts = []
    for key, title, unit in (
        ("loss", "Training loss", "Cross-entropy (nats)"),
        ("norm", "Gradient norm", "L2 norm (unitless)"),
    ):
        curves, labels, styles = [], [], []
        for variant, name, color in (("six-pass", "Six", 4), ("pilot-length", "Short", 3), ("four-pass", "Four", 1)):
            subset = [r for r in rows if r["variant"] == variant and r["after_warmup"] == "1" and r[key]]
            for suffix, label in (("", "mean"), ("_max", "max")):
                curves.append([{"x": float(r["tokens_b"]), "y": float(r[key + suffix])} for r in subset])
                labels.append(f"{name} {label}")
                styles.append({"plot_line_color": PALETTE[color], "plot_line_style": "--" if suffix else "-"})
        charts.append(
            LineChart(
                curves,
                subtitle=labels,
                style=styles,
                title=title,
                xlabel="Tokens seen (billions)",
                ylabel=unit,
                show_grid=SHOW_GRID.Y,
                scaley="log" if key == "norm" else "linear",
            )
        )
    figure = Grid(charts, max_cols=2, title="Training after warmup", figsize=FULL_WIDTH, show_legend=True)
    for row in rows:
        if row["after_warmup"] == "1" and row["norm_spike"] == "1":
            figure.axes[1].plot(float(row["tokens_b"]), float(row["norm_max"]), "D", color=PALETTE[-1])
    return figure


def figures(*, log: bool = False) -> None:
    """Draw the loss and stability figures from the saved training tables."""
    (RECORD_DIR / "figures").mkdir(exist_ok=True)
    for name, build, claim in (
        ("validation-loss-by-tokens", validation_figure, Claim("Q1", "Masked-token loss")),
        ("training-dynamics-by-tokens", dynamics_figure, Claim("Q2", "Loss and gradient norm")),
    ):
        with (TABLES / f"{name}.csv").open() as source:
            rows = list(csv.DictReader(source))
        path = RECORD_DIR / "figures" / f"{name}.svg"
        save_figure(lambda build=build, rows=rows: build(rows), path, claim=claim)
        if log:
            from mlflow import MlflowClient
            from slm4ie.utils.mlflow import resolve_tracking_uri

            main_id = next(r["run_id"] for r in rows if r["variant"] == "six-pass")
            MlflowClient(resolve_tracking_uri(None)).log_artifact(main_id, str(path), artifact_path="analysis")


# ===============================
# Main function
# ===============================


def get_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "step",
        choices=["data", "margin", "training", "results", "figures"],
        nargs="?",
        default="results",
        help="Summarize data, calibrate the margin or score the tracked runs",
    )
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Run one step of the analysis.

    Args:
        args: The parsed arguments, naming the step.

    Raises:
        FileNotFoundError: If an input copied into configs/ is missing.
    """
    if args.step == "figures":
        figures()
        return
    if args.step in ("training", "results"):
        training_tables()
        figures(log=True)
        if args.step == "training":
            return
    if args.step == "results":
        config = load_yaml(EXPERIMENT.config_path)
        pooled = [entry.split("/", 1)[1] for entry in config["evaluation"]["pooled"]]
        save_table(backbone_tables(pooled, config["prediction_floor"]), TABLES / "clause-readings.csv")
        return
    if args.step == "margin":
        config = load_yaml(EXPERIMENT.config_path)
        pooled = [entry.split("/", 1)[1] for entry in config["evaluation"]["pooled"]]
        margin = margin_tables(scored_runs(pooled, config["prediction_floor"], calibration=True), pooled)
        print(f"margin: {margin} points of strict span F1")
        return

    # check the inputs copied into configs/
    for path in (MANIFEST, WORDS, TRAIN_CONFIG):
        if not path.is_file():
            raise FileNotFoundError(f"input missing: {path}")
    manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
    words = json.loads(WORDS.read_text(encoding="utf8"))
    config = yaml.safe_load(TRAIN_CONFIG.read_text(encoding="utf8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected training settings in {TRAIN_CONFIG}")

    # table the corpus and the training settings
    corpus_dataset_tables(manifest, DATASET, TABLES)
    save_table(tokens_per_word(manifest, words), TABLES / "tokens-per-word-by-source.csv")
    save_table(training_settings(config, TRAINING_KEYS), TABLES / "training-value-by-setting.csv")


if __name__ == "__main__":
    main(get_args())
