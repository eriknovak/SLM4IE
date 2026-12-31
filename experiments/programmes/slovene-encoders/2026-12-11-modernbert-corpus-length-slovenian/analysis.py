"""Tables and figures of modernbert-corpus-length-slovenian.

One step per subcommand:

- `data` tables the rebuilt corpus from its pretokenize manifest, the tokens per word of each
  source from the manifest and the curated corpus's word counts, and the training settings from
  the six-pass config; all three inputs are copied into configs/ without local paths.
- `round3` checks matching prompts and compares order and inventory on the saved test predictions.
- `round2` scores the Slovene runs. `sensitivity` repeats the comparisons excluding shared
  documents after count_split_overlap.py test --save-ids. `old-validation` compares the exports
  on both splits after count_split_overlap.py validation --reverse.
- `margin` sets the comparison margin from the calibration runs (D6): it picks each scratch run
  of the pilot and of its half-length checkpoint at its best threshold on validation (D7), scores
  the pooled test documents at it, and halves the width of the two-level paired interval.

Args:
    step: data, margin, training, figures, round2, round3, sensitivity, old-validation or results (all rounds).
        Training and results use the four document-resampled exports in interim/validation-20261229.
        Score each with the pilot's bootstrap_loss.py using --batch-size 16 --by-document
        and --name set to its variant. Figures reads the saved tables without the tracker.

Example:

    uv run --group analysis python \
        experiments/programmes/slovene-encoders/2026-12-11-modernbert-corpus-length-slovenian/analysis.py data

"""

import argparse
import csv
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from statistics import mean, stdev
from pathlib import Path
from typing import Any, cast

import numpy as np
import yaml

from slm4ie.evaluation.gliner_training import GlinerExperiment, load_split
from slm4ie.evaluation.scoring import N_RESAMPLES, SEED, Counts, score_document, seeded_paired_difference_interval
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
from create_assets import FULL_WIDTH, Claim, save_figure, save_table as write_table  # noqa: E402
from datachart.charts import ForestChart, LineChart  # noqa: E402
from datachart.config import config as chart_config  # noqa: E402
from datachart.typings import ForestRecordAttrs, ForestStyleAttrs, LineRecordAttrs, VLineStyleAttrs  # noqa: E402
from datachart.constants import LEGEND_LOCATION, LINE_STYLE, SHOW_GRID  # noqa: E402
from datachart.utils import Grid  # noqa: E402
from datachart_themes.slm4ie import INK, INK_MUTED, PALETTE  # noqa: E402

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
MODEL_LABELS = {
    "pilot": "Original pilot · 4 passes",
    "pilot-half": "Original pilot · about 2 passes",
    "pilot-length": "Rebuilt corpus · 2.4 passes",
    "four-pass": "Rebuilt corpus · 4 passes",
    "six-pass": "Rebuilt corpus · 6 passes",
}
R2_VARIANTS = tuple(f"{name}-suk" for name in VARIANTS)
MODEL_COLORS = {"pilot": PALETTE[0], "pilot-length": PALETTE[3], "four-pass": PALETTE[1], "six-pass": PALETTE[4]}
R2_COMMIT = "6e12e0b6d56a1df1e3723920b3deaca6c34dc557"
R3_COMMIT = "d901dc7591bc69d81bddad910e04bb80e3d4a3db"
SHARED = ("PER", "LOC", "ORG")
PROMPTS = {
    "suk-prompt": ("Location first", "SUK"),
    "slavicner-aligned": ("Location first", "SlavicNER"),
    "suk-swapped": ("Organization first", "SUK"),
    "slavicner-prompt": ("Organization first", "SlavicNER"),
}
PROMPT_METRICS = ("shared_f1", "shared_recall", "location_error", "organization_error")
R2_PAIRS = (
    ("C4", "six-pass-suk", "pilot-suk"),
    ("C5", "six-pass-suk", "four-pass-suk"),
    ("C6", "pilot-length-suk", "pilot-suk"),
    ("C7", "four-pass-suk", "pilot-length-suk"),
    ("C8", "pilot-suk", "pilot-suk"),
)
R1_BACKBONE_COMMIT = "9a401674b9f04aa475d15f4ce65703dba21ac98c"
R1_PRETRAIN_COMMIT = "720e32a"
R2_SWEEP_COMMIT = "a81d00c4778ba2d004e41b9114a5713804ed6fae"
R2_WARMUP_LOG_STEP = 250
R2_MARGIN = 1.0
BOOTSTRAP_SEED = 17
BOOTSTRAP_RESAMPLES = 1000
LOSS_SPIKE_DELTA = 0.5
NORM_SPIKE_RATIO = 3
PILOT_TOKENS = 66_839_400_000
TRACKED_TEMPLATE = (
    "tags.tier = 'tracked' and tags.type = 'baseline' and tags.round = '{round}' and attributes.status = 'FINISHED'"
    " and tags.branch = '{branch}' and tags.base_commit = '{commit}'"
)
# detached training snapshots recorded HEAD as the branch
BACKBONES = TRACKED_TEMPLATE.format(round="R1", branch="HEAD", commit=R1_BACKBONE_COMMIT)
PRETRAINING = TRACKED_TEMPLATE.format(round="R1", branch=f"exp/{EXPERIMENT.slug}", commit=R1_PRETRAIN_COMMIT)
VALIDATION = EXPERIMENT.data_dir / "interim" / "validation-20261229"
PILOT_RUN = "0e0b096cf1524a028905c8c2d1085f45"
BIN_SIZE = 500
GRADIENT_INTERVAL = 10
MIN_DOCUMENTS = 100
LOSS_TAIL_STEPS = 20
WARMUP = 2_000_000_000
DECAY_START = 153_195_300_000
COMPARISONS = (
    ("C1", "six-pass", "pilot"),
    ("C2", "six-pass", "four-pass"),
    ("C3", "pilot-length", "pilot"),
    ("", "four-pass", "pilot"),
    ("", "six-pass", "pilot-length"),
    ("", "four-pass", "pilot-length"),
)

# ===============================
# Helper functions
# ===============================


def save_table(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    """Put readable model names before the original identifiers in a results table."""
    labelled = []
    for row in rows:
        # recover both models for tables with implicit comparisons
        left, right = row.get("variant"), row.get("reference")
        if path.name == "suk-transfer-f1-by-dataset.csv":
            left, right = "six-pass-suk", "pilot-suk"
        elif path.name == "train-backbone-calibration-margin-by-comparison.csv":
            left, right = CALIBRATED, CALIBRATION_REFERENCE

        # keep the run identifiers for joins and the evaluation language for readers
        labels = {}
        if left:
            labels["model"] = MODEL_LABELS[str(left).removesuffix("-suk")]
            if right:
                labels["reference_model"] = MODEL_LABELS[str(right).removesuffix("-suk")]
            if str(left).endswith("-suk"):
                labels["fine_tuning_language"] = "Slovene"
            elif path.name.startswith("train-backbone"):
                labels["fine_tuning_language"] = "English"
        labelled.append({**labels, **{k: v for k, v in row.items() if k not in labels}})
    write_table(labelled, path)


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


def scored_runs(
    pooled: list[str], floor: float, *, calibration: bool, entries: list[str] | None = None, slovene: bool = False
) -> dict[str, list[dict[str, Any]]]:
    """Pick each run's threshold on validation and score its test documents at it.

    Args:
        pooled: The datasets pooled for the pick and the comparison.
        floor: The prediction floor the runs saved their spans down to.
        calibration: Select scratch runs for the margin instead of tracked runs.
        entries: All test datasets to score; defaults to `pooled`.
        slovene: Use only the registered R2 runs and seed set.

    Returns:
        Runs grouped by checkpoint and sorted by seed.

    Raises:
        ValueError: If any checkpoint lacks the planned seed set.
    """
    from mlflow import MlflowClient
    from slm4ie.utils.mlflow import resolve_tracking_uri

    # separate the calibration pair from the tracked comparison
    query = CALIBRATION_RUNS if calibration else BACKBONES
    variants = (CALIBRATED, CALIBRATION_REFERENCE) if calibration else VARIANTS
    if slovene:
        query = TRACKED_TEMPLATE.format(round="R2", branch="HEAD", commit=R2_COMMIT)
        variants = R2_VARIANTS
    found = find_runs(EXPERIMENT.mlflow_experiment, query)
    scored_entries = entries or pooled
    val_gold = {dataset: load_split(f"ner/{dataset}", "val") for dataset in pooled}
    test_gold = {dataset: load_split(f"ner/{dataset}", "test") for dataset in scored_entries}
    grid = threshold_grid(floor)
    client = None if calibration else MlflowClient(resolve_tracking_uri(None))

    # pick each run's threshold on validation, then score test at it
    groups: dict[str, list[dict[str, Any]]] = {name: [] for name in variants}
    for run in found:
        variant = run.data.tags["variant"]
        if variant not in groups:
            continue
        folder = predictions_dir(run.info.run_id, EXPERIMENT.data_dir)
        threshold, val_f1 = pick_threshold(folder, val_gold, pooled, grid)
        train_loss_last20 = train_loss_final = train_loss_max_after_warmup = None
        if client is not None:
            history = sorted(client.get_metric_history(run.info.run_id, "train_loss"), key=lambda p: p.step)
            if history:
                train_loss_last20 = mean(p.value for p in history[-LOSS_TAIL_STEPS:])
                train_loss_final = history[-1].value
                if slovene:
                    after_warmup = [p.value for p in history if p.step > R2_WARMUP_LOG_STEP]
                    train_loss_max_after_warmup = max(after_warmup) if after_warmup else None
        groups[variant].append(
            {
                "run_id": run.info.run_id,
                "seed": int(run.data.tags["seed"]),
                "threshold": threshold,
                "val_f1": val_f1,
                "scores": score_predictions(folder, test_gold, "test", threshold),
                "fixed": None if calibration else score_predictions(folder, test_gold, "test", 0.5),
                "train_loss_last20": train_loss_last20,
                "train_loss_final": train_loss_final,
                "train_loss_max_after_warmup": train_loss_max_after_warmup,
            }
        )

    # repeated launches must not give a seed extra weight
    expected = load_yaml(EXPERIMENT.config_path)["seeds"]["r2" if slovene else "default"]
    for variant, runs in groups.items():
        runs.sort(key=lambda run: run["seed"])
        if [run["seed"] for run in runs] != expected:
            raise ValueError(f"expected seeds {expected} for {variant}, got {[r['seed'] for r in runs]}")
    return groups


def margin_tables(groups: dict[str, list[dict[str, Any]]], pooled: list[str]) -> float:
    """Write the calibration runs' scores and the margin their paired interval sets.

    Args:
        groups: The calibration runs per checkpoint, from `scored_runs`.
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


def backbone_tables(pooled: list[str], entries: list[str], floor: float) -> list[dict[str, Any]]:
    """Score the first round's test sets and return the comparison readings."""
    # keep the margin frozen at its pretraining value
    with (TABLES / "train-backbone-calibration-margin-by-comparison.csv").open() as source:
        margin = float(next(csv.DictReader(source))["margin"])
    groups = scored_runs(pooled, floor, calibration=False, entries=entries)
    rows = []
    summary = {}
    summary_keys = (
        "validation_f1",
        "test_f1",
        "relaxed_f1",
        "partial_f1",
        "fixed_f1",
        "precision",
        "recall",
        *(f"{name}_f1" for name in entries),
        "all4_f1",
        "train_loss_last20",
    )
    for variant, runs in groups.items():
        seeds = []
        for run in runs:
            pooled_strict = pooled_counts(run["scores"], pooled)
            seeds.append(
                {
                    "variant": variant,
                    "seed": run["seed"],
                    "threshold": run["threshold"],
                    "validation_f1": 100 * run["val_f1"],
                    "test_f1": 100 * pooled_strict.f1,
                    "relaxed_f1": 100 * pooled_counts(run["scores"], pooled, "relaxed").f1,
                    "partial_f1": 100 * pooled_counts(run["scores"], pooled, "partial").f1,
                    "fixed_f1": 100 * pooled_counts(run["fixed"], pooled).f1,
                    "precision": 100 * pooled_strict.precision,
                    "recall": 100 * pooled_strict.recall,
                    **{f"{name}_f1": 100 * pooled_counts(run["scores"], [name]).f1 for name in entries},
                    "all4_f1": 100 * pooled_counts(run["scores"], entries).f1,
                    "train_loss_last20": run["train_loss_last20"],
                    "train_loss_final": run["train_loss_final"],
                    "run_id": run["run_id"],
                }
            )
        rows.extend(seeds)
        summary[variant] = {key: mean(row[key] for row in seeds) for key in summary_keys}
    save_table(rows, TABLES / "train-backbone-f1-by-run.csv")

    # compare the same test documents, resampling each model's seeds independently
    readings = []
    prefixes = {"four-pass": "vs_four", "pilot-length": "vs_pilot_length", "pilot": "vs_pilot"}
    for clause, variant, reference in COMPARISONS:
        interval = seeded_paired_difference_interval(
            [strict_counts(run["scores"], pooled) for run in groups[variant]],
            [strict_counts(run["scores"], pooled) for run in groups[reference]],
        )
        low, high = 100 * interval.low, 100 * interval.high
        prefix = prefixes[reference]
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
    for variant, reference, prefix in (
        ("six-pass", "pilot-length", "fixed_vs_pilot_length"),
        ("four-pass", "pilot-length", "fixed_vs_pilot_length"),
        ("pilot-length", "pilot", "fixed_vs_pilot"),
    ):
        interval = seeded_paired_difference_interval(
            [strict_counts(run["fixed"], pooled) for run in groups[variant]],
            [strict_counts(run["fixed"], pooled) for run in groups[reference]],
        )
        summary[variant].update(
            {
                prefix: 100 * interval.estimate,
                f"{prefix}_low": 100 * interval.low,
                f"{prefix}_high": 100 * interval.high,
            }
        )
    keys = [
        *summary_keys,
        "vs_pilot",
        "vs_pilot_low",
        "vs_pilot_high",
        "vs_four",
        "vs_four_low",
        "vs_four_high",
        "vs_pilot_length",
        "vs_pilot_length_low",
        "vs_pilot_length_high",
        "fixed_vs_pilot",
        "fixed_vs_pilot_low",
        "fixed_vs_pilot_high",
        "fixed_vs_pilot_length",
        "fixed_vs_pilot_length_low",
        "fixed_vs_pilot_length_high",
    ]
    save_table(
        [{"variant": v, **{k: summary[v].get(k) for k in keys}, "margin": margin} for v in reversed(VARIANTS)],
        TABLES / "train-backbone-f1-by-variant.csv",
    )

    # check test text against both splits used to select thresholds
    tuning = {normalised_hash(e["text"]) for name in pooled for e in load_split(f"ner/{name}", "val")}
    test = [e for name in pooled for e in load_split(f"ner/{name}", "test")]
    shared = sum(normalised_hash(e["text"]) in tuning for e in test)
    sources = find_runs(EXPERIMENT.mlflow_experiment, BACKBONES) + find_runs(EXPERIMENT.mlflow_experiment, PRETRAINING)
    tiers = Counter(run.data.tags["tier"] for run in sources)
    save_table(
        [
            dict(check="rows shared between splits", count=shared, expected=0, note="Pooled test versus validation"),
            dict(check="fewest rows per cell", count=len(test), expected=None, note="Pooled test"),
            dict(
                check="fewest seeds per configuration", count=min(map(len, groups.values())), expected=5, note="GLiNER"
            ),
            dict(check="tracked runs", count=tiers["tracked"], expected=23, note="GLiNER and pretraining"),
            dict(
                check="scratch runs",
                count=tiers["scratch"],
                expected=0,
                note="Results pass reads tracked runs only; 10 calibration scratch runs set D6",
            ),
        ],
        TABLES / "audit-count-by-check.csv",
    )
    return readings


def comparison_runs(groups: dict, clause: str, variant: str, reference: str) -> tuple[list, list]:
    """Split the sorted pilot seeds only for the no-effect comparison."""
    if clause == "C8":
        return groups[variant][5:], groups[reference][:5]
    return groups[variant], groups[reference]


def matched_seed_interval(left: list[dict[str, Counts]], right: list[dict[str, Counts]]) -> tuple[float, float]:
    """Check R2 with matched seed draws in addition to the shared document draws."""
    # each document contributes twice its matches and the sum of prediction and gold counts
    ids = sorted(left[0])
    if len(left) != len(right) or any(set(run) != set(ids) for run in left + right):
        raise ValueError("Seed pairing requires aligned runs and documents")
    matrix = np.array(
        [[(2 * run[key].true_positives, run[key].predicted + run[key].gold) for run in left + right] for key in ids],
        dtype=float,
    )

    # the same seed index draws both sides, including the two sorted halves of the control
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=N_RESAMPLES)
    numerators, denominators = (weights @ matrix[:, :, i] for i in (0, 1))
    f1 = np.divide(numerators, denominators, out=np.zeros_like(numerators), where=denominators > 0)
    differences = f1[:, : len(left)] - f1[:, len(left) :]
    indices = rng.integers(len(left), size=differences.shape)
    means = np.take_along_axis(differences, indices, axis=1).mean(axis=1)
    low, high = np.percentile(100 * means, [2.5, 97.5])
    return float(low), float(high)


def slovene_comparisons(groups: dict, pooled: list[str], excluded: set[str]) -> list[dict[str, Any]]:
    """Compare mean R2 F1 on shared documents, resampling each system's seeds as in R1."""
    rows = []
    for clause, variant, reference in R2_PAIRS:
        left, right = comparison_runs(groups, clause, variant, reference)
        counts = [
            [
                {key: value for key, value in strict_counts(run["scores"], pooled).items() if key not in excluded}
                for run in runs
            ]
            for runs in (left, right)
        ]
        interval = seeded_paired_difference_interval(counts[0], counts[1])
        matched_low, matched_high = matched_seed_interval(counts[0], counts[1])
        # Holm's first step tests the strongest of four directional comparisons at 0.05/4.
        simultaneous = None
        if clause != "C8" and not excluded:
            simultaneous = seeded_paired_difference_interval(counts[0], counts[1], confidence=1 - 0.05 / 4)
        low, high = 100 * interval.low, 100 * interval.high
        rows.append(
            dict(
                clause=clause,
                variant=variant,
                reference=reference,
                documents=len(counts[0][0]),
                seeds=len(left),
                variant_f1=mean(100 * sum(c.values(), Counts()).f1 for c in counts[0]),
                reference_f1=mean(100 * sum(c.values(), Counts()).f1 for c in counts[1]),
                difference=100 * interval.estimate,
                ci_low=low,
                ci_high=high,
                bonferroni_low=100 * simultaneous.low if simultaneous else None,
                bonferroni_high=100 * simultaneous.high if simultaneous else None,
                matched_seed_low=matched_low,
                matched_seed_high=matched_high,
                margin=R2_MARGIN,
                outcome=comparison_outcome(low, high, R2_MARGIN),
            )
        )
    return rows


def label_errors(gold: list[dict], spans: list[dict], threshold: float) -> Counter:
    """Classify each distinct gold entity by the predicted label at its exact boundaries."""
    predicted = defaultdict(set)
    for span in spans:
        if span["score"] > threshold:
            predicted[span["start"], span["end"]].add(span["label"])
    errors = Counter()
    for start, end, label in {(s["start"], s["end"], s["label"]) for s in gold}:
        matches = predicted[start, end]
        category = label if label in matches else "+".join(sorted(matches)) or "unmatched"
        errors[label, category] += 1
    return errors


def slavicner_errors() -> None:
    """Diagnose the R2 location and organization gaps without changing any predictions."""
    examples = load_split("ner/slavicner", "test")
    totals: dict[str, Counter] = defaultdict(Counter)
    with (TABLES / "suk-f1-by-run.csv").open() as source:
        runs = list(csv.DictReader(source))
    for row in runs:
        folder = predictions_dir(row["run_id"], EXPERIMENT.data_dir)
        with gzip.open(folder / "test-slavicner.jsonl.gz", "rt", encoding="utf-8") as lines:
            predictions = {item["id"]: item["spans"] for item in map(json.loads, lines)}
        for example in examples:
            totals[row["variant"]].update(
                label_errors(example["spans"], predictions[example["id"]], float(row["threshold"]))
            )

    # each gold span contributes once per seed
    rows = []
    for variant, counts in totals.items():
        for label in ("LOC", "ORG"):
            total = sum(value for (tag, _), value in counts.items() if tag == label)
            for (tag, target), value in sorted(counts.items()):
                if tag == label:
                    rows.append(
                        dict(
                            variant=variant, gold=label, predicted=target, occurrences=value, share=100 * value / total
                        )
                    )
    save_table(rows, TABLES / "suk-slavicner-errors-by-label.csv")


def transfer_table(groups: dict, entries: list[str]) -> None:
    """Check R2 transfer outside the pooled endpoint at both threshold choices."""
    rows = []
    for entry in entries:
        for rule in ("scores", "fixed"):
            paired = [
                [strict_counts(run[rule], [entry]) for run in groups[name]] for name in ("six-pass-suk", "pilot-suk")
            ]
            interval = seeded_paired_difference_interval(paired[0], paired[1])
            six, pilot = [[100 * sum(c.values(), Counts()).f1 for c in side] for side in paired]
            rows.append(
                dict(
                    dataset=entry,
                    threshold="validation" if rule == "scores" else "0.5",
                    documents=len(paired[0][0]),
                    gold=sum(c.gold for c in paired[0][0].values()),
                    six_f1=mean(six),
                    pilot_f1=mean(pilot),
                    difference=100 * interval.estimate,
                    ci_low=100 * interval.low,
                    ci_high=100 * interval.high,
                    six_lower_seeds=sum(x < y for x, y in zip(six, pilot, strict=True)),
                )
            )
    save_table(rows, TABLES / "suk-transfer-f1-by-dataset.csv")


def entity_statistics(entries: list[str]) -> None:
    """Count documents and labeled mentions in the R2 splits read by the models."""
    rows = []
    for entry in entries:
        for split in ("train", "val", "test") if entry == "suk" else ("val", "test"):
            examples = load_split(f"ner/{entry}", split)
            rows.append(
                dict(
                    dataset=entry,
                    split=split,
                    documents=len(examples),
                    mentions=sum(len(e["spans"]) for e in examples),
                    empty_documents=sum(not e["spans"] for e in examples),
                )
            )
    save_table(rows, TABLES / "dataset-entity-recognition-statistics.csv")


def sweep_table() -> None:
    """Table the Round 2 seed-zero encoder learning-rate sweep from MLflow."""
    from mlflow import MlflowClient
    from slm4ie.utils.mlflow import resolve_tracking_uri

    client = MlflowClient(resolve_tracking_uri(None))
    found = find_runs(
        EXPERIMENT.mlflow_experiment,
        "tags.round = 'R2' and tags.type = 'tuning' and attributes.status = 'FINISHED' and tags.tier = 'scratch' "
        f"and tags.base_commit = '{R2_SWEEP_COMMIT}'",
    )
    order = {name: i for i, name in enumerate(R2_VARIANTS)}
    rows = []
    for run in found:
        variant = run.data.tags["variant"]
        if variant not in order:
            continue
        history = sorted(client.get_metric_history(run.info.run_id, "train_loss"), key=lambda p: p.step)
        rows.append(
            dict(
                variant=variant,
                tier=run.data.tags["tier"],
                lr_encoder=float(run.data.params["lr_encoder"]),
                validation_f1=100 * float(run.data.metrics["val_pooled_span_f1"]),
                picked_threshold=float(run.data.metrics["picked_threshold"]),
                train_loss_last20=mean(p.value for p in history[-LOSS_TAIL_STEPS:]) if history else None,
                train_loss_final=history[-1].value if history else None,
                base_commit=run.data.tags.get("base_commit", "")[:7],
                run_id=run.info.run_id,
            )
        )
    rows.sort(key=lambda r: (order[r["variant"]], r["lr_encoder"], r["base_commit"]))
    rates = load_yaml(EXPERIMENT.config_path)["suk"]["encoder_rates"]
    if sorted((r["variant"], r["lr_encoder"]) for r in rows) != sorted((v, rate) for v in order for rate in rates):
        raise ValueError("Missing or repeated checkpoint and rate in the original sweep")
    save_table(rows, TABLES / "suk-sweep-f1-by-rate.csv")


def slovene_tables(*, sensitivity: bool) -> None:
    """Score SUK-only runs in R2, preserving the R1 calibration."""
    config = load_yaml(EXPERIMENT.config_path)
    pooled = [entry.split("/")[1] for entry in config["evaluation"]["pooled"]]
    entries = [entry.split("/")[1] for entry in config["evaluation"]["entries"]]
    entity_statistics(entries)
    sweep_table()
    groups = scored_runs(pooled, config["prediction_floor"], calibration=False, entries=entries, slovene=True)

    # exclude a pooled document if either pretraining corpus shared a normalized window
    if sensitivity:
        excluded = set()
        with (TABLES / "test-documents-in-train-by-corpus.csv").open() as source:
            totals = list(csv.DictReader(source))
        documents = strict_counts(groups["pilot-suk"][0]["scores"], pooled)
        pooled_entries = set(config["evaluation"]["pooled"])
        for corpus in ("pilot", "new"):
            ids = set(json.loads((EXPERIMENT.data_dir / "interim" / f"overlap-{corpus}.json").read_text()))
            expected_total = sum(int(r["with_shared_text"]) for r in totals if r["corpus"] == corpus)
            pooled_ids = ids & documents.keys()
            expected_pooled = sum(
                int(r["with_shared_text"]) for r in totals if r["corpus"] == corpus and r["entry"] in pooled_entries
            )
            if len(ids) != expected_total or len(pooled_ids) != expected_pooled:
                raise ValueError(f"Unmatched overlap documents for {corpus}")
            excluded.update(pooled_ids)
        save_table(slovene_comparisons(groups, pooled, excluded), TABLES / "suk-unshared-f1-by-comparison.csv")

    # preserve each run's selected threshold, loss stability, and contributing test sets
    runs, summary, labels = [], [], []
    transfer_table(groups, entries)
    for variant, seeds in groups.items():
        metrics = []
        for run in seeds:
            scores = run["scores"]
            counts = pooled_counts(scores, pooled)
            metrics.append(
                dict(
                    validation_f1=100 * run["val_f1"],
                    test_f1=100 * counts.f1,
                    relaxed_f1=100 * pooled_counts(scores, pooled, "relaxed").f1,
                    partial_f1=100 * pooled_counts(scores, pooled, "partial").f1,
                    precision=100 * counts.precision,
                    recall=100 * counts.recall,
                    fixed_f1=100 * pooled_counts(run["fixed"], pooled).f1,
                    slavicner_fixed_f1=100 * pooled_counts(run["fixed"], ["slavicner"]).f1,
                    **{f"{entry}_f1": 100 * pooled_counts(scores, [entry]).f1 for entry in entries},
                )
            )
            runs.append(
                dict(
                    variant=variant,
                    seed=run["seed"],
                    threshold=run["threshold"],
                    **metrics[-1],
                    train_loss_last20=run["train_loss_last20"],
                    train_loss_final=run["train_loss_final"],
                    train_loss_max_after_warmup=run["train_loss_max_after_warmup"],
                    run_id=run["run_id"],
                )
            )
        summary.append(
            dict(
                variant=variant,
                seeds=len(seeds),
                **{k: mean(m[k] for m in metrics) for k in metrics[0]},
                test_f1_sd=stdev(m["test_f1"] for m in metrics),
            )
        )

        # pool exact span counts within label before averaging across seeds
        for dataset, subset in (("pooled", pooled), ("slavicner", ["slavicner"])):
            tags = {tag for entry in subset for doc in seeds[0]["scores"][entry].values() for tag in doc.by_label}
            for label in sorted(tags):
                per_seed = [
                    sum(
                        (
                            doc.by_label.get(label, Counts())
                            for entry in subset
                            for doc in run["scores"][entry].values()
                        ),
                        Counts(),
                    )
                    for run in seeds
                ]
                labels.append(
                    dict(
                        dataset=dataset,
                        variant=variant,
                        label=label,
                        gold=per_seed[0].gold,
                        test_f1=mean(100 * c.f1 for c in per_seed),
                        precision=mean(100 * c.precision for c in per_seed),
                        recall=mean(100 * c.recall for c in per_seed),
                    )
                )
    save_table(runs, TABLES / "suk-f1-by-run.csv")
    slavicner_errors()
    save_table(summary, TABLES / "suk-f1-by-variant.csv")
    save_table(labels, TABLES / "suk-f1-by-label.csv")
    comparisons = slovene_comparisons(groups, pooled, set())
    save_table(comparisons, TABLES / "suk-f1-by-comparison.csv")

    # replace only this round's readings and audit checks
    r2_clauses = {row[0] for row in R2_PAIRS}
    with (TABLES / "clause-readings.csv").open() as source:
        previous = [r for r in csv.DictReader(source) if r["clause"] not in r2_clauses]
    readings = [
        dict(
            clause=r["clause"],
            qualifier="pilot-suk-seeds-6-10" if r["clause"] == "C8" else r["variant"],
            value=r["difference"],
            ci_low=r["ci_low"],
            ci_high=r["ci_high"],
            bar=None,
            margin=R2_MARGIN,
            outcome=r["outcome"],
        )
        for r in comparisons
    ]
    save_table(previous + readings, TABLES / "clause-readings.csv")
    with (TABLES / "audit-count-by-check.csv").open() as source:
        audit = [r for r in csv.DictReader(source) if not r["note"].startswith("R2 ")]
    train = {normalised_hash(e["text"]) for e in load_split("ner/suk", "train")}
    for split in ("val", "test"):
        texts = [normalised_hash(e["text"]) for entry in pooled for e in load_split(f"ner/{entry}", split)]
        audit.append(
            dict(
                check="rows shared between splits",
                count=sum(t in train for t in texts),
                expected=0,
                note=f"R2 SUK train versus {len(texts)} pooled {split} documents",
            )
        )
    audit.append(dict(check="tracked runs", count=len(runs), expected=40, note="R2 Slovene training"))
    audit.append(
        dict(
            check="fewest seeds per configuration",
            count=min(map(len, groups.values())),
            expected=10,
            note="R2 per checkpoint before splitting the pilot control",
        )
    )
    save_table(audit, TABLES / "audit-count-by-check.csv")


def _document_loss_totals(rows: list[dict[str, str]]) -> dict[str, list[float]]:
    """Aggregate masked-token counts and summed cross-entropy per document."""
    totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for row in rows:
        pair = totals[row["document"]]
        pair[0] += int(row["masked_tokens"])
        pair[1] += float(row["loss_sum"])
    return totals


def document_loss(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Resample documents within a source using the validation scorer's seed and masking counts."""
    totals = _document_loss_totals(rows)
    counts, sums = np.array([totals[key] for key in sorted(totals)]).T

    # match the exported scorer, weighting each draw by its masked tokens
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(counts), size=(BOOTSTRAP_RESAMPLES, len(counts)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return dict(
        documents=len(counts),
        loss=sums.sum() / counts.sum(),
        ci_low=np.percentile(means, 2.5),
        ci_high=np.percentile(means, 97.5),
    )


def export_samples(variant: str, folder: Path = VALIDATION) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Load the summary and per-sample validation losses of one exported checkpoint."""
    with (folder / f"bootstrap-final-loss-{variant}.csv").open() as source:
        overall = next(csv.DictReader(source))
    with (folder / f"validation-sample-loss-{variant}.csv").open() as source:
        samples = list(csv.DictReader(source))
    if len(samples) != int(overall["samples"]) or sum(int(s["masked_tokens"]) for s in samples) != int(
        overall["masked_tokens"]
    ):
        raise ValueError(f"Incomplete validation sample table for {variant}")
    return overall, samples


def paired_loss_difference(
    samples_a: list[dict[str, str]], samples_b: list[dict[str, str]]
) -> tuple[float, float, float]:
    """Bootstrap the paired document-level loss difference of checkpoint A minus checkpoint B."""
    totals = [_document_loss_totals(samples) for samples in (samples_a, samples_b)]
    if totals[0].keys() != totals[1].keys():
        raise ValueError("Paired validation requires identical document sets")
    docs = sorted(totals[0])
    counts_a, sums_a = np.array([totals[0][d] for d in docs]).T
    counts_b, sums_b = np.array([totals[1][d] for d in docs]).T
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(docs), size=(BOOTSTRAP_RESAMPLES, len(docs)))
    diffs = sums_a[draws].sum(axis=1) / counts_a[draws].sum(axis=1) - sums_b[draws].sum(axis=1) / counts_b[draws].sum(
        axis=1
    )
    estimate = sums_a.sum() / counts_a.sum() - sums_b.sum() / counts_b.sum()
    return float(estimate), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def validation_split_table() -> None:
    """Compare the same exports under both document mixes with paired document intervals."""
    with (TABLES / "pilot-validation-documents-in-rebuilt-train-by-source.csv").open() as source:
        audit = list(csv.DictReader(source))
    if not audit or any(int(r["in_rebuilt_train"]) for r in audit):
        raise ValueError("Check original validation documents against rebuilt training before scoring")

    # check alignment before comparing the same masked targets
    rows = []
    original = EXPERIMENT.data_dir / "interim" / "validation-old-20261230"
    for split, folder in (("original", original), ("rebuilt", VALIDATION)):
        samples = {}
        alignment = None
        for variant in VARIANTS:
            overall, items = export_samples(variant, folder)
            keys = [(s["sample"], s["document"], s["masked_tokens"]) for s in items]
            if alignment is not None and keys != alignment:
                raise ValueError(f"Unpaired samples for {variant} on {split}")
            alignment = keys
            samples[variant] = items
            documents = len({s["document"] for s in items})
            if split == "original" and documents != sum(int(r["validation_documents"]) for r in audit):
                raise ValueError("Original validation document count differs from the split audit")
            row: dict[str, Any] = dict(
                split=split,
                variant=variant,
                documents=documents,
                **{k: float(overall[k]) for k in ("loss", "ci_low", "ci_high")},
            )
            for name, reference in (("pilot", "pilot"), ("four", "four-pass"), ("short", "pilot-length")):
                delta = (
                    paired_loss_difference(items, samples[reference])
                    if reference in samples and variant != reference
                    else (None, None, None)
                )
                for suffix, value in zip(("", "_low", "_high"), delta, strict=True):
                    row[f"vs_{name}{suffix}"] = value
            rows.append(row)
    save_table(rows, TABLES / "validation-loss-by-split.csv")


def export_rows(variant: str, tokens: float, run_id: str) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Collect pooled and eligible source intervals for one exported checkpoint."""
    overall, samples = export_samples(variant)

    # keep every document in the pooled value, even for small sources
    base = dict(variant=variant, measurement="export", tokens_b=tokens / 1e9, run_id=run_id)
    rows = [
        dict(
            **base,
            source="all",
            documents=len({s["document"] for s in samples}),
            **{k: float(overall[k]) for k in ("loss", "ci_low", "ci_high")},
            masked_accuracy=None,
            vs_pilot=None,
            vs_pilot_low=None,
            vs_pilot_high=None,
            vs_four=None,
            vs_four_low=None,
            vs_four_high=None,
        )
    ]
    grouped = defaultdict(list)
    for sample in samples:
        grouped[sample["source"]].append(sample)
    for name, group in sorted(grouped.items()):
        if len({s["document"] for s in group}) >= MIN_DOCUMENTS:
            rows.append(dict(**base, source=name, **document_loss(group)))
    return rows, samples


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
                loss_spike=int(max(losses) - mean(losses) > LOSS_SPIKE_DELTA) if complete else None,
                norm_spike=int(max(norms) > NORM_SPIKE_RATIO * mean(norms)) if observed else None,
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
    pilot_rows, pilot_samples = export_rows("pilot", PILOT_TOKENS, PILOT_RUN)
    exports = list(pilot_rows)
    samples_by_variant = {"pilot": pilot_samples}
    curve = []
    decay_curves = []
    metric_keys = (
        "time/token",
        "loss/train/total",
        "gradient_norms/l2_norm",
        "metrics/eval/LanguageCrossEntropy",
        "metrics/eval/MaskedAccuracy",
        "throughput/tokens_per_sec",
    )
    for run in sorted(runs, key=lambda r: VARIANTS.index(r.data.tags["variant"])):
        variant, run_id = run.data.tags["variant"], run.info.run_id
        histories = {}
        repeated = {}
        for key in metric_keys:
            points = client.get_metric_history(run_id, key)
            histories[key] = {p.step: p.value for p in sorted(points, key=lambda p: p.timestamp)}
            repeated[key] = len(points) - len(histories[key])
        tokens = histories["time/token"]
        gradients = histories["gradient_norms/l2_norm"]
        windows = training_bins(variant, run_id, tokens, histories["loss/train/total"], gradients)
        bins.extend(windows)
        after = [norm for step, norm in gradients.items() if tokens.get(step, 0) >= WARMUP]
        throughputs = [
            val for step, val in histories["throughput/tokens_per_sec"].items() if tokens.get(step, 0) >= WARMUP
        ]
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
                loss_spikes_after_warmup=sum(
                    w["loss_spike"] for w in windows if w["after_warmup"] == 1 and w["loss_spike"] is not None
                ),
                loss_spikes_warmup=sum(
                    w["loss_spike"] for w in windows if w["after_warmup"] == 0 and w["loss_spike"] is not None
                ),
                norm_spikes=sum(
                    w["norm_spike"] for w in windows if w["after_warmup"] == 1 and w["norm_spike"] is not None
                ),
                norm_min=min(after),
                norm_max=max(after),
                throughput_tokens_per_s=mean(throughputs) if throughputs else None,
                run_id=run_id,
            )
        )
        variant_rows, variant_samples = export_rows(variant, tokens[max(tokens)], run_id)
        exports.extend(variant_rows)
        samples_by_variant[variant] = variant_samples
        eval_loss = histories["metrics/eval/LanguageCrossEntropy"]
        eval_acc = histories["metrics/eval/MaskedAccuracy"]
        if variant == "six-pass":
            for i, value in sorted(eval_loss.items()):
                row = dict(
                    variant=variant,
                    measurement="training" if tokens[i] <= DECAY_START else "training-decay",
                    tokens_b=tokens[i] / 1e9,
                    run_id=run_id,
                    source="all",
                    documents=None,
                    loss=value,
                    ci_low=None,
                    ci_high=None,
                    masked_accuracy=eval_acc.get(i),
                    vs_pilot=None,
                    vs_pilot_low=None,
                    vs_pilot_high=None,
                    vs_four=None,
                    vs_four_low=None,
                    vs_four_high=None,
                )
                if WARMUP <= tokens[i] <= DECAY_START:
                    curve.append(row)
                elif tokens[i] > DECAY_START:
                    decay_curves.append(row)
        else:
            for i, value in sorted(eval_loss.items()):
                decay_curves.append(
                    dict(
                        variant=variant,
                        measurement="training-decay",
                        tokens_b=tokens[i] / 1e9,
                        run_id=run_id,
                        source="all",
                        documents=None,
                        loss=value,
                        ci_low=None,
                        ci_high=None,
                        masked_accuracy=eval_acc.get(i),
                        vs_pilot=None,
                        vs_pilot_low=None,
                        vs_pilot_high=None,
                        vs_four=None,
                        vs_four_low=None,
                        vs_four_high=None,
                    )
                )

    # pair export checkpoints on the exact same validation documents and masks
    pooled_exports = [row for row in exports if row["source"] == "all"]
    for row in pooled_exports:
        variant = row["variant"]
        if variant != "pilot":
            est, lo, hi = paired_loss_difference(samples_by_variant[variant], samples_by_variant["pilot"])
            row.update(vs_pilot=est, vs_pilot_low=lo, vs_pilot_high=hi)
        if variant == "six-pass":
            est, lo, hi = paired_loss_difference(samples_by_variant["six-pass"], samples_by_variant["four-pass"])
            row.update(vs_four=est, vs_four_low=lo, vs_four_high=hi)
    save_table(bins, TABLES / "training-dynamics-by-tokens.csv")
    save_table(stability, TABLES / "training-stability-by-variant.csv")
    save_table(pooled_exports + curve + decay_curves, TABLES / "validation-loss-by-tokens.csv")
    save_table([row for row in exports if row["source"] != "all"], TABLES / "validation-loss-by-source.csv")


# ===============================
# Prompt order and label inventory
# ===============================


def prompt_confusion(gold: list[dict], predicted: list[dict]) -> Counter:
    """Match exact boundaries once, preferring correct labels before counting flips."""
    locations = defaultdict(set)
    for span in gold:
        locations[span["start"], span["end"]].add(span["label"])
    guesses = defaultdict(set)
    for span in predicted:
        guesses[span["start"], span["end"]].add(span["label"])

    cells = Counter()
    for key in locations.keys() | guesses.keys():
        actual, output = locations[key], guesses[key]
        for tag in actual & output:
            cells[tag, tag] += 1
        missing, extra = actual - output, output - actual
        if missing and extra and (len(missing) > 1 or len(extra) > 1):
            raise ValueError(f"Ambiguous label pairing at {key}")
        if missing and extra:
            cells[missing.pop(), extra.pop()] += 1
        cells.update((tag, "unmatched") for tag in missing)
        cells.update(("unmatched", tag) for tag in extra)
    return cells


def error_counts(cells: Counter, label: str) -> tuple[int, int]:
    """Return wrong exact-boundary labels and the full gold denominator."""
    total = sum(value for (tag, _), value in cells.items() if tag == label)
    return total - cells[label, label] - cells[label, "unmatched"], total


def collapsed(cells: Counter) -> bool:
    """Require a strict majority of wrong exact-boundary labels for both types."""
    return all(2 * wrong > total for wrong, total in (error_counts(cells, tag) for tag in ("LOC", "ORG")))


def prompt_predictions(folder: Path, dataset: str, ids: set[str]) -> dict[str, list]:
    """Reject missing, duplicated or unexpected documents before pairing."""
    with gzip.open(folder / f"test-{dataset}.jsonl.gz", "rt", encoding="utf-8") as lines:
        rows = list(map(json.loads, lines))
    spans = {r["id"]: r["spans"] for r in rows}
    if set(spans) != ids or len(rows) != len(ids):
        raise ValueError(f"Document mismatch in {folder}, {dataset}")
    return spans


def prompt_scores(examples: list[dict], predictions: dict, threshold: float) -> tuple:
    """Score common labels on both sides and keep document counts for paired resampling."""
    cells = Counter()
    scores = defaultdict(Counts)
    documents = []
    for doc in examples:
        gold = doc["spans"]
        predicted = [s for s in predictions[doc["id"]] if s["score"] > threshold]
        matrix = prompt_confusion(gold, predicted)
        cells.update(matrix)
        full = score_document(predicted, gold)
        for tag, count in full.by_label.items():
            scores[tag] += count
        scores["all"] += full.strict
        shared = score_document(
            [s for s in predicted if s["label"] in SHARED], [s for s in gold if s["label"] in SHARED]
        )
        scores["shared"] += shared.strict
        scores["relaxed"] += shared.relaxed
        scores["partial"] += shared.partial
        hits = shared.strict
        documents.append(
            [hits.true_positives, hits.predicted, hits.gold, *error_counts(matrix, "LOC"), *error_counts(matrix, "ORG")]
        )
    return cells, scores, np.array(documents, dtype=float)


def prompt_runs() -> dict:
    """Join every tracked prompt run to its recorded Round 2 source and seed."""
    with (TABLES / "suk-f1-by-run.csv").open() as source:
        models = {r["run_id"]: r for r in csv.DictReader(source)}
    expected = {(variant, seed, prompt) for variant in R2_VARIANTS for seed in range(1, 11) for prompt in PROMPTS}
    query = TRACKED_TEMPLATE.format(round="R3", branch="HEAD", commit=R3_COMMIT)
    runs = {}
    for run in find_runs(EXPERIMENT.mlflow_experiment, query):
        tags = run.data.tags
        model = models[tags["source_run_id"]]
        prompt = run.data.params["prediction_set"]
        key = (model["variant"], int(model["seed"]), prompt)
        if key in runs or tags["seed"] != model["seed"] or tags["variant"] != f"{model['variant']}-{prompt}":
            raise ValueError(f"Duplicate or mismatched run {run.info.run_id}")
        runs[key] = model, run.info.run_id
    if set(runs) != expected or len(models) != 40:
        raise ValueError(f"Round 3 coverage differs at {expected ^ runs.keys()}")
    return runs


def prompt_rates(counts: np.ndarray) -> np.ndarray:
    """Return shared F1 and recall, then wrong-label percentages for locations and organizations."""
    hits, predicted, gold, loc, locations, org, organizations = np.moveaxis(counts, -1, 0)
    pairs = ((2 * hits, predicted + gold), (hits, gold), (loc, locations), (org, organizations))
    ratios = [np.divide(num, denom, out=np.zeros_like(num, dtype=float), where=denom > 0) for num, denom in pairs]
    return 100 * np.stack(ratios, axis=-1)


def spread(values: list[float], name: str) -> dict:
    """Summarize variation among the fine-tuning seeds in one condition."""
    return {
        name: mean(values),
        **{
            f"{name}_{label}": value
            for label, value in zip(
                ("min", "q1", "median", "q3", "max"), np.percentile(values, [0, 25, 50, 75, 100]), strict=True
            )
        },
    }


def prompt_tables() -> None:
    """Check original prompts, then score each factorial cell at all three thresholds."""
    runs = prompt_runs()
    config = load_yaml(EXPERIMENT.config_path)
    conditions, labels, errors, seeds, contrasts = [], [], [], [], []
    matched = 0
    for dataset in ("slavicner", "ssj500k", "suk"):
        examples = load_split(f"ner/{dataset}", "test")
        ids = {e["id"] for e in examples}
        original = "slavicner-prompt" if dataset == "slavicner" else "suk-prompt"
        target_labels = config["repredictions"][original]["prompt_labels"][f"ner/{dataset}"]
        groups = defaultdict(list)
        for (variant, seed, prompt), (model, run_id) in sorted(runs.items()):
            predicted = prompt_predictions(predictions_dir(run_id, EXPERIMENT.data_dir), dataset, ids)
            if prompt == original:
                old = prompt_predictions(predictions_dir(model["run_id"], EXPERIMENT.data_dir), dataset, ids)
                if old != predicted:
                    raise ValueError(f"Round 2 predictions or scores changed for {run_id}, {dataset}")
                matched += len(ids)
            for rule, threshold in (
                ("validation", float(model["threshold"])),
                ("fixed", 0.5),
                ("floor", config["prediction_floor"]),
            ):
                cells, scores, documents = prompt_scores(examples, predicted, threshold)
                order, inventory = PROMPTS[prompt]
                base = dict(dataset=dataset, variant=variant, order=order, inventory=inventory, threshold_rule=rule)
                metrics: dict[str, float] = dict(zip(PROMPT_METRICS, prompt_rates(documents.sum(axis=0)), strict=True))
                metrics.update(
                    all_f1=100 * scores["all"].f1,
                    shared_relaxed_f1=100 * scores["relaxed"].f1,
                    shared_partial_f1=100 * scores["partial"].f1,
                )
                seeds.append(
                    dict(
                        **base,
                        seed=seed,
                        threshold=threshold,
                        **metrics,
                        collapsed=int(collapsed(cells)),
                        source_run_id=model["run_id"],
                        run_id=run_id,
                    )
                )
                groups[rule, variant, prompt].append((base, cells, scores, documents, metrics))

        # pool confusion counts and preserve each seed's scores
        for (rule, variant, prompt), group in groups.items():
            base = group[0][0]
            matrix = sum((item[1] for item in group), Counter())
            summary = dict(
                **base, seeds=len(group), documents=len(ids), collapsed_seeds=sum(collapsed(item[1]) for item in group)
            )
            for metric in group[0][4]:
                summary.update(spread([item[4][metric] for item in group], metric))
            conditions.append(summary)
            for tag in target_labels:
                values = [item[2][tag] for item in group]
                labels.append(
                    dict(
                        **base,
                        label=tag,
                        gold=values[0].gold,
                        **spread([100 * v.f1 for v in values], "f1"),
                        **spread([100 * v.recall for v in values], "recall"),
                    )
                )
            outputs = config["repredictions"][prompt]["prompt_labels"][f"ner/{dataset}"]
            for actual in [*target_labels, "unmatched"]:
                total = sum(matrix[actual, guess] for guess in [*outputs, "unmatched"])
                for guess in [*outputs, "unmatched"]:
                    count = matrix[actual, guess]
                    errors.append(
                        dict(
                            **base,
                            gold=actual,
                            predicted=guess,
                            occurrences=count,
                            total=total,
                            percent=100 * count / total if total else None,
                        )
                    )
        print(f"Scored {dataset} across {len(groups)} conditions", flush=True)
        contrasts.extend(prompt_contrasts(dataset, {key: [item[3] for item in group] for key, group in groups.items()}))

    # refresh only the round three audit
    with (TABLES / "audit-count-by-check.csv").open() as source:
        audit = [r for r in csv.DictReader(source) if not r["note"].startswith("R3 ")]
    train = {normalised_hash(e["text"]) for e in load_split("ner/suk", "train")}
    overlap = sum(normalised_hash(e["text"]) in train for e in load_split("ner/slavicner", "test"))
    audit.extend(
        [
            dict(
                check="rows shared between splits", count=overlap, expected=0, note="R3 SUK train versus SlavicNER test"
            ),
            dict(check="tracked runs", count=len(runs), expected=160, note="R3 model and prompt pairs"),
            dict(
                check="identical predictions",
                count=matched,
                expected=40 * (138 + 88 + 442),
                note="R3 documents with identical Round 2 spans and scores",
            ),
        ]
    )
    for name, rows in (
        ("f1-by-condition", conditions),
        ("f1-by-label", labels),
        ("errors-by-label", errors),
        ("by-seed", seeds),
        ("contrasts-by-condition", contrasts),
    ):
        save_table(rows, TABLES / f"prompt-order-{name}.csv")
    save_table(audit, TABLES / "audit-count-by-check.csv")


def prompt_readings() -> None:
    """Record each prompt's mean SlavicNER shared-label F1 at validation thresholds for C9."""
    path = TABLES / "clause-readings.csv"
    with path.open() as source:
        rows = [r for r in csv.DictReader(source) if r["clause"] != "C9"]
    with (TABLES / "prompt-order-f1-by-condition.csv").open() as source:
        for r in csv.DictReader(source):
            if r["dataset"] == "slavicner" and r["threshold_rule"] == "validation":
                rows.append(
                    dict(
                        clause="C9",
                        qualifier=f"SlavicNER shared F1 · {r['model']} · {r['inventory']} labels · {r['order']}",
                        value=r["shared_f1"],
                        ci_low="",
                        ci_high="",
                        bar="",
                        margin="",
                        outcome="answered",
                    )
                )
    save_table(rows, path)


def prompt_contrasts(dataset: str, groups: dict[tuple[str, str, str], list[np.ndarray]]) -> list[dict]:
    """Resample documents jointly, pairing seeds within a checkpoint and drawing independently across checkpoints."""
    sample = next(iter(groups.values()))
    n_seeds = len(sample)
    if n_seeds % 2:
        raise ValueError(f"Split-half pilot control requires an even number of seeds, got {n_seeds}")
    half = n_seeds // 2
    size, n_metrics = sample[0].shape
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(size, np.full(size, 1 / size), size=N_RESAMPLES).astype(float)
    paired = rng.integers(n_seeds, size=(N_RESAMPLES, n_seeds))
    halves = rng.integers(half, size=(2, N_RESAMPLES, half))
    independent = rng.integers(n_seeds, size=(2, N_RESAMPLES, n_seeds))
    indices = np.arange(N_RESAMPLES)[:, None]
    rows = []
    for rule in ("validation", "fixed", "floor"):
        # each resampled document contributes its counts to every seed
        points, draws = {}, {}
        for (threshold, variant, prompt), group in groups.items():
            if threshold != rule:
                continue
            matrix = np.stack(group, axis=1)
            totals = weights @ matrix.reshape(size, -1)
            points[variant, prompt] = prompt_rates(matrix.sum(axis=0))
            draws[variant, prompt] = prompt_rates(totals.reshape(N_RESAMPLES, n_seeds, n_metrics))

        comparisons = []
        for variant in R2_VARIANTS:
            for new, old in (
                ("suk-swapped", "suk-prompt"),
                ("slavicner-aligned", "suk-prompt"),
                ("slavicner-prompt", "slavicner-aligned"),
                ("slavicner-prompt", "suk-swapped"),
            ):
                comparisons.append(("prompt", variant, new, variant, old))
        for prompt in PROMPTS:
            comparisons.append(("checkpoint", "six-pass-suk", prompt, "pilot-suk", prompt))
            comparisons.append(("seeds 6–10 minus 1–5", "pilot-suk", prompt, "pilot-suk", prompt))

        for kind, variant, prompt, reference, baseline in comparisons:
            left, right = (variant, prompt), (reference, baseline)
            if left == right:
                estimate = points[left][half:].mean(axis=0) - points[right][:half].mean(axis=0)
                samples = (draws[left][indices, half + halves[0]] - draws[right][indices, halves[1]]).mean(axis=1)
            elif variant == reference:
                estimate = (points[left] - points[right]).mean(axis=0)
                samples = (draws[left] - draws[right])[indices, paired].mean(axis=1)
            else:
                estimate = points[left].mean(axis=0) - points[right].mean(axis=0)
                samples = draws[left][indices, independent[0]].mean(axis=1) - draws[right][
                    indices, independent[1]
                ].mean(axis=1)
            for i, metric in enumerate(PROMPT_METRICS):
                primary = (
                    dataset == "slavicner"
                    and rule == "validation"
                    and kind == "checkpoint"
                    and metric.endswith("_error")
                )
                tail = 0.025 / 8 if primary else 0.025
                low, high = np.quantile(samples[:, i], [tail, 1 - tail])
                rows.append(
                    dict(
                        dataset=dataset,
                        threshold_rule=rule,
                        comparison=kind,
                        variant=variant,
                        reference=reference,
                        order=PROMPTS[prompt][0],
                        inventory=PROMPTS[prompt][1],
                        reference_order=PROMPTS[baseline][0],
                        reference_inventory=PROMPTS[baseline][1],
                        metric=metric,
                        scope="primary" if primary else "exploratory",
                        difference=estimate[i],
                        confidence=100 * (1 - 2 * tail),
                        ci_low=low,
                        ci_high=high,
                    )
                )
    return rows


# ===============================
# Figures
# ===============================


def validation_figure(rows: list[dict[str, str]]) -> Any:
    """Plot logged constant-rate and decay losses separately from the 32-bit exported scores."""
    curve: list[LineRecordAttrs] = [
        {"x": float(r["tokens_b"]), "y": float(r["loss"])} for r in rows if r["measurement"] == "training"
    ]
    figure = LineChart(
        curve,
        title="Rebuilt corpus validation loss",
        xlabel="Tokens seen (billions)",
        ylabel="Cross-entropy (nats)",
        show_grid=SHOW_GRID.Y,
        figsize=FULL_WIDTH,
    )
    axis = figure.axes[0]
    axis.lines[0].set_label("Rebuilt corpus · constant learning rate")
    first_decay = True
    for variant in VARIANTS[1:]:
        decay = sorted(
            (r for r in rows if r["measurement"] == "training-decay" and r["variant"] == variant),
            key=lambda r: float(r["tokens_b"]),
        )
        if not decay:
            continue
        axis.plot(
            [float(r["tokens_b"]) for r in decay],
            [float(r["loss"]) for r in decay],
            linestyle="--",
            color=INK_MUTED,
            linewidth=1.6,
            label="Rebuilt corpus · learning rate decay" if first_decay else None,
        )
        first_decay = False
    for r in rows:
        if r["measurement"] != "export":
            continue
        pilot = r["variant"] == "pilot"
        value = float(r["loss"])
        axis.errorbar(
            [float(r["tokens_b"])],
            [value],
            yerr=[[value - float(r["ci_low"])], [float(r["ci_high"]) - value]],
            fmt="s" if pilot else "o",
            markerfacecolor="none" if pilot else MODEL_COLORS[r["variant"]],
            markeredgecolor=MODEL_COLORS[r["variant"]] if pilot else INK,
            markeredgewidth=1.5 if pilot else 0.5,
            markersize=11 if pilot else 6,
            capsize=3,
            color=MODEL_COLORS[r["variant"]],
            label=MODEL_LABELS[r["variant"]],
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
        for variant in VARIANTS[1:]:
            subset = [r for r in rows if r["variant"] == variant and r["after_warmup"] == "1" and r[key]]
            for suffix, label in (("", "mean"), ("_max", "max")):
                curves.append([{"x": float(r["tokens_b"]), "y": float(r[key + suffix])} for r in subset])
                labels.append(f"{MODEL_LABELS[variant]} · {label}")
                styles.append({"plot_line_color": MODEL_COLORS[variant], "plot_line_style": "--" if suffix else "-"})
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
    figure = Grid(
        charts,
        max_cols=2,
        title="Pretraining on the rebuilt corpus",
        figsize=FULL_WIDTH,
        show_legend=True,
        legend={"location": LEGEND_LOCATION.OUTSIDE_BOTTOM, "ncols": 2},
    )
    for row in rows:
        if row["after_warmup"] == "1" and row["norm_spike"] == "1":
            x, y = float(row["tokens_b"]), float(row["norm_max"])
            figure.axes[1].plot(x, y, "D", color=PALETTE[-1])
            figure.axes[1].annotate(
                "spike",
                xy=(x, y),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=chart_config.get("plot_text_size"),
                color=INK,
            )
    return figure


def slovene_figure() -> None:
    """Draw the R2 pooled comparisons with the pilot seed control below them."""
    with (TABLES / "suk-f1-by-comparison.csv").open() as source:
        rows = list(csv.DictReader(source))
    records: list[ForestRecordAttrs] = [
        ForestRecordAttrs(
            label=(
                f"{r['model']}\n− {r['reference_model']}"
                if r["clause"] != "C8"
                else f"{r['model']}\nSeeds 6–10 − seeds 1–5"
            ),
            estimate=float(r["difference"]),
            low=float(r["ci_low"]),
            high=float(r["ci_high"]),
            emphasis="background" if r["clause"] == "C8" else "highlight",
        )
        for r in rows
    ]
    # datachart merges partial overrides into the complete theme
    bound = cast(VLineStyleAttrs, {"plot_vline_style": LINE_STYLE.DASHED, "plot_vline_alpha": 1.0})
    save_figure(
        lambda: ForestChart(
            records,
            title="Entity recognition after Slovene fine-tuning",
            xlabel="Pooled test strict span F1 difference (points)",
            ylabel="Comparison",
            vspans={"xmin": -R2_MARGIN, "xmax": R2_MARGIN, "label": "Equivalence margin (±1 point)"},
            vlines=[
                {"x": 0.0, "label": "No difference"},
                {"x": -R2_MARGIN, "style": bound},
                {"x": R2_MARGIN, "style": bound},
            ],
            show_values=True,
            values_title="Difference [95% interval]",
            value_format="{x:.2f}",
            style=cast(ForestStyleAttrs, {"plot_forest_interval_width": 2.0}),
            xmin=-1.5,
            xmax=1.5,
            figsize=FULL_WIDTH,
            show_grid=SHOW_GRID.X,
            show_legend=True,
            legend={"location": LEGEND_LOCATION.OUTSIDE_BOTTOM},
        ),
        RECORD_DIR / "figures" / "suk-f1-by-comparison.svg",
        claim=Claim("C4", "Strict span F1", threshold=R2_MARGIN),
        width="full-width",
    )


def prompt_figure() -> None:
    """Compare order within each model and label inventory on SlavicNER."""
    with (TABLES / "prompt-order-contrasts-by-condition.csv").open() as source:
        rows = [
            r
            for r in csv.DictReader(source)
            if r["dataset"] == "slavicner"
            and r["threshold_rule"] == "validation"
            and r["comparison"] == "prompt"
            and r["metric"] == "shared_f1"
            and r["order"] != r["reference_order"]
        ]
    records: list[ForestRecordAttrs] = [
        ForestRecordAttrs(
            label=f"{r['model']} · {r['inventory']}",
            estimate=float(r["difference"]),
            low=float(r["ci_low"]),
            high=float(r["ci_high"]),
            emphasis="highlight" if r["variant"] == "six-pass-suk" else "background",
        )
        for r in rows
    ]
    save_figure(
        lambda: ForestChart(
            records,
            title="SlavicNER after Slovene fine-tuning",
            xlabel="Organization first − location first (shared-label F1 points)",
            ylabel="Pretraining model · prompt labels",
            vlines=[{"x": 0.0, "label": "No difference"}],
            show_values=True,
            values_title="Difference [95% interval]",
            value_format="{x:.2f}",
            style=cast(ForestStyleAttrs, {"plot_forest_interval_width": 2.0}),
            figsize=FULL_WIDTH,
            show_grid=SHOW_GRID.X,
            show_legend=True,
            legend={"location": LEGEND_LOCATION.OUTSIDE_BOTTOM},
        ),
        RECORD_DIR / "figures" / "prompt-order-contrasts-by-condition.svg",
        claim=Claim("C9", "Shared-label F1"),
        width="full-width",
    )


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
        save_figure(lambda build=build, rows=rows: build(rows), path, claim=claim, width="full-width")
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
        choices=[
            "data",
            "margin",
            "training",
            "results",
            "figures",
            "round2",
            "round3",
            "sensitivity",
            "old-validation",
        ],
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
    if args.step == "old-validation":
        validation_split_table()
        return
    if args.step == "round3":
        prompt_tables()
        prompt_readings()
        prompt_figure()
        return
    if args.step in ("round2", "sensitivity"):
        slovene_tables(sensitivity=args.step == "sensitivity")
        slovene_figure()
        return
    if args.step == "figures":
        figures()
        slovene_figure()
        prompt_figure()
        return
    if args.step in ("training", "results"):
        training_tables()
        figures(log=True)
        if args.step == "training":
            return
    if args.step == "results":
        config = load_yaml(EXPERIMENT.config_path)
        pooled = [entry.split("/", 1)[1] for entry in config["evaluation"]["pooled"]]
        entries = [entry.split("/", 1)[1] for entry in config["evaluation"]["entries"]]
        save_table(backbone_tables(pooled, entries, config["prediction_floor"]), TABLES / "clause-readings.csv")
        slovene_tables(sensitivity=True)
        slovene_figure()
        validation_split_table()
        prompt_tables()
        prompt_readings()
        prompt_figure()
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
