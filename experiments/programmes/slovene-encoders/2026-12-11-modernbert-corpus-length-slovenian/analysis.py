"""Tables and figures of modernbert-corpus-length-slovenian.

One step per subcommand:

- `data` tables the rebuilt corpus from its pretokenize manifest, the tokens per word of each
  source from the manifest and the curated corpus's word counts, and the training settings from
  the six-pass config; all three inputs are copied into configs/ without local paths.
- `margin` sets the comparison margin from the calibration runs (D6): it picks each scratch run
  of the pilot and of its half-length checkpoint at its best threshold on validation (D7), scores
  the pooled test documents at it, and halves the width of the two-level paired interval.

Run it with:

    uv run --group analysis python \
        experiments/programmes/slovene-encoders/2026-12-11-modernbert-corpus-length-slovenian/analysis.py data

"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import yaml

from slm4ie.evaluation.gliner_training import GlinerExperiment, load_split
from slm4ie.evaluation.scoring import seeded_paired_difference_interval
from slm4ie.utils.config import load_yaml

EXPERIMENTS = next(p for p in Path(__file__).resolve().parents if p.name == "experiments")
TOOLS = EXPERIMENTS / "tools"
sys.path.insert(0, str(TOOLS if (TOOLS / "create_assets.py").is_file() else EXPERIMENTS))

from analysis_helpers import (  # noqa: E402
    corpus_dataset_tables,
    find_runs,
    pick_threshold,
    pooled_counts,
    predictions_dir,
    score_predictions,
    strict_counts,
    threshold_grid,
    training_settings,
)
from create_assets import save_table  # noqa: E402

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


def calibration_runs(pooled: list[str], floor: float) -> dict[str, list[dict[str, Any]]]:
    """Pick each calibration run's threshold on validation and score its test documents at it.

    Args:
        pooled: The datasets pooled for the pick and the comparison.
        floor: The prediction floor the runs saved their spans down to.

    Returns:
        The runs of the pilot and of its half-length checkpoint, sorted by seed, each with its pick,
        its validation F1 at it and its test document scores.

    Raises:
        ValueError: If either checkpoint has no finished scratch run.
    """
    # find the finished scratch runs of the two checkpoints
    found = find_runs(EXPERIMENT.mlflow_experiment, CALIBRATION_RUNS)
    val_gold = {dataset: load_split(f"ner/{dataset}", "val") for dataset in pooled}
    test_gold = {dataset: load_split(f"ner/{dataset}", "test") for dataset in pooled}
    grid = threshold_grid(floor)

    # pick each run's threshold on validation, then score test at it
    groups: dict[str, list[dict[str, Any]]] = {CALIBRATED: [], CALIBRATION_REFERENCE: []}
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
            }
        )
    empty = [variant for variant, runs in groups.items() if not runs]
    if empty:
        raise ValueError(f"no finished scratch run of {empty} in {EXPERIMENT.mlflow_experiment}")
    for runs in groups.values():
        runs.sort(key=lambda run: run["seed"])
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


# ===============================
# Main function
# ===============================


def get_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "step",
        choices=["data", "margin"],
        help="data: table the corpus and the training settings; margin: set the margin from the calibration runs",
    )
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Run one step of the analysis.

    Args:
        args: The parsed arguments, naming the step.

    Raises:
        FileNotFoundError: If an input copied into configs/ is missing.
    """
    if args.step == "margin":
        config = load_yaml(EXPERIMENT.config_path)
        pooled = [entry.split("/", 1)[1] for entry in config["evaluation"]["pooled"]]
        margin = margin_tables(calibration_runs(pooled, config["prediction_floor"]), pooled)
        print(f"margin: {margin} points of strict span F1")
        return

    # check the inputs copied into configs/
    for path in (MANIFEST, WORDS, TRAIN_CONFIG):
        if not path.is_file():
            raise FileNotFoundError(f"input missing: {path}")
    manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
    words = json.loads(WORDS.read_text(encoding="utf8"))
    config = yaml.safe_load(TRAIN_CONFIG.read_text(encoding="utf8"))

    # table the corpus and the training settings
    corpus_dataset_tables(manifest, DATASET, TABLES)
    save_table(tokens_per_word(manifest, words), TABLES / "tokens-per-word-by-source.csv")
    save_table(training_settings(config, TRAINING_KEYS), TABLES / "training-value-by-setting.csv")


if __name__ == "__main__":
    main(get_args())
