"""Hand-scored fixtures for duration comparisons."""

import csv
import json
from itertools import product
from pathlib import Path

import pytest

from compare_scores import compare

# ===============================
# Test Data
# ===============================

VARIANTS = ("pilot-length", "four-pass", "six-pass")
TAGS = "ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X".split()
METRICS = {
    "ner": ("strict_f1", "relaxed_f1", "partial_f1"),
    "pos": ("accuracy", *(f"accuracy_{tag}" for tag in TAGS)),
    "parse": ("las", "uas"),
}


def _write_runs(results: Path, *, gains=None, missing=False):
    # vary document order across runs to require pairing by identifier
    for run, (task, variant, seed) in enumerate(product(METRICS, VARIANTS, (1, 2, 3))):
        folder = results / task / variant / str(seed)
        folder.mkdir(parents=True)
        (folder / "model.json").write_text(json.dumps(dict(task=task, variant=variant, seed=seed)))
        (folder / "run_id.txt").write_text(f"{run:032x}")
        with (folder / "counts.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(("split", "dataset", "document", "metric", "numerator", "denominator"))
            for split in ("val", "test"):
                datasets = ["suk"] if task == "ner" else ["ssj_ud"]
                if split == "test" and task == "ner":
                    datasets.append("janes_tag")
                for dataset, metric in product(datasets, METRICS[task]):
                    if missing and run == 0 and metric == "strict_f1":
                        continue
                    gain = gains(task, variant, seed, split) if gains else 0
                    counts = [(0, 4), (6 + gain, 8)]
                    if metric.startswith("accuracy_"):
                        counts = [(0, 0), (1, 1)]
                    for index in (0, 1) if run % 2 else (1, 0):
                        writer.writerow((split, dataset, index, metric, *counts[index]))


def test_reject_swapped_durations(tmp_path):
    _write_runs(tmp_path)
    target = tmp_path / "ner/pilot-length/1/model.json"
    target.write_text((tmp_path / "ner/six-pass/1/model.json").read_text())
    with pytest.raises(ValueError, match="identity mismatch"):
        compare(tmp_path, tmp_path / "tables", draws=10)


def _rows(path: Path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


# ===============================
# Paired Scores
# ===============================


def test_identical_predictions_have_exact_zero_differences(tmp_path):
    _write_runs(tmp_path)
    tables = tmp_path / "tables"
    compare(tmp_path, tables, draws=100)

    # the pooled ratio 6/12 differs from averaging 0/4 and 6/8
    scores = _rows(tables / "score-by-run.csv")
    assert {float(row["score_points"]) for row in scores if row["metric"] == "strict_f1"} == {50.0}
    pairs = _rows(tables / "difference-by-duration.csv")
    assert {row["dataset"] for row in pairs} == {"suk", "janes_tag", "ssj_ud"}
    assert {row["common_choice"] for row in _rows(tables / "recommendation-by-task.csv")} == {"pilot-length"}
    changes = _rows(tables / "gain-change-by-task.csv")
    assert all(float(row["change_points_per_pass"]) == 0 for row in changes)
    for row in pairs:
        for key in ("difference_points", "document_low", "document_high", "joint_low", "joint_high"):
            assert float(row[key]) == 0


def test_missing_metric_does_not_silently_drop_a_pair(tmp_path):
    _write_runs(tmp_path, missing=True)
    with pytest.raises(ValueError, match="strict_f1"):
        compare(tmp_path, tmp_path / "tables", draws=100)


# ===============================
# Validation Decisions
# ===============================


@pytest.mark.parametrize("conflict", [True, False])
def test_duration_selection_only_uses_primary_validation_means(tmp_path, conflict):
    def gains(task, variant, seed, split):
        if split == "test":
            return 2 if variant == "six-pass" else 0
        if task == "ner":
            return 0
        if task == "pos" and conflict:
            return 2 if variant == "pilot-length" else 0
        return 2 if variant == "four-pass" else 0

    _write_runs(tmp_path, gains=gains)
    tables = tmp_path / "tables"
    compare(tmp_path, tables, draws=100, validation_only=True)
    decisions = _rows(tables / "recommendation-by-task.csv")
    assert {row["split"] for row in _rows(tables / "score-by-run.csv")} == {"val"}
    changes = _rows(tables / "gain-change-by-task.csv")
    parsing = next(row for row in changes if row["task"] == "parse")
    assert float(parsing["early_points_per_pass"]) > 0
    assert float(parsing["late_points_per_pass"]) < 0

    compare(tmp_path, tables, draws=100)
    assert _rows(tables / "recommendation-by-task.csv") == decisions
    for row in decisions:
        assert row["common_choice"] == ("" if conflict else "four-pass")
        expected = "pilot-length" if row["task"] == "ner" or (conflict and row["task"] == "pos") else "four-pass"
        assert row["task_choice"] == expected


def test_seed_sensitivity_can_retain_a_shorter_duration(tmp_path):
    def gains(task, variant, seed, split):
        return (2, -2, 2)[seed - 1] if variant == "four-pass" else 0

    _write_runs(tmp_path, gains=gains)
    tables = tmp_path / "tables"
    compare(tmp_path, tables, draws=1000, validation_only=True)
    decisions = _rows(tables / "recommendation-by-task.csv")
    assert {r["resampling"]: r["common_choice"] for r in decisions} == {
        "document": "four-pass",
        "joint": "pilot-length",
    }
