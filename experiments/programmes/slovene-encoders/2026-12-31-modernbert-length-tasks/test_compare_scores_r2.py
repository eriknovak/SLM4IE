"""Unit tests for Round 2 macro metrics, independent-seed resampling and split-seed control."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from compare_scores_r2 import (
    CONTROL_SEEDS,
    CONTROL_VARIANT,
    SEEDS_R2,
    VARIANTS_R2,
    compare_r2,
)

NER_LABELS = ("PER", "LOC", "ORG", "MISC", "DERIV-PER")
POS_TAGS = "ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X".split()


def _write_r2_runs(results: Path, *, with_control: bool = True, val_gain=None, test_gain=None):
    run_idx = 0
    for task in ("ner", "pos", "parse"):
        variants = [*VARIANTS_R2, CONTROL_VARIANT] if with_control else list(VARIANTS_R2)
        for variant in variants:
            seeds = CONTROL_SEEDS if variant == CONTROL_VARIANT else SEEDS_R2
            for seed in seeds:
                run_idx += 1
                folder = results / task / variant / str(seed)
                folder.mkdir(parents=True)
                (folder / "model.json").write_text(json.dumps(dict(task=task, variant=variant, seed=seed)))
                (folder / "run_id.txt").write_text(f"{run_idx:032x}")
                with (folder / "counts.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("split", "dataset", "document", "metric", "numerator", "denominator"))
                    splits = (
                        [("val", "suk"), ("test", "suk"), ("test", "janes_tag")]
                        if task == "ner"
                        else [
                            ("val", "ssj_ud"),
                            ("test", "ssj_ud"),
                        ]
                    )
                    for split, dataset in splits:
                        for doc in range(12):
                            bump = (val_gain(task, variant, seed) if split == "val" and val_gain else 0) + (
                                test_gain(task, variant, seed) if split == "test" and test_gain else 0
                            )
                            if task == "ner":
                                for metric in ("strict_f1", "relaxed_f1", "partial_f1"):
                                    writer.writerow((split, dataset, f"d{doc}", metric, 6 + bump, 10))
                                for label in NER_LABELS:
                                    writer.writerow((split, dataset, f"d{doc}", f"label_{label}", 2 + bump, 4))
                                    writer.writerow((split, dataset, f"d{doc}", f"recall_{label}", 1, 2))
                            elif task == "pos":
                                writer.writerow((split, dataset, f"d{doc}", "accuracy", 8 + bump, 10))
                                for tag in POS_TAGS:
                                    # INTJ appears in only 1 document so supported-tag macro excludes it
                                    if tag == "INTJ" and doc > 0:
                                        writer.writerow((split, dataset, f"d{doc}", f"accuracy_{tag}", 0, 0))
                                        writer.writerow((split, dataset, f"d{doc}", f"tag_f1_{tag}", 0, 0))
                                    else:
                                        writer.writerow((split, dataset, f"d{doc}", f"accuracy_{tag}", 1, 1))
                                        writer.writerow((split, dataset, f"d{doc}", f"tag_f1_{tag}", 2, 2))
                            else:
                                for metric in ("las", "uas"):
                                    writer.writerow((split, dataset, f"d{doc}", metric, 8 + bump, 10))


def _rows(path: Path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("options", [("--commit-r2", "abc123"), ("--results-r2", "missing"), ()])
def test_missing_round_two_stops_before_writing_tables(tmp_path, monkeypatch, options):
    # avoid sharing the module name with other experiment records
    spec = importlib.util.spec_from_file_location("duration_analysis", Path(__file__).with_name("analysis.py"))
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)

    # simulate an explicit request or an existing tuned report
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(analysis, "HERE", tmp_path)
    monkeypatch.setattr(analysis, "DATA", tmp_path)
    monkeypatch.setattr(sys, "argv", ["analysis.py", *options])
    tables = tmp_path / "tables"
    tables.mkdir()
    if not options:
        (tables / "r2-score-by-run.csv").touch()
    monkeypatch.setattr(analysis, "statistics", lambda *_: pytest.fail("Started rewriting tables"))

    with pytest.raises(FileNotFoundError, match="Missing Round 2 results"):
        analysis.main()


def test_identical_r2_runs_have_zero_diff_and_control_excluded_from_retention(tmp_path):
    _write_r2_runs(tmp_path, with_control=True)
    tables = tmp_path / "tables"
    compare_r2(tmp_path, tables, draws=100)

    retention = _rows(tables / "r2-retention-by-duration.csv")
    assert {r["variant"] for r in retention} == set(VARIANTS_R2)
    assert all(float(r["paired_se"]) == 0.0 for r in retention if r["variant"] == r["best"])

    diffs = _rows(tables / "r2-difference-by-duration.csv")
    metrics = {r["metric"] for r in diffs}
    assert {"strict_f1", "macro_f1", "macro_f1_core", "macro_f1_all", "macro_f1_supported", "las", "uas"} <= metrics

    # supported POS macro excludes INTJ (1 doc < 10)
    sup_row = next(
        r
        for r in _rows(tables / "r2-score-by-duration.csv")
        if r["metric"] == "macro_f1_supported" and r["split"] == "test"
    )
    assert int(sup_row["classes"]) == 16

    # Holm-Bonferroni populates the 12 primary test pairs
    primary_test = [r for r in diffs if r["split"] == "test" and r["holm_p_independent"]]
    assert len(primary_test) == 12

    control = _rows(tables / "r2-control-by-task.csv")
    assert {r["task"] for r in control} == {"ner", "pos", "parse"}
    assert all(r["ci_includes_zero"] == "True" for r in control)
    assert {"uas", "relaxed_f1", "partial_f1"} <= {r["metric"] for r in control}
    ranks = _rows(tables / "r2-rank-frequency-by-duration.csv")
    assert all(float(r["first_place_share"]) == pytest.approx(1 / 3) for r in ranks)


def test_independent_seeds_expose_variability_even_with_identical_seed_order(tmp_path):
    _write_r2_runs(tmp_path, test_gain=lambda task, v, s: s % 2)
    tables = tmp_path / "tables"
    compare_r2(tmp_path, tables, draws=500)
    diffs = _rows(tables / "r2-difference-by-duration.csv")
    row = next(r for r in diffs if r["metric"] == "strict_f1" and r["split"] == "test")
    assert float(row["independent_se"]) > float(row["document_se"])
    assert float(row["independent_seed_se"]) > 0
    assert row["seed_ranges_disjoint"] == "False"
    assert all(r["conditional_interval"] == "True" for r in diffs if r["metric"] == "macro_f1_all")


def test_missing_controls_fail_closed(tmp_path):
    _write_r2_runs(tmp_path, with_control=False)
    with pytest.raises(ValueError, match="Missing control"):
        compare_r2(tmp_path, tmp_path / "tables", draws=10)


def test_validation_only_and_agreement_table(tmp_path):
    def val_gain(task, variant, seed):
        return 1 if variant == "pilot-length-tuned" else 0

    def test_gain(task, variant, seed):
        return 1 if variant == "four-pass-tuned" else 0

    _write_r2_runs(tmp_path, with_control=True, val_gain=val_gain, test_gain=test_gain)
    val_tables = tmp_path / "val/tables"
    full_tables = tmp_path / "full/tables"
    compare_r2(tmp_path, val_tables, draws=100, validation_only=True)
    compare_r2(tmp_path, full_tables, draws=100)

    assert _rows(val_tables / "r2-recommendation-by-task.csv") == _rows(full_tables / "r2-recommendation-by-task.csv")
    agreement = _rows(full_tables / "r2-validation-test-agreement-by-task.csv")
    assert len(agreement) == 6
    assert all(r["val_top1"] == "pilot-length-tuned" and r["test_top1"] == "four-pass-tuned" for r in agreement)
    assert all(r["top1_agrees"] == "False" for r in agreement)
