"""Tests for GLiNER arm helpers and label-matched style-separability evaluation."""

import sys
from pathlib import Path

import pytest

EXP_DIR = (
    Path(__file__).resolve().parents[3]
    / "experiments"
    / "programmes"
    / "slovene-training-data"
    / "2027-01-01-silver-ner-slovenian"
)
sys.path.insert(0, str(EXP_DIR))

from style_classifier import evaluate_style_separability  # noqa: E402
from train_gliner_arm import pick_best_threshold, prepare_gliner_records, score_predictions_at_threshold  # noqa: E402


def test_prepare_gliner_records_shuffles_prompt_labels():
    docs = [
        {
            "id": f"d{i}",
            "text": "Univerza v Ljubljani in Prešernov trg.",
            "spans": [{"start": 0, "end": 20, "label": "ORG"}],
        }
        for i in range(12)
    ]
    labels = {"PER": "oseba", "LOC": "lokacija", "ORG": "organizacija", "MISC": "ostalo", "DERIV-PER": "svojilni"}
    records = prepare_gliner_records(docs, labels, window_chars=1000, seed=13, shuffle_labels=True)
    assert len(records) == 12
    orders = {tuple(rec["ner_labels"]) for rec in records}
    assert len(orders) > 1


def test_threshold_uses_strict_greater_than_and_reports_all_match_rules():
    gold = [
        {
            "id": "d1",
            "spans": [
                {"start": 0, "end": 5, "label": "ORG"},
                {"start": 6, "end": 12, "label": "DERIV-PER"},
            ],
        }
    ]
    preds = [
        [
            {"start": 0, "end": 5, "label": "ORG", "score": 0.9},
            {"start": 6, "end": 12, "label": "DERIV-PER", "score": 0.5},  # excluded at threshold=0.5 under strict `>`
        ]
    ]
    scores = score_predictions_at_threshold(preds, gold, threshold=0.5)
    assert scores["strict_micro_f1"] == pytest.approx(2 / 3)
    assert scores["relaxed_micro_f1"] == pytest.approx(2 / 3)
    assert scores["partial_micro_f1"] == pytest.approx(2 / 3)
    assert scores["rare_strict_f1"] == pytest.approx(0.0)

    thr, f1 = pick_best_threshold(preds, gold)
    assert thr < 0.5
    assert f1 == pytest.approx(1.0)


def test_evaluate_style_separability_seam_runs_tfidf_and_native_control():
    train_docs = [
        {
            "id": f"n{i}",
            "text": f"Slovenski časopis poroča o razvoju gospodarstva v letu {2000 + i} v Ljubljani.",
            "spans": [{"start": 0, "end": 9, "label": "MISC"}],
        }
        for i in range(20)
    ]
    generated = [
        {
            "id": f"g{i}",
            "target_label": "MISC",
            "text": f"Umetno ustvarjen odstavek številka {i} vsebuje poseben sinteticni vzorec.",
        }
        for i in range(20)
    ]
    report = evaluate_style_separability(train_docs, generated, run_neural=False, seed=13)
    assert "MISC" in report
    by_var = {row["variant"]: row for row in report["MISC"]}
    assert by_var["style-tfidf"]["roc_auc"] > 0.95
    assert by_var["style-tfidf-native-control"]["matched_pairs"] == 10
