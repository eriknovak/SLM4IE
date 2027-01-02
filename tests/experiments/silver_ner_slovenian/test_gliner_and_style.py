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

from style_classifier import evaluate_native_control, evaluate_tfidf_cv  # noqa: E402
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


def test_pick_best_threshold_and_rare_label_scoring():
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
            {"start": 6, "end": 12, "label": "DERIV-PER", "score": 0.7},
            {"start": 13, "end": 18, "label": "MISC", "score": 0.3},
        ]
    ]
    thr, f1 = pick_best_threshold(preds, gold)
    assert 0.35 <= thr <= 0.70
    assert f1 == pytest.approx(1.0)
    scores = score_predictions_at_threshold(preds, gold, threshold=0.5)
    assert scores["strict_micro_f1"] == pytest.approx(1.0)
    assert scores["rare_strict_f1"] == pytest.approx(1.0)


def test_tfidf_style_classifier_separates_synthetic_cue_and_native_control_near_chance():
    native = [f"Slovenski časopis poroča o razvoju gospodarstva v letu {2000 + i} v Ljubljani." for i in range(20)]
    generated = [f"Umetno ustvarjen odstavek številka {i} vsebuje poseben sinteticni vzorec." for i in range(20)]

    res = evaluate_tfidf_cv(native, generated, seed=13, n_folds=5)
    assert res["roc_auc"] > 0.95
    assert res["matched_pairs"] == 20

    ctrl = evaluate_native_control(native, seed=13, n_folds=5)
    assert ctrl["classifier"] == "native-vs-native-control"
    assert ctrl["ci_low"] <= 0.5 <= ctrl["ci_high"] or ctrl["roc_auc"] < 0.75
