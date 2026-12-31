"""Unit tests for Round 2 per-label NER counts, per-tag POS F1 counts and sweep tie-breaking."""

from train_tasks_r2 import score_documents_r2, select_best_rate


def test_ner_per_label_counts_track_exact_tp_pred_gold():
    rows = [dict(document="doc", spans=[dict(start=0, end=3, label="PER"), dict(start=5, end=8, label="LOC")])]
    predictions = [[dict(start=0, end=3, label="PER"), dict(start=5, end=8, label="ORG")]]
    result = score_documents_r2("ner", rows, predictions, None, [])["doc"]
    assert result["strict_f1"] == [2, 4]
    assert result["label_PER"] == [2, 2]
    assert result["label_LOC"] == [0, 1]
    assert result["label_ORG"] == [0, 1]
    assert result["recall_LOC"] == [0, 1]
    assert result["recall_ORG"] == [0, 0]
    assert result["label_MISC"] == [0, 0]
    assert result["label_DERIV-PER"] == [0, 0]


def test_pos_tag_f1_counts_include_false_positives_in_predicted_tag():
    rows = [dict(document="doc", tags=["NOUN", "VERB", "NOUN"])]
    predictions = [["NOUN", "NOUN", "ADJ"]]
    result = score_documents_r2("pos", rows, predictions, None, ["ADJ", "NOUN", "VERB"])["doc"]
    # NOUN: 1 TP, 2 predicted, 2 gold -> [2, 4]; VERB: 0 TP, 0 pred, 1 gold -> [0, 1]; ADJ: 0 TP, 1 pred, 0 gold -> [0, 1]
    assert result["accuracy"] == [1, 3]
    assert result["accuracy_NOUN"] == [1, 2]
    assert result["tag_f1_NOUN"] == [2, 4]
    assert result["tag_f1_VERB"] == [0, 1]
    assert result["tag_f1_ADJ"] == [0, 1]


def test_rate_sweep_extends_only_the_selected_edge(tmp_path, monkeypatch):
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace
    import train_tasks_r2 as module

    # use a deterministic fake validation curve, leaving the sweep logic intact
    monkeypatch.setattr(module, "verify_round_inputs", lambda: None)
    monkeypatch.setattr(module, "PRIMARY", {"ner": "strict_f1"})
    monkeypatch.setattr(module, "VARIANTS_R2", ("pilot-length-tuned",))
    monkeypatch.setattr(module.AutoTokenizer, "from_pretrained", lambda *a, **kw: None)
    monkeypatch.setattr(module, "load_split", lambda *a: (SimpleNamespace(dataset="suk"), []))
    monkeypatch.setattr(module, "Model", lambda *a: SimpleNamespace(to=lambda d: None))
    monkeypatch.setattr(module, "write_counts", lambda *a: None)
    for name in ("log_params", "log_metrics"):
        monkeypatch.setattr(module.mlflow, name, lambda *a: None)
    monkeypatch.setattr(
        module.mlflow, "start_run", lambda **kw: nullcontext(SimpleNamespace(info=SimpleNamespace(run_id="a" * 32)))
    )
    for target in (5e-6, 2e-5, 1.6e-4):
        root = tmp_path / str(target)
        seen = []

        def fake_fit(model, train, val, folder, seed, rate, epochs, patience):
            seen.append(rate)
            return {}, 1 - abs(rate - target), 1

        monkeypatch.setattr(module, "train_r2", fake_fit)
        module.run_sweep(root, "revision")
        assert seen == module.SWEEP_RATES + ([target] if target not in module.SWEEP_RATES else [])
        assert json.loads((root / "selected-rates.json").read_text())["ner"]["pilot-length-tuned"] == target


def test_select_best_rate_breaks_ties_toward_lower_rate():
    assert select_best_rate([(1e-5, 94.0), (2e-5, 94.5), (4e-5, 94.5), (8e-5, 93.0)]) == 2e-5
    assert select_best_rate([(1e-5, 94.0), (4e-5, 95.1)]) == 4e-5
