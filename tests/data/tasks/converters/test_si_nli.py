"""Tests for the SI-NLI backend (slm4ie/data/tasks/converters/si_nli.py)."""

import pytest

pytestmark = pytest.mark.dependency_groups()

LABELS = ["entailment", "neutral", "contradiction"]


def test_train_is_kept_and_dev_is_split_by_premise_into_val_and_test(raw_source, convert_raw):
    """Train rows stay train; the dev rows of one premise share val or test; an unlabelled row is refused."""
    raw_source("si_nli", "si_nli", archive="SI-NLI.zip")

    rows = convert_raw("nli/si_nli", "si_nli", "si_nli", labels=LABELS)

    assert [r["id"] for r in rows["train"]] == ["si_nli:P0", "si_nli:P1"]
    assert [r["id"] for r in rows["val"]] == ["si_nli:P2", "si_nli:P3"]
    assert [r["id"] for r in rows["test"]] == ["si_nli:P4"]
    assert rows["val"][1] == {
        "id": "si_nli:P3",
        "premise": "Pes laja na mačko.",
        "hypothesis": "Pes je lačen.",
        "label": "neutral",
    }
