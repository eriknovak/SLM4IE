"""Tests for the Belebele backend (slm4ie/data/tasks/converters/belebele.py)."""

import pytest

pytestmark = pytest.mark.dependency_groups()


def test_every_question_goes_to_test_with_a_zero_based_label(raw_source, convert_raw):
    """A held-out entry writes only test; the one-based correct answer becomes a zero-based index."""
    raw_source("belebele", "belebele")

    rows = convert_raw(
        "reading_mc/belebele",
        "belebele",
        "belebele",
        role="held_out",
        splits={"test": "test.jsonl.gz"},
        labels=[0, 1, 2, 3],
    )

    assert list(rows) == ["test"]
    assert rows["test"][0] == {
        "id": "belebele:0",
        "passage": "Harmonika je glasbilo.",
        "question": "Vprašanje 1?",
        "choices": ["a", "b", "c", "d"],
        "label": 1,
    }
    assert rows["test"][1]["label"] == 3
