"""Tests for the SIB-200 backend (slm4ie/data/tasks/converters/sib200.py)."""

import pytest

pytestmark = pytest.mark.dependency_groups()

LABELS = ["science/technology", "travel", "politics", "sports", "health", "entertainment", "geography"]


def test_published_split_is_kept_csv_quoting_undone_and_unknown_topics_refused(raw_source, convert_raw):
    """The dev file becomes val; a CSV-quoted text is unquoted; a sentence whose topic is not a label is refused."""
    raw_source("sib200", "sib200")

    rows = convert_raw("topic/sib200", "sib200", "sib200", labels=LABELS)

    assert rows["train"] == [{"id": "sib200:1", "text": 'Tek na "pol milje" je težak.', "label": "sports"}]
    assert rows["val"] == [{"id": "sib200:3", "text": "Preverite ponudbo agencije.", "label": "travel"}]
    assert rows["test"] == [{"id": "sib200:4", "text": "Spanje je pomembno.", "label": "health"}]
