"""Tests for the Slovene SQuAD 2.0 backend (slm4ie/data/tasks/converters/squad2_sl.py)."""

import pytest

pytestmark = pytest.mark.dependency_groups()


def test_train_is_kept_dev_split_by_article_and_moved_answers_realigned(raw_source, convert_raw):
    """Train stays train and dev splits by title into val and test.

    A moved answer is realigned, an empty one is dropped, and so is a question whose answers all drop.
    """
    raw_source("squad2_sl", "squad2_sl")

    rows = convert_raw("extractive_qa/squad2_sl", "squad2_sl", "squad2_sl")

    assert [r["id"] for r in rows["train"]] == ["squad2_sl:t1"]
    assert [r["id"] for r in rows["val"]] == ["squad2_sl:q1", "squad2_sl:q2"]
    assert [r["id"] for r in rows["test"]] == ["squad2_sl:q3"]
    assert rows["val"][0]["answers"] == [{"text": "Franciji", "start": 41}]
    assert rows["val"][1]["answers"] == []
    assert rows["test"][0]["answers"] == [{"text": "Ljubljana", "start": 0}]
