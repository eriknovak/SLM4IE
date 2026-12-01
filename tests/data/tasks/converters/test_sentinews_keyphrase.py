"""Tests for the SentiNews keyphrase backend (slm4ie/data/tasks/converters/sentinews_keyphrase.py)."""

import pytest

pytestmark = pytest.mark.dependency_groups()


def test_test_is_kept_train_split_into_train_and_val_and_repeats_dropped(raw_source, convert_raw):
    """Test stays test; train hashes into train and val; a repeated body or one also in test is dropped."""
    raw_source("sentinews_keyphrase", "sentinews_keyphrase", gzipped=True)

    rows = convert_raw("keyphrase/sentinews", "sentinews_keyphrase", "sentinews_keyphrase")

    assert [r["text"] for r in rows["train"]] == [
        "Hrana\n\nCene hrane rastejo.",
        "Proračun\n\nVlada je sprejela proračun.",
    ]
    assert rows["train"][0]["keyphrases"] == ["hrana", "cene"]
    assert [r["text"] for r in rows["val"]] == ["OI\n\nOlimpijske igre so se začele."]
    assert [r["text"] for r in rows["test"]] == [
        "Banka\n\nBanka je znižala obrestno mero.",
        "Obala\n\nTuristi so napolnili obalo.",
    ]
