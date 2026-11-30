"""Tests for the SentiCoref backend (slm4ie/data/tasks/converters/senticoref.py)."""

import pytest

pytestmark = pytest.mark.dependency_groups()

LABELS = ["negative", "neutral", "positive"]


def test_one_example_per_named_entity_with_its_chain_mentions_and_mapped_sentiment(raw_source, convert_raw):
    """A chain's mentions become spans, and 4 maps to positive, 2 to negative.

    A named entity inside a mention labels its chain, a sentiment overlapping one mention joins that chain, and an
    unnamed entity is dropped.
    """
    raw_source("senticoref", "senticoref", archive="SentiCoref_1.0.zip")

    rows = convert_raw("entity_sentiment/senticoref", "senticoref", "senticoref", labels=LABELS)

    assert len(rows) == 3
    written = [row for split_rows in rows.values() for row in split_rows]
    assert [len(split_rows) for split_rows in rows.values()].count(3) == 1
    text = (
        "Minister Jarc je pohvalil Slovenijo . Jarc je zadovoljen . Vreme je slabo . "
        "Časnik Finance poroča . Časnik je star ."
    )
    assert written == [
        {
            "id": "senticoref:7:e1",
            "text": text,
            "mentions": [{"start": 0, "end": 13}, {"start": 38, "end": 42}],
            "entity_label": "PER",
            "label": "positive",
        },
        {
            "id": "senticoref:7:e2",
            "text": text,
            "mentions": [{"start": 26, "end": 35}],
            "entity_label": "LOC",
            "label": "negative",
        },
        {
            "id": "senticoref:7:e4",
            "text": text,
            "mentions": [{"start": 76, "end": 90}, {"start": 100, "end": 106}],
            "entity_label": "ORG",
            "label": "negative",
        },
    ]
