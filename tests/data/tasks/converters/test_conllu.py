"""Tests for the Universal Dependencies backend (slm4ie/data/tasks/converters/conllu.py)."""

import pytest

pytestmark = pytest.mark.dependency_groups()

UPOS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART"]
UPOS += ["PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"]


def test_published_split_is_kept_with_syntactic_words_and_unknown_tags_refused(raw_source, convert_raw):
    """The dev file becomes val, multiword ranges and empty nodes are skipped, and a non-UPOS tag refuses a sentence."""
    raw_source("ssj_ud", "ssj_ud")

    rows = convert_raw("pos/ssj_ud", "conllu", "ssj_ud", labels=UPOS)

    assert rows["train"] == [{"id": "ssj1.1.1", "words": ["Ana", "bere", "."], "tags": ["PROPN", "VERB", "PUNCT"]}]
    assert rows["val"] == [{"id": "ssj2.1.1", "words": ["Ve", "m", "."], "tags": ["VERB", "AUX", "PUNCT"]}]
    assert rows["test"] == [{"id": "ssj3.1.1", "words": ["Dežuje", "."], "tags": ["VERB", "PUNCT"]}]
