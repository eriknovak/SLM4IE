"""Tests for the SloREL backend (slm4ie/data/tasks/converters/slorel.py)."""

import pytest

pytestmark = pytest.mark.dependency_groups()

LABELS = ["P17", "P19", "P131"]


def test_published_split_is_kept_with_wikidata_ids_and_no_relation_pairs_dropped(raw_source, convert_raw):
    """Each split file becomes its split; a mention keeps its WikiData id; `P0` pairs and repeats drop."""
    raw_source("slorel", "slorel", archive="SloREL.zip")

    rows = convert_raw("relation/slorel", "slorel", "slorel", labels=LABELS)

    assert {split: len(r) for split, r in rows.items()} == {"train": 2, "val": 1, "test": 1}
    assert rows["val"][0]["text"] == "Prešeren je rojen v Vrbi ."
    assert rows["test"][0]["text"] == "Bled leži na Gorenjskem ."
    assert rows["train"][0] == {
        "id": "slorel:train-0",
        "text": "Ljubljana je glavno mesto Slovenije .",
        "entities": [
            {"id": "1", "start": 0, "end": 9, "label": "LEXICAL", "kb_id": "Q437"},
            {"id": "2", "start": 26, "end": 35, "label": "LEXICAL", "kb_id": "Q215"},
        ],
        "relations": [{"head": "1", "tail": "2", "label": "P17"}],
    }
    assert rows["train"][1]["text"] == "Ana & Miha živita v Mariboru ."
    assert [("kb_id" in e) for e in rows["train"][1]["entities"]] == [False, False]
    assert rows["train"][1]["relations"] == []
