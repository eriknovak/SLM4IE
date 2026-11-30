"""Tests for JsonlExtractor."""

import json
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from slm4ie.data.extract.extractors.json import JsonExtractor
from slm4ie.data.extract.extractors.jsonl import JsonlExtractor
from slm4ie.data.schema import Document

pytestmark = pytest.mark.dependency_groups()


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, records: List[Dict]) -> None:
    """Write list of dicts as JSONL to the given path.

    Args:
        path (Path): File path to write.
        records (List[Dict]): Records to serialize as JSONL.
    """
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _extract(
    tmp_path: Path,
    records: List[Dict],
    metadata: Optional[Dict] = None,
) -> List[Document]:
    """Write records to a .jsonl file and extract documents.

    Args:
        tmp_path (Path): Temporary directory.
        records (List[Dict]): Records to write and extract.
        metadata (Dict): Optional `metadata:` config block forwarded to
            the extractor (text_field / id_field / metadata_fields).

    Returns:
        List[Document]: Extracted documents.
    """
    _write_jsonl(tmp_path / "test.jsonl", records)
    extractor = JsonlExtractor()
    return list(extractor.extract(tmp_path, source="web", domain="web", metadata=metadata))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestJsonlExtractor:
    """Tests for JsonlExtractor."""

    def test_extracts_text_field(self, tmp_path: Path) -> None:
        """Text field is populated from each JSONL record."""
        records = [
            {"text": "Dober dan.", "doc_id": "d1"},
            {"text": "Kako si?", "doc_id": "d2"},
        ]
        docs = _extract(tmp_path, records)
        assert len(docs) == 2
        assert docs[0].text == "Dober dan."
        assert docs[1].text == "Kako si?"

    def test_preserves_annotations(self, tmp_path: Path) -> None:
        """Tokens parsed from paragraphs have correct form, lemma, upos, feats."""
        record = {
            "text": "Dober dan.",
            "doc_id": "d1",
            "paragraphs": [
                {
                    "sentences": [
                        {
                            "tokens": [
                                {
                                    "form": "Dober",
                                    "lemma": "dober",
                                    "upos": "ADJ",
                                    "feats": "Case=Nom",
                                },
                                {
                                    "form": "dan",
                                    "lemma": "dan",
                                    "upos": "NOUN",
                                    "feats": "Case=Nom",
                                },
                                {
                                    "form": ".",
                                    "lemma": ".",
                                    "upos": "PUNCT",
                                    "feats": None,
                                },
                            ]
                        }
                    ]
                }
            ],
        }
        docs = _extract(tmp_path, [record])
        assert len(docs) == 1
        ann = docs[0].annotations
        assert ann is not None
        tokens = ann.tokens
        assert len(tokens) == 3
        assert tokens[0].form == "Dober"
        assert tokens[0].lemma == "dober"
        assert tokens[0].upos == "ADJ"
        assert tokens[0].feats == "Case=Nom"
        assert tokens[1].form == "dan"
        assert tokens[1].upos == "NOUN"
        assert tokens[2].form == "."
        assert tokens[2].upos == "PUNCT"

    def test_text_only_no_annotations(self, tmp_path: Path) -> None:
        """Records without paragraphs key produce annotations=None."""
        records = [{"text": "Samo besedilo."}]
        docs = _extract(tmp_path, records)
        assert len(docs) == 1
        assert docs[0].annotations is None

    def test_skips_empty_text(self, tmp_path: Path) -> None:
        """Records with empty or missing text are skipped."""
        records = [
            {"text": ""},
            {"text": "Veljavno besedilo.", "doc_id": "d1"},
            {"doc_id": "d2"},
        ]
        docs = _extract(tmp_path, records)
        assert len(docs) == 1
        assert docs[0].text == "Veljavno besedilo."

    def test_preserves_metadata_fields(self, tmp_path: Path) -> None:
        """Non-reserved fields are stored in metadata."""
        records = [
            {
                "text": "Primer.",
                "doc_id": "d1",
                "url": "http://example.com",
                "lang": "sl",
            }
        ]
        docs = _extract(tmp_path, records)
        assert len(docs) == 1
        meta = docs[0].metadata
        assert meta["url"] == "http://example.com"
        assert meta["lang"] == "sl"
        assert "text" not in meta
        assert "doc_id" not in meta
        assert "paragraphs" not in meta

    def test_custom_text_and_id_fields(self, tmp_path: Path) -> None:
        """Configured text_field / id_field map non-default record keys."""
        records = [
            {"body": "Novica.", "uri": "9339951075", "title": "Naslov"},
        ]
        docs = _extract(tmp_path, records, metadata={"text_field": "body", "id_field": "uri"})
        assert len(docs) == 1
        assert docs[0].text == "Novica."
        assert docs[0].doc_id == "9339951075"
        # The mapped fields are excluded from metadata; the rest stays.
        assert "body" not in docs[0].metadata
        assert "uri" not in docs[0].metadata
        assert docs[0].metadata["title"] == "Naslov"

    def test_metadata_fields_whitelist(self, tmp_path: Path) -> None:
        """metadata_fields keeps only the listed keys present on the record."""
        records = [
            {
                "body": "Novica.",
                "uri": "u1",
                "url": "https://example.com",
                "title": "Naslov",
                "dateTime": "2026-06-01T00:00:00Z",
                "source": {"uri": "vecer.com"},
                "image": "https://example.com/x.jpg",
                "wgt": 123,
            }
        ]
        docs = _extract(
            tmp_path,
            records,
            metadata={
                "text_field": "body",
                "id_field": "uri",
                "metadata_fields": ["url", "title", "dateTime", "source"],
            },
        )
        assert len(docs) == 1
        meta = docs[0].metadata
        assert set(meta) == {"url", "title", "dateTime", "source"}
        assert meta["source"] == {"uri": "vecer.com"}
        assert "image" not in meta
        assert "wgt" not in meta

    def test_skips_empty_custom_text_field(self, tmp_path: Path) -> None:
        """Records with empty/missing configured text field are skipped."""
        records = [
            {"body": "", "uri": "u1"},
            {"uri": "u2"},
            {"body": "Veljavno.", "uri": "u3"},
        ]
        docs = _extract(tmp_path, records, metadata={"text_field": "body", "id_field": "uri"})
        assert len(docs) == 1
        assert docs[0].text == "Veljavno."

    def test_none_valued_fields_dropped_from_metadata(self, tmp_path: Path) -> None:
        """Fields with a null value never land in metadata (matches json)."""
        records = [{"text": "hi", "doc_id": "d1", "kept": 1, "dropped": None}]
        docs = _extract(tmp_path, records)
        assert docs[0].metadata == {"kept": 1}

    def test_doc_id_str_coerced(self, tmp_path: Path) -> None:
        """A non-string id_field value is coerced to str (matches json)."""
        records = [{"text": "hi", "doc_id": 42}]
        docs = _extract(tmp_path, records)
        assert docs[0].doc_id == "42"

    def test_positional_doc_id_when_id_field_missing(self, tmp_path: Path) -> None:
        """A record without the id field gets `<unit>:<line ordinal>`, unique per line."""
        records = [{"text": "Prvi."}, {"text": "Drugi.", "doc_id": "d2"}, {"text": "Tretji."}]
        docs = _extract(tmp_path, records)
        assert [d.doc_id for d in docs] == ["test:00000000", "d2", "test:00000002"]
        assert docs[0].native_id is None

    def test_registered_as_jsonl(self) -> None:
        """JsonlExtractor is registered under the 'jsonl' key."""
        from slm4ie.data.extract.extractors import get_extractor

        extractor = get_extractor("jsonl")
        assert isinstance(extractor, JsonlExtractor)


def test_json_and_jsonl_produce_identical_metadata(tmp_path: Path) -> None:
    """The same record yields identical metadata through both extractors.

    Guards the convergence: a divergence in the None-drop or field
    projection between the json and jsonl extractors would fail here.
    """
    record = {
        "doc_id": "shared-1",
        "text": "Identical body.",
        "title": "T",
        "url": "https://example.com",
        "score": 7,
        "dropped": None,
    }

    json_dir = tmp_path / "json"
    json_dir.mkdir()
    (json_dir / "data.json").write_text(json.dumps([record]), encoding="utf-8")
    json_docs = list(JsonExtractor().extract(json_dir, "src", "med"))

    jsonl_dir = tmp_path / "jsonl"
    jsonl_dir.mkdir()
    _write_jsonl(jsonl_dir / "data.jsonl", [record])
    jsonl_docs = list(JsonlExtractor().extract(jsonl_dir, "src", "med"))

    assert len(json_docs) == len(jsonl_docs) == 1
    assert json_docs[0].metadata == jsonl_docs[0].metadata
    assert json_docs[0].doc_id == jsonl_docs[0].doc_id
