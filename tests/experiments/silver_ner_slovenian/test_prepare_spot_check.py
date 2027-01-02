"""Tests for domain spot-check passage extraction and dataset table generation."""

import gzip
import json
import sys
from pathlib import Path

EXP_DIR = (
    Path(__file__).resolve().parents[3]
    / "experiments"
    / "programmes"
    / "slovene-training-data"
    / "2027-01-01-silver-ner-slovenian"
)
sys.path.insert(0, str(EXP_DIR))

from prepare_spot_check import draw_domain_passages, extract_clean_passage, write_spot_check_tables  # noqa: E402


def test_extract_clean_passage_picks_prose_within_word_bounds():
    prose = " ".join(["Slovensko besedilo o medicini in zdravljenju bolezni."] * 20)
    header = "NASLOV 12345"
    result = extract_clean_passage(f"{header}\n{prose}", min_words=100, max_words=200)
    assert result is not None
    assert 100 <= len(result.split()) <= 200


def test_draw_domain_passages_and_tables(tmp_path):
    shard_dir = tmp_path / "src"
    shard_dir.mkdir()
    shard = shard_dir / "00001.jsonl.gz"
    with gzip.open(shard, "wt", encoding="utf-8") as fh:
        for i in range(15):
            text = " ".join([f"Raziskava številka {i} opisuje meritev parametrov v laboratoriju."] * 16)
            fh.write(json.dumps({"id": f"doc-{i}", "text": text}) + "\n")

    passages = draw_domain_passages(shard_dir, "scientific", "kas", count=5, seed=13)
    assert len(passages) == 5
    assert all(p["domain"] == "scientific" for p in passages)

    tables_dir = tmp_path / "tables"
    write_spot_check_tables(passages, tables_dir)
    assert (tables_dir / "dataset-spot-check-passages-summary.csv").exists()
    assert (tables_dir / "dataset-spot-check-passages-statistics.csv").exists()
