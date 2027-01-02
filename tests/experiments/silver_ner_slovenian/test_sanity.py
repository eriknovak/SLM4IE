"""Tests for data sanity checks and planted fault verification."""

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

from sanity import run_data_checks, run_planted_faults  # noqa: E402


def test_planted_faults_are_all_detected():
    assert run_planted_faults() == []


def test_clean_splits_write_counts_to_tables_and_previews_separately(tmp_path):
    splits = {
        "train": [
            {
                "id": "t1",
                "text": "Univerza v Ljubljani je bila ustanovljena leta 1919 v glavnem mestu Slovenije.",
                "spans": [{"start": 0, "end": 20, "label": "ORG"}],
            }
        ],
        "val": [
            {
                "id": "v1",
                "text": "Maribor je drugo največje mesto v državi in leži ob reki Dravi.",
                "spans": [{"start": 0, "end": 7, "label": "LOC"}],
            }
        ],
        "test": [
            {
                "id": "s1",
                "text": "Prešernov dan je slovenski kulturni praznik, ki ga praznujemo osmega februarja.",
                "spans": [{"start": 0, "end": 9, "label": "DERIV-PER"}],
            }
        ],
    }
    tables_dir = tmp_path / "tables"
    preview_dir = tmp_path / "data_preview"
    rows = run_data_checks(splits, tables_dir=tables_dir, preview_dir=preview_dir)
    by_name = {row["check"]: row for row in rows}
    assert by_name["rows shared between splits"]["count"] == 0
    assert by_name["labels misaligned with their input"]["count"] == 0
    assert (tables_dir / "sanity-count-by-check.csv").exists()
    assert not (tables_dir / "sanity-model-inputs-by-split.csv").exists()
    assert (preview_dir / "sanity-model-inputs-by-split.csv").exists()
