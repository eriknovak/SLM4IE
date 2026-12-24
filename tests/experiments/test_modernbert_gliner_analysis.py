"""Tests for the person reading of round R3 in the modernbert-gliner-slovenian analysis_r3.py."""

import importlib
import sys
from pathlib import Path
from types import ModuleType

from slm4ie.evaluation.scoring import Counts, DocumentScore

_FOLDER = (
    Path(__file__).resolve().parents[2]
    / "experiments"
    / "programmes"
    / "slovene-encoders"
    / "2026-12-11-modernbert-gliner-slovenian"
)


def _load() -> ModuleType:
    """Import the round-3 script, which imports `analysis` from its own folder.

    Returns:
        The loaded module.
    """
    sys.path.insert(0, str(_FOLDER))
    try:
        return importlib.import_module("analysis_r3")
    finally:
        sys.path.remove(str(_FOLDER))


analysis_r3 = _load()


def _run(person: Counts, other: Counts) -> dict:
    """Build a scored run of two SlavicNER test documents with the same counts.

    Args:
        person: Each document's strict counts on persons.
        other: Each document's strict counts on the other labels.

    Returns:
        A run with its document scores.
    """
    pooled = person + other
    score = DocumentScore(strict=pooled, relaxed=pooled, partial=pooled, by_label={"PER": person, "LOC": other})
    return {"scores": {"slavicner": {"doc-1": score, "doc-2": score}}}


def test_person_rows_read_the_pilot_minus_sloberta_on_persons_alone() -> None:
    """C5's difference counts the persons only, whatever the other labels score."""
    found, missed = Counts(true_positives=1, predicted=1, gold=1), Counts(true_positives=0, predicted=1, gold=1)
    groups = {
        analysis_r3.PILOT_PROMPT: [_run(found, missed), _run(found, missed)],
        analysis_r3.REFERENCE_PROMPT: [_run(missed, found), _run(missed, found)],
        analysis_r3.PILOT_SUK: [_run(missed, found)],
        analysis_r3.REFERENCE_SUK: [_run(found, found)],
    }

    rows = {row["variant"]: row for row in analysis_r3.person_rows(groups)}

    assert rows[analysis_r3.PILOT_PROMPT]["minus_reference"] == 1.0
