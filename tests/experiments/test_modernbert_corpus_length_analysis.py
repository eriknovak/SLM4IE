"""Tests for the margin rule of D6 in the modernbert-corpus-length-slovenian analysis.py."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

_FOLDER = (
    Path(__file__).resolve().parents[2]
    / "experiments"
    / "programmes"
    / "slovene-encoders"
    / "2026-12-11-modernbert-corpus-length-slovenian"
)


def _load() -> ModuleType:
    """Import the record's analysis script under a name of its own, apart from other records' `analysis`.

    Returns:
        The loaded module.
    """
    spec = importlib.util.spec_from_file_location("modernbert_corpus_length_analysis", _FOLDER / "analysis.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("width", "margin"),
    [(3.1, 2.0), (4.0, 2.0), (4.2, 2.5), (1.0, 1.0)],
    ids=["half-rounded-up", "half-on-the-step", "half-just-over-a-step", "floor-of-one-point"],
)
def test_margin_is_half_the_width_rounded_up_to_half_a_point_and_at_least_one(width: float, margin: float) -> None:
    """D6: half the width, rounded up to 0.5 points, never under 1 point."""
    assert _load().margin_from_width(width) == margin
