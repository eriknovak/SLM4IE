"""Test the comparison margin, document weighting and incomplete training logs."""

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


def test_paired_loss_requires_matching_documents() -> None:
    """A missing comparison document cannot contribute a zero loss."""
    row = {"document": "a", "masked_tokens": "1", "loss_sum": "2"}
    with pytest.raises(ValueError, match="document sets"):
        _load().paired_loss_difference([row], [row, {**row, "document": "b"}])


def test_document_interval_resamples_all_chunks_together() -> None:
    """A two-chunk document contributes one draw with both chunks' masked tokens."""
    rows = [
        {"document": "a", "masked_tokens": "1", "loss_sum": "0"},
        {"document": "a", "masked_tokens": "3", "loss_sum": "4"},
        {"document": "b", "masked_tokens": "1", "loss_sum": "2"},
    ]
    assert _load().document_loss(rows) == {"documents": 2, "loss": 1.2, "ci_low": 1, "ci_high": 2}


def test_missing_batches_cannot_count_as_stable() -> None:
    """A gap invalidates its window without hiding the next window's spike."""
    tokens = {i: i * 1000 for i in range(1001)}
    loss = {i: 1.0 for i in range(1000) if i != 30}
    norms = {i: 0.1 for i in range(10, 1001, 10) if i != 30}
    norms[510] = 1.0
    gap, complete = _load().training_bins("six-pass", "test", tokens, loss, norms)
    assert (gap["loss_spike"], gap["norm_spike"]) == (None, None)
    assert (complete["loss_spike"], complete["norm_spike"]) == (0, 1)
