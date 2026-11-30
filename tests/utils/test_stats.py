"""Tests for `slm4ie.utils.stats`."""

import pytest

from slm4ie.utils.stats import cohen_kappa, wilson

pytestmark = pytest.mark.dependency_groups()


def test_empty_cell_has_a_zero_interval() -> None:
    """No items gives (0, 0) rather than a division error."""
    assert wilson(0, 0) == (0.0, 0.0)


def test_interval_brackets_the_share() -> None:
    """The interval contains the observed share and matches the textbook value."""
    low, high = wilson(30, 40)
    assert low < 0.75 < high
    assert low == pytest.approx(0.5981, abs=1e-4)
    assert high == pytest.approx(0.8581, abs=1e-4)


def test_interval_stays_inside_the_unit_range() -> None:
    """All-or-nothing shares keep their bounds inside [0, 1]."""
    assert wilson(0, 5)[0] == 0.0
    assert wilson(5, 5)[1] == 1.0


def test_kappa_is_one_for_raters_who_always_agree() -> None:
    """Identical calls with both answers present agree perfectly."""
    assert cohen_kappa([(True, True), (False, False)]) == (1.0, 1.0)


def test_kappa_is_zero_at_chance_agreement() -> None:
    """Calls that agree only as often as chance gives a kappa of zero."""
    kappa, raw = cohen_kappa([(True, True), (True, False), (False, True), (False, False)])
    assert kappa == pytest.approx(0.0)
    assert raw == 0.5


def test_kappa_rejects_no_pairs() -> None:
    """With nothing to compare there is no agreement to report."""
    with pytest.raises(ValueError):
        cohen_kappa([])
