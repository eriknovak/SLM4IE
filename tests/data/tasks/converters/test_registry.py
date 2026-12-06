"""Tests for slm4ie.data.tasks.converters: the `CONVERTERS` backend registry."""

from slm4ie.data.tasks.converters import CONVERTERS
from slm4ie.data.tasks.run import SplitPolicy


def test_converters_declare_split_policy() -> None:
    """Each converter declares its split policy in one place (the class)."""
    assert CONVERTERS["spans"].split_policy is SplitPolicy.HASH
    assert CONVERTERS["sentiment"].split_policy is SplitPolicy.HASH
    assert CONVERTERS["superglue"].split_policy is SplitPolicy.SOURCE
