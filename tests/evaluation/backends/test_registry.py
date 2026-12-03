"""Tests for slm4ie.evaluation.backends: the `BACKENDS` backend registry."""

from slm4ie.evaluation.backends import BACKENDS


def test_backend_registry_lists_the_two_backends():
    """The backend registry lists the two backends."""
    assert sorted(BACKENDS) == ["claude", "vllm"]


def test_backend_builds_by_name_with_options():
    """A backend looked up by name builds with its options."""
    backend = BACKENDS["vllm"]("gemma4-12b", url="http://host:1/")

    assert backend.model == "gemma4-12b"
    assert backend.url == "http://host:1"
