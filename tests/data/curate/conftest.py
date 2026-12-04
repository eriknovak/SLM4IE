"""Shared setup for the curation tests."""

import multiprocess
import pytest


@pytest.fixture(autouse=True, scope="session")
def _spawned_queue_server() -> None:
    """Start datatrove's queue server as `curate` does, for tests that run a stage alone."""
    multiprocess.set_start_method("spawn", force=True)
