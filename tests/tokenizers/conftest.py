"""Fixtures shared by the tokenizer tests."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _logs_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Send the sweep's per-run logs to `tmp_path`, not the repo's `logs/`."""
    for module_name in ("slm4ie.tokenizers.train", "slm4ie.tokenizers.evaluate"):
        monkeypatch.setattr(f"{module_name}.stamped_log_dir", lambda name: tmp_path / "logs" / name)
