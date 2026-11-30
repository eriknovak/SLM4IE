"""Tests for slm4ie/data/tokenization/config.py."""

from pathlib import Path
from textwrap import dedent

import pytest

from slm4ie.data.tokenization import config as tokenization

pytestmark = pytest.mark.dependency_groups()


class TestLoadTokenizationConfig:
    """Tests for the tokenization config loader."""

    def test_parses_minimum_required_fields(self, tmp_path: Path):
        """A well-formed tokenization config parses into the expected dict."""
        config = tmp_path / "tokenization.yaml"
        config.write_text(
            dedent(
                """\
                input_dir: /tmp/raw
                output_dir: /tmp/out
                datasets:
                  - sloleks
                """
            ),
            encoding="utf-8",
        )
        cfg = tokenization.load_tokenization_config(config)
        assert cfg.input_dir == Path("/tmp/raw")
        assert cfg.output_dir == Path("/tmp/out")
        assert cfg.datasets == ["sloleks"]

    def test_reads_workers_section(self, tmp_path: Path):
        """The workers section reaches the config; absent, the settings are unset."""
        config = tmp_path / "tokenization.yaml"
        config.write_text(
            "input_dir: /tmp/raw\noutput_dir: /tmp/out\nworkers: {memory_per_worker_gb: 2}\n", encoding="utf-8"
        )
        assert tokenization.load_tokenization_config(config).workers.memory_per_worker_gb == 2.0
