"""Tests for scripts/sweep_tokenizers.py."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import scripts.sweep_tokenizers as sweep

pytestmark = pytest.mark.dependency_groups("tokenizers")


class TestDescribe:
    """Tests for sweep_tokenizers._describe."""

    def test_reports_size_in_mib(self, tmp_path: Path):
        """An existing file is described with its size in MiB."""
        path = tmp_path / "sample.txt.gz"
        path.write_bytes(b"x" * (2 * 1024 * 1024))
        described = sweep._describe(path)
        assert str(path) in described
        assert "2.0 MiB" in described

    def test_falls_back_to_path_when_unstatable(self, tmp_path: Path):
        """A missing file degrades to just the path string."""
        path = tmp_path / "missing.gz"
        assert sweep._describe(path) == str(path)


class TestSelectionFlags:
    """Every run-scoped subcommand exposes the same one-or-all selection."""

    def test_subcommands_expose_selection_flags(self):
        """train/evaluate/export parse --tokenizer/--vocab-size/--all alike."""
        for command in ("train", "evaluate", "export"):
            args = sweep.parse_args([command, "--config", "sweep.yaml", "--tokenizer", "bpe", "--vocab-size", "16000"])
            assert args.command == command
            assert args.tokenizer == "bpe"
            assert args.vocab_size == 16000
            assert args.all is False
            assert sweep.parse_args([command, "--config", "sweep.yaml", "--all"]).all is True

    def test_subcommands_require_an_explicit_sweep_config(self):
        """The sweep config belongs to an experiment, so it has no default."""
        for command in ("sample", "train", "evaluate", "export"):
            with pytest.raises(SystemExit):
                sweep.parse_args([command, "--all"])

    def test_tier_defaults_to_scratch_on_tracked_subcommands(self):
        """The train and evaluate steps tag runs scratch unless --tier tracked is given."""
        for command in ("train", "evaluate"):
            assert sweep.parse_args([command, "--config", "sweep.yaml", "--all"]).tier == "scratch"
            assert sweep.parse_args([command, "--config", "sweep.yaml", "--all", "--tier", "tracked"]).tier == "tracked"

    def test_a_subcommand_is_required(self):
        """A bare invocation names no step and is rejected."""
        with pytest.raises(SystemExit):
            sweep.parse_args([])


class TestSample:
    """Tests for the `sample` subcommand wiring."""

    def _patch_common(self, monkeypatch, cfg, recorder):
        """Stub logging setup and capture the prepare_inputs call.

        Args:
            monkeypatch: pytest monkeypatch fixture.
            cfg: Object standing in for the loaded sweep config.
            recorder (dict): Mutated with the `force` value prepare_inputs saw.
        """
        monkeypatch.setattr(sweep, "configure_script_logging", lambda **_kwargs: None)

        def fake_prepare(passed_cfg, force=False, max_workers=1):
            recorder["force"] = force
            recorder["cfg"] = passed_cfg
            return cfg.corpus_sample_path, cfg.lexicon_path

        monkeypatch.setattr(sweep, "prepare_inputs", fake_prepare)
        monkeypatch.setattr(sweep, "corpus_split_for", lambda _cfg, _workers=1: None)

    def test_materializes_and_passes_force(self, monkeypatch, tmp_path: Path):
        """`--force` is threaded through to prepare_inputs."""
        sample = tmp_path / "out" / "corpus_sample.txt.gz"
        sample.parent.mkdir(parents=True)
        sample.write_bytes(b"data")
        lexicon = tmp_path / "out" / "morph_lexicon.jsonl.gz"
        lexicon.write_bytes(b"lex")
        cfg = SimpleNamespace(output_root=tmp_path / "out", corpus_sample_path=sample, lexicon_path=lexicon)
        recorder: dict = {}
        self._patch_common(monkeypatch, cfg, recorder)

        args = sweep.parse_args(["sample", "--config", "sweep.yaml", "--force"])
        assert sweep._run_sample(cfg, args) == 0

        assert recorder["force"] is True
        assert recorder["cfg"] is cfg

    def test_fails_when_sample_absent(self, monkeypatch, tmp_path: Path):
        """A non-existent sample after prepare_inputs is a hard failure."""
        cfg = SimpleNamespace(
            output_root=tmp_path / "out",
            corpus_sample_path=tmp_path / "out" / "corpus_sample.txt.gz",
            lexicon_path=None,
        )
        recorder: dict = {}
        self._patch_common(monkeypatch, cfg, recorder)

        args = sweep.parse_args(["sample", "--config", "sweep.yaml"])
        assert sweep._run_sample(cfg, args) == 1


class TestExport:
    """Tests for the `export` subcommand wiring."""

    @staticmethod
    def _cfg(tmp_path: Path) -> SimpleNamespace:
        """Build a stand-in sweep config with one trained run and two targets.

        Args:
            tmp_path: Test directory.

        Returns:
            The config fields `_run_export` reads.
        """
        output_root = tmp_path / "tokenizers"
        (output_root / "bpe-16000").mkdir(parents=True)
        (output_root / "bpe-16000" / "metadata.json").write_text("{}")
        sample = output_root / "eval_sample.txt"
        sample.write_text("prva vrstica\ndruga vrstica\n")
        return SimpleNamespace(
            output_root=output_root,
            report_dir=output_root / "_reports",
            eval_sample_path=sample,
            export_parity_lines=1,
            export_targets={"modernbert": "modernbert-target", "deberta": "deberta-target"},
            tokenizers=["bpe"],
            vocab_sizes=[16000],
        )

    @staticmethod
    def _patch(monkeypatch, recorder: dict, failed: list[str] | None = None) -> None:
        """Stub logging and capture the export_sweep_runs call.

        Args:
            monkeypatch: pytest monkeypatch fixture.
            recorder: Mutated with the arguments export_sweep_runs saw.
            failed: Exports the stub reports as failed.
        """
        monkeypatch.setattr(sweep, "configure_script_logging", lambda **_kwargs: None)
        monkeypatch.setattr(sweep, "resolve_sweep_runs", lambda _cfg, **_kwargs: ["bpe-16000"])

        def fake_export(output_root, keys, targets, parity_texts, summary_path, force=False):
            recorder.update(keys=keys, targets=targets, texts=parity_texts, summary=summary_path, force=force)
            return SimpleNamespace(failed=failed or [])

        monkeypatch.setattr(sweep, "export_sweep_runs", fake_export)

    def test_exports_every_target_by_default(self, monkeypatch, tmp_path: Path):
        """Without `--target` every configured target is exported, checked on the sample's first lines."""
        cfg, recorder = self._cfg(tmp_path), {}
        self._patch(monkeypatch, recorder)
        assert sweep._run_export(cfg, sweep.parse_args(["export", "--config", "sweep.yaml", "--all"])) == 0
        assert recorder["targets"] == ["modernbert-target", "deberta-target"]
        assert recorder["texts"] == ["prva vrstica"]
        assert recorder["summary"] == cfg.report_dir / "export-summary.json"
        assert recorder["force"] is False

    def test_target_and_force_are_passed_through(self, monkeypatch, tmp_path: Path):
        """`--target` narrows the targets and `--force` reaches the export."""
        cfg, recorder = self._cfg(tmp_path), {}
        self._patch(monkeypatch, recorder)
        args = sweep.parse_args(["export", "--config", "sweep.yaml", "--all", "--target", "modernbert", "--force"])
        assert sweep._run_export(cfg, args) == 0
        assert recorder["targets"] == ["modernbert-target"]
        assert recorder["force"] is True

    def test_unknown_target_fails_before_exporting(self, monkeypatch, tmp_path: Path):
        """A target the config does not define fails without exporting anything."""
        cfg, recorder = self._cfg(tmp_path), {}
        self._patch(monkeypatch, recorder)
        args = sweep.parse_args(["export", "--config", "sweep.yaml", "--all", "--target", "bert"])
        assert sweep._run_export(cfg, args) == sweep.FAILED_EXIT_CODE
        assert recorder == {}

    def test_failed_export_gives_the_failed_exit_code(self, monkeypatch, tmp_path: Path):
        """Any failed export makes the subcommand exit non-zero."""
        cfg = self._cfg(tmp_path)
        self._patch(monkeypatch, {}, failed=["bpe-16000/modernbert"])
        args = sweep.parse_args(["export", "--config", "sweep.yaml", "--all"])
        assert sweep._run_export(cfg, args) == sweep.FAILED_EXIT_CODE


class TestMainExits:
    """`main` turns a handler's return code into the process exit code."""

    def test_exit_code_comes_from_the_handler(self, monkeypatch, tmp_path: Path):
        """A failing subcommand exits with the code its handler returned."""
        cfg = SimpleNamespace(output_root=tmp_path / "out")
        monkeypatch.setattr(sweep, "load_sweep_config", lambda _path: cfg)
        monkeypatch.setattr(sweep, "_run_export", lambda _cfg, _args: 2)
        monkeypatch.setattr(sys, "argv", ["sweep_tokenizers.py", "export", "--config", "sweep.yaml", "--all"])

        with pytest.raises(SystemExit) as exc:
            sweep.main()
        assert exc.value.code == 2
