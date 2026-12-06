"""Tests for scripts/prepare_datasets.py: argument parsing and the pretokenize exit codes."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import scripts.prepare_datasets as prepare
from slm4ie.data.pretokenize import PretokenizeConfig, PretokenizeSummary
from slm4ie.data.pretokenize.check import CheckReport

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "prepare_datasets.py"


class TestSelection:
    """Every subcommand takes positional keys or `--all`, never both."""

    def test_positional_keys(self) -> None:
        """Positional keys land in the subcommand's selection attribute."""
        assert prepare.parse_args(["download", "kzb", "solar"]).datasets == ["kzb", "solar"]
        assert prepare.parse_args(["extract", "macocu_sl"]).datasets == ["macocu_sl"]
        assert prepare.parse_args(["curate", "kzb", "solar"]).datasets == ["kzb", "solar"]
        assert prepare.parse_args(["tasks", "ner/ssj500k"]).entries == ["ner/ssj500k"]
        assert prepare.parse_args(["lexicons", "sloleks"]).datasets == ["sloleks"]
        assert prepare.parse_args(["pretokenize", "a/b-8"]).entries == ["a/b-8"]

    def test_all_flag(self) -> None:
        """`--all` parses without positional keys for every subcommand."""
        for command in ("download", "extract", "curate", "tasks", "lexicons", "pretokenize"):
            assert prepare.parse_args([command, "--all"]).all is True

    def test_bare_subcommand_errors(self) -> None:
        """A subcommand naming no work is rejected."""
        for command in ("download", "extract", "curate", "tasks", "lexicons", "pretokenize"):
            with pytest.raises(SystemExit):
                prepare.parse_args([command])

    def test_keys_and_all_are_exclusive(self) -> None:
        """Positional keys cannot be combined with `--all`."""
        with pytest.raises(SystemExit):
            prepare.parse_args(["download", "kzb", "--all"])

    def test_a_subcommand_is_required(self) -> None:
        """A bare invocation names no step and is rejected."""
        with pytest.raises(SystemExit):
            prepare.parse_args([])


class TestCurateOptions:
    """`--stage` picks one stage, corpus stages need the whole corpus, and `--status` takes no selection."""

    @pytest.mark.parametrize("stage", ["all", "convert", "quality", "exact_dedup", "sentence_dedup", "statistics"])
    def test_accepts_each_stage_over_the_corpus(self, stage: str) -> None:
        """Every stage runs with `--all`."""
        assert prepare.parse_args(["curate", "--all", "--stage", stage]).stage == stage

    def test_corpus_stage_with_keys_errors(self) -> None:
        """A corpus-wide stage cannot run on a subset of datasets; a per-dataset one can."""
        assert prepare.parse_args(["curate", "gigafida", "--stage", "quality"]).datasets == ["gigafida"]
        with pytest.raises(SystemExit):
            prepare.parse_args(["curate", "gigafida", "--stage", "exact_dedup"])

    def test_runs_serially_by_default(self) -> None:
        """Curation takes one worker unless told otherwise; 0 asks for the automatic count."""
        assert prepare.parse_args(["curate", "--all"]).max_workers == 1
        assert prepare.parse_args(["curate", "--all", "--max-workers", "0"]).max_workers == 0

    @pytest.mark.parametrize("target", ["--all", "kzb"])
    def test_status_takes_no_selection(self, target: str) -> None:
        """`--status` covers every unit, so it stands alone."""
        assert prepare.parse_args(["curate", "--status"]).status is True
        with pytest.raises(SystemExit):
            prepare.parse_args(["curate", "--status", target])


class TestTasksOptions:
    """The `tasks` subcommand carries the SuperGLUE variant for every family."""

    def test_variant_defaults_to_humant(self) -> None:
        """Without `--variant` the human-translated bundle is read."""
        assert prepare.parse_args(["tasks", "--all"]).variant == "humant"

    def test_variant_is_selectable(self) -> None:
        """`--variant googlemt` selects the machine-translated bundle."""
        assert prepare.parse_args(["tasks", "nli/cb", "--variant", "googlemt"]).variant == "googlemt"

    def test_unknown_variant_rejected(self) -> None:
        """An undeclared variant is rejected by argparse."""
        with pytest.raises(SystemExit):
            prepare.parse_args(["tasks", "--all", "--variant", "deepl"])


class TestDownloadRoleFilters:
    """The benchmark role filters are mutually exclusive."""

    def test_each_filter_parses(self) -> None:
        """Either role filter is accepted on its own."""
        assert prepare.parse_args(["download", "--all", "--only-benchmarks"]).only_benchmarks is True
        assert prepare.parse_args(["download", "--all", "--exclude-benchmarks"]).exclude_benchmarks is True

    def test_filters_cannot_be_combined(self) -> None:
        """Restricting to and excluding benchmarks at once is contradictory."""
        with pytest.raises(SystemExit):
            prepare.parse_args(["download", "--all", "--only-benchmarks", "--exclude-benchmarks"])


class TestDispatch:
    """`main` turns a handler's return code into the process exit code."""

    def test_exit_code_comes_from_the_handler(self, monkeypatch) -> None:
        """A failing subcommand exits with the code its handler returned."""
        monkeypatch.setattr(prepare, "_run_tasks", lambda _args: 2)
        monkeypatch.setattr("sys.argv", ["prepare_datasets.py", "tasks", "--all"])

        with pytest.raises(SystemExit) as exc:
            prepare.main()
        assert exc.value.code == 2


class TestCollection:
    """`tasks --collection` skips the entries no registered converter reads."""

    def test_skipped_entry_is_logged_on_the_console(self, tmp_path: Path) -> None:
        """The skip line names the entry and its family on stderr; run as a process, so logging starts unconfigured."""
        entry = {
            "role": "finetune_only",
            "source": {"kind": "raw", "keys": ["x"]},
            "splits": {"train": "train.jsonl.gz", "val": "val.jsonl.gz", "test": "test.jsonl.gz"},
            "labels": ["PER"],
            "language": "sl",
            "license": "cc-by-4.0",
            "converter": "unbuilt",
        }
        registry = {
            "roots": {"extracted": str(tmp_path / "x"), "raw": str(tmp_path / "r"), "tasks": str(tmp_path / "t")},
            "converters": {"ner": "spans"},
            "entries": {"ner/a": entry},
            "collections": {"showcase": ["ner/a"]},
        }
        config = tmp_path / "tasks.yaml"
        config.write_text(yaml.safe_dump(registry))

        result = subprocess.run(
            [sys.executable, str(SCRIPT), "tasks", "--collection", "showcase", "--config", str(config)],
            capture_output=True,
            text=True,
            check=False,
        )

        assert "skipped entry=ner/a family=ner" in result.stderr


def _stub_pretokenize_config(monkeypatch, keys: list[str]) -> None:
    """Make the CLI load a registry declaring `keys`.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        keys: Entry keys the stub registry declares.
    """
    entries = {key: type("Entry", (), {"output_dir": Path("/nowhere") / key})() for key in keys}
    monkeypatch.setattr(prepare, "load_pretokenize_config", lambda _path: PretokenizeConfig(entries=entries))
    monkeypatch.setattr(prepare, "configure_script_logging", lambda **_kwargs: None)


def test_pretokenize_passes_the_selection_and_reports_failures(monkeypatch):
    """`pretokenize --all` converts every declared entry and exits 2 when one failed."""
    _stub_pretokenize_config(monkeypatch, ["a/b-8", "c/d-8"])
    seen = {}

    def fake_run(config, keys, *, force, max_workers):
        seen.update(keys=keys, force=force)
        return PretokenizeSummary(written=["a/b-8"], failed={"c/d-8": ["00003"]})

    monkeypatch.setattr(prepare, "run_pretokenize", fake_run)
    assert prepare._run_pretokenize(prepare.parse_args(["pretokenize", "--all"])) == prepare.FAILED_EXIT_CODE
    assert seen == {"keys": ["a/b-8", "c/d-8"], "force": False}


def test_pretokenize_check_exits_2_when_an_output_has_problems(monkeypatch):
    """`pretokenize --check` exits 2 when any selected output has a problem, 0 when all pass."""
    _stub_pretokenize_config(monkeypatch, ["a/b-8", "c/d-8"])
    reports = {
        "a/b-8": CheckReport(output_dir=Path("a")),
        "c/d-8": CheckReport(output_dir=Path("c"), problems=["mds/train: tokens off"]),
    }
    monkeypatch.setattr(
        prepare, "check_pretokenized", lambda output_dir: reports[f"{output_dir.parent.name}/{output_dir.name}"]
    )
    assert prepare._run_pretokenize(prepare.parse_args(["pretokenize", "--check", "a/b-8"])) == 0
    assert prepare._run_pretokenize(prepare.parse_args(["pretokenize", "--check", "--all"])) == prepare.FAILED_EXIT_CODE


@pytest.mark.parametrize("options", [[], ["--check"]])
def test_pretokenize_with_an_unknown_entry_exits_with_the_error_code(monkeypatch, options):
    """An entry the registry does not declare gives the error exit code, with and without `--check`."""
    _stub_pretokenize_config(monkeypatch, ["a/b-8"])
    assert prepare._run_pretokenize(prepare.parse_args(["pretokenize", "x/y-8", *options])) == prepare.ERROR_EXIT_CODE
