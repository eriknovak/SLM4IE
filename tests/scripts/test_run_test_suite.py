"""Tests for scripts/run_test_suite.py (the plan and run subcommands)."""

import json
from pathlib import Path

import pytest

import scripts.run_test_suite as cli
from slm4ie.utils.suite import Pass, SuitePlan

pytestmark = pytest.mark.dependency_groups()

PLAN = SuitePlan(
    passes=(
        Pass(groups=(), modules=(Path("tests/utils/test_io.py"),)),
        Pass(groups=("analysis", "evaluation"), modules=(Path("tests/evaluation/test_a.py"),)),
    ),
    skipped={Path("tests/experiments/test_plot.py"): ("analysis",)},
)


def test_run_passes_its_options_to_the_suite(monkeypatch, tmp_path):
    """`run` hands the root-relative paths, skipped groups, pass and slow flag to `run_suite`, exiting 1 on red."""
    monkeypatch.setattr(cli, "find_project_root", lambda: tmp_path)
    monkeypatch.chdir(tmp_path)
    seen = {}

    def fake_run_suite(root, **options):
        seen.update(root=root, **options)
        return 1

    monkeypatch.setattr(cli, "run_suite", fake_run_suite)
    args = cli.parse_args(["run", "tests/a.py::test_x", "--pass", "2", "--slow", "--skip-group", "analysis"])

    assert cli._run(args) == cli.FAILED_EXIT_CODE
    assert seen == {
        "root": tmp_path,
        "paths": ["tests/a.py::test_x"],
        "skip_groups": ["analysis"],
        "pass_number": 2,
        "slow": True,
    }


def test_plan_json_emits_the_matrix_and_names_skipped_modules_on_stderr(monkeypatch, capsys):
    """`plan --json` prints one matrix entry per pass on stdout and each skipped module on stderr."""
    monkeypatch.setattr(cli, "plan_suite", lambda _root, _skip: PLAN)

    assert cli._plan(cli.parse_args(["plan", "--json", "--skip-group", "analysis"])) == 0

    out, err = capsys.readouterr()
    assert json.loads(out) == {
        "include": [
            {"pass": 1, "key": "base", "groups": ""},
            {"pass": 2, "key": "analysis-evaluation", "groups": "analysis,evaluation"},
        ]
    }
    assert "tests/experiments/test_plot.py" in err


def test_an_undeclared_module_exits_with_the_error_code(monkeypatch):
    """A plan error, such as an undeclared module, gives the error exit code."""

    def fake_plan_suite(_root, _skip):
        raise ValueError("test modules declare no dependency_groups marker: tests/test_bare.py")

    monkeypatch.setattr(cli, "plan_suite", fake_plan_suite)
    assert cli._plan(cli.parse_args(["plan"])) == cli.ERROR_EXIT_CODE
