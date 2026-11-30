"""Tests for `slm4ie.utils.suite`."""

from pathlib import Path

import pytest

from slm4ie.utils.suite import plan_passes, read_conflicts, read_declared_groups, run_suite

pytestmark = pytest.mark.dependency_groups()

# ===============================
# Test Data
# ===============================

PYPROJECT = """
[tool.uv]
conflicts = [
    [{ group = "evaluation" }, { group = "data" }],
    [{ group = "evaluation" }, { group = "corpus" }],
]
"""

CONFLICTS = [frozenset({"evaluation", "data"}), frozenset({"evaluation", "corpus"})]

# ===============================
# read_declared_groups
# ===============================


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('import pytest\npytestmark = pytest.mark.dependency_groups("corpus", "analysis")\n', ("analysis", "corpus")),
        ("import pytest\npytestmark = pytest.mark.dependency_groups()\n", ()),
        ('import pytest\npytestmark = [pytest.mark.slow, pytest.mark.dependency_groups("data")]\n', ("data",)),
        ('from pytest import mark\npytestmark = mark.dependency_groups("data")\n', ("data",)),
        ("import pytest\npytestmark = pytest.mark.slow\n", None),
        ('import pytest\n\ndef test_x():\n    pytestmark = pytest.mark.dependency_groups("data")\n', None),
    ],
    ids=["marker", "base", "inside-list", "bare-mark", "other-marker-only", "not-module-level"],
)
def test_reads_declared_groups_from_source(tmp_path: Path, source: str, expected: tuple[str, ...] | None) -> None:
    """The declaration is read from the module source, sorted, `None` when absent."""
    module = tmp_path / "test_module.py"
    module.write_text(source)
    assert read_declared_groups(module) == expected


def test_reads_groups_without_importing_the_module(tmp_path: Path) -> None:
    """A module whose imports would fail still yields its declaration."""
    module = tmp_path / "test_module.py"
    module.write_text('import not_installed_anywhere\nimport pytest\npytestmark = pytest.mark.dependency_groups("x")\n')
    assert read_declared_groups(module) == ("x",)


def test_rejects_a_non_literal_group(tmp_path: Path) -> None:
    """A group given as a name rather than a string literal names the module."""
    module = tmp_path / "test_module.py"
    module.write_text("import pytest\nGROUP = 'data'\npytestmark = pytest.mark.dependency_groups(GROUP)\n")
    with pytest.raises(ValueError, match="test_module.py"):
        read_declared_groups(module)


# ===============================
# read_conflicts
# ===============================


def test_reads_conflicting_groups_from_pyproject(tmp_path: Path) -> None:
    """Each `[tool.uv] conflicts` entry becomes one set of group names."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(PYPROJECT)
    assert read_conflicts(pyproject) == CONFLICTS


# ===============================
# plan_passes
# ===============================


def test_packs_modules_into_conflict_free_passes() -> None:
    """Base modules share the first pass and conflicting groups split apart."""
    module_groups = {
        Path("tests/evaluation/test_b.py"): ("analysis", "evaluation"),
        Path("tests/data/test_a.py"): ("data",),
        Path("tests/utils/test_io.py"): (),
        Path("tests/evaluation/test_a.py"): ("evaluation",),
        Path("tests/experiments/test_a.py"): ("analysis", "corpus"),
        Path("tests/utils/test_cli.py"): (),
    }

    passes = plan_passes(module_groups, CONFLICTS)

    assert [(p.groups, p.modules) for p in passes] == [
        (
            ("analysis", "corpus", "data"),
            (
                Path("tests/data/test_a.py"),
                Path("tests/experiments/test_a.py"),
                Path("tests/utils/test_cli.py"),
                Path("tests/utils/test_io.py"),
            ),
        ),
        (("analysis", "evaluation"), (Path("tests/evaluation/test_a.py"), Path("tests/evaluation/test_b.py"))),
    ]


def test_plan_does_not_depend_on_input_order() -> None:
    """The same modules in another order give the same passes."""
    module_groups = {
        Path("tests/a/test_e.py"): ("evaluation",),
        Path("tests/a/test_c.py"): ("corpus",),
        Path("tests/a/test_d.py"): ("data",),
        Path("tests/a/test_base.py"): (),
    }
    reversed_groups = dict(reversed(module_groups.items()))
    assert plan_passes(module_groups, CONFLICTS) == plan_passes(reversed_groups, CONFLICTS)


def test_rejects_a_module_whose_own_groups_conflict() -> None:
    """A module needing two conflicting groups can run in no pass."""
    with pytest.raises(ValueError, match="test_bad.py"):
        plan_passes({Path("tests/test_bad.py"): ("data", "evaluation")}, CONFLICTS)


# ===============================
# run_suite
# ===============================

JUNIT = '<testsuites><testsuite tests="{tests}" failures="{failures}" errors="0" skipped="{skipped}"/></testsuites>'


def _suite_tree(root: Path, modules: dict[str, str]) -> Path:
    """Write a project with the test conflicts and one test module per entry.

    Args:
        root: Directory to hold the project.
        modules: Declaration arguments of each module, keyed by its path under `tests/`.

    Returns:
        The project root.
    """
    (root / "pyproject.toml").write_text(PYPROJECT)
    for name, arguments in modules.items():
        module = root / "tests" / name
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text(f"import pytest\npytestmark = pytest.mark.dependency_groups({arguments})\n")
    return root


class StubRunner:
    """Record each `uv` command and write the JUnit report it would leave.

    Attributes:
        calls: The command, extra environment and working directory of each call.
        counts: Tests, failures and skips each call reports, in call order.
        exit_codes: Exit code of each call, in call order; 0 when not given.
    """

    def __init__(self, counts: list[tuple[int, int, int]] | None = None, exit_codes: list[int] | None = None) -> None:
        """Set what each call reports.

        Args:
            counts: Tests, failures and skips per call; one passing test when not given.
            exit_codes: Exit code per call; 0 when not given.
        """
        self.calls: list[tuple[list[str], dict[str, str], Path]] = []
        self.counts = counts or []
        self.exit_codes = exit_codes or []

    def __call__(self, command: list[str], env: dict[str, str], cwd: Path) -> int:
        """Record the call and write its JUnit report.

        Args:
            command: The command to run.
            env: Extra environment variables.
            cwd: Working directory.

        Returns:
            The exit code set for this call.
        """
        index = len(self.calls)
        self.calls.append((command, env, cwd))
        tests, failures, skipped = self.counts[index] if index < len(self.counts) else (1, 0, 0)
        report = Path(command[command.index("--junitxml") + 1])
        report.write_text(JUNIT.format(tests=tests, failures=failures, skipped=skipped))
        return self.exit_codes[index] if index < len(self.exit_codes) else 0

    def runs(self) -> list[tuple[str, list[str]]]:
        """Return the groups option and the test targets of each call.

        Returns:
            One `(--dependency-groups value, targets)` pair per call.
        """
        runs = []
        for command, _env, _cwd in self.calls:
            option = next(part for part in command if part.startswith("--dependency-groups="))
            runs.append((option.partition("=")[2], [part for part in command if part.startswith("tests")]))
        return runs


def test_runs_each_pass_in_its_own_environment(tmp_path: Path) -> None:
    """Each pass syncs exactly its groups into its own environment and runs its modules."""
    root = _suite_tree(tmp_path, {"test_base.py": "", "test_data.py": '"data"', "eval/test_eval.py": '"evaluation"'})
    runner = StubRunner()

    run_suite(root, runner=runner, echo=lambda _line: None)

    first, second = runner.calls
    assert first[0][:5] == ["uv", "run", "--exact", "--group", "data"]
    assert first[0][first[0].index("-m") + 1] == "not slow"
    assert (first[1]["UV_PROJECT_ENVIRONMENT"], first[2]) == (str(root / ".venv-tests" / "data"), root)
    assert second[1]["UV_PROJECT_ENVIRONMENT"] == str(root / ".venv-tests" / "evaluation")
    assert runner.runs() == [
        ("data", ["tests/test_base.py", "tests/test_data.py"]),
        ("evaluation", ["tests/eval/test_eval.py"]),
    ]


@pytest.mark.parametrize(
    ("counts", "exit_codes", "expected_lines", "expected_code"),
    [
        (
            [(5, 0, 1), (3, 0, 0)],
            [0, 0],
            [
                "pass 1 (data): 4 passed, 0 failed, 1 skipped",
                "pass 2 (evaluation): 3 passed, 0 failed, 0 skipped",
                "overall: 7 passed, 0 failed, 1 skipped in 2 passes: ok",
            ],
            0,
        ),
        (
            [(5, 2, 0), (0, 0, 0)],
            [1, 2],
            [
                "pass 1 (data): 3 passed, 2 failed, 0 skipped",
                "pass 2 (evaluation): 0 passed, 0 failed, 0 skipped, exit code 2",
                "overall: 3 passed, 2 failed, 0 skipped in 2 passes: failed",
            ],
            1,
        ),
    ],
    ids=["green", "red"],
)
def test_reports_each_pass_and_the_overall_result(
    tmp_path: Path,
    counts: list[tuple[int, int, int]],
    exit_codes: list[int],
    expected_lines: list[str],
    expected_code: int,
) -> None:
    """One line per pass and an overall line; any failed pass makes the exit code non-zero."""
    root = _suite_tree(tmp_path, {"test_data.py": '"data"', "test_eval.py": '"evaluation"'})
    lines: list[str] = []

    code = run_suite(root, runner=StubRunner(counts, exit_codes), echo=lines.append)

    assert (lines, code) == (expected_lines, expected_code)


def test_skip_group_leaves_out_and_names_each_module_needing_it(tmp_path: Path) -> None:
    """A skipped group drops its modules from the plan and prints each with the reason."""
    root = _suite_tree(tmp_path, {"test_base.py": "", "test_plot.py": '"analysis", "corpus"'})
    runner = StubRunner()
    lines: list[str] = []

    run_suite(root, runner=runner, skip_groups=["analysis"], echo=lines.append)

    assert lines[0] == "skipped tests/test_plot.py: needs group analysis (--skip-group analysis)"
    assert runner.runs() == [("", ["tests/test_base.py"])]


@pytest.mark.parametrize(
    ("skip_groups", "pass_number", "expected"),
    [
        (
            ["analysis"],
            None,
            "overall: 2 passed, 0 failed, 0 skipped in 2 passes; 2 modules left out (--skip-group analysis): ok",
        ),
        (
            ["analysis", "evaluation"],
            1,
            "overall: 1 passed, 0 failed, 0 skipped in 1 passes; "
            "3 modules left out (--skip-group analysis --skip-group evaluation): ok",
        ),
        (
            ["corpus"],
            None,
            "overall: 2 passed, 0 failed, 0 skipped in 2 passes; 1 module left out (--skip-group corpus): ok",
        ),
    ],
    ids=["one-group", "two-groups-one-pass", "singular"],
)
def test_overall_line_counts_the_modules_left_out(
    tmp_path: Path, skip_groups: list[str], pass_number: int | None, expected: str
) -> None:
    """The overall line names how many modules the skipped groups left out, whichever passes run."""
    modules = {
        "test_base.py": "",
        "test_data.py": '"data"',
        "test_plot.py": '"analysis", "corpus"',
        "test_figure.py": '"analysis"',
        "test_eval.py": '"evaluation"',
    }
    root = _suite_tree(tmp_path, modules)
    lines: list[str] = []

    run_suite(root, runner=StubRunner(), skip_groups=skip_groups, pass_number=pass_number, echo=lines.append)

    assert lines[-1] == expected


def test_paths_limit_the_run_to_the_passes_holding_them(tmp_path: Path) -> None:
    """A node id runs only in its module's pass; a directory runs its modules in each pass."""
    root = _suite_tree(tmp_path, {"a/test_base.py": "", "a/test_eval.py": '"evaluation"', "b/test_data.py": '"data"'})
    runner = StubRunner()

    run_suite(root, runner=runner, paths=["tests/b/test_data.py::test_x", "tests/a"], echo=lambda _line: None)

    assert runner.runs() == [
        ("data", ["tests/b/test_data.py::test_x", "tests/a/test_base.py"]),
        ("evaluation", ["tests/a/test_eval.py"]),
    ]


def test_pass_number_runs_only_that_pass_under_its_plan_number(tmp_path: Path) -> None:
    """`pass_number=2` runs pass 2 alone and its summary line keeps the number 2."""
    root = _suite_tree(tmp_path, {"test_data.py": '"data"', "test_eval.py": '"evaluation"'})
    runner = StubRunner()
    lines: list[str] = []

    run_suite(root, runner=runner, pass_number=2, echo=lines.append)

    assert runner.runs() == [("evaluation", ["tests/test_eval.py"])]
    assert lines[0] == "pass 2 (evaluation): 1 passed, 0 failed, 0 skipped"


def test_rejects_a_pass_number_outside_the_plan(tmp_path: Path) -> None:
    """A pass number past the last pass stops the run before anything runs."""
    root = _suite_tree(tmp_path, {"test_data.py": '"data"', "test_eval.py": '"evaluation"'})
    with pytest.raises(ValueError, match="pass 3"):
        run_suite(root, runner=StubRunner(), pass_number=3, echo=lambda _line: None)


def test_rejects_a_path_that_matches_no_test_module(tmp_path: Path) -> None:
    """A test path outside every module stops the run and is named."""
    root = _suite_tree(tmp_path, {"test_base.py": ""})
    with pytest.raises(ValueError, match="tests/test_missing.py"):
        run_suite(root, runner=StubRunner(), paths=["tests/test_missing.py"], echo=lambda _line: None)


def test_a_pass_with_no_tests_collected_is_not_a_failure(tmp_path: Path) -> None:
    """An exit 5 from pytest with zero tests, as when -m deselects them all, leaves the run green."""
    root = _suite_tree(tmp_path, {"test_base.py": ""})
    lines: list[str] = []

    code = run_suite(root, runner=StubRunner(counts=[(0, 0, 0)], exit_codes=[5]), echo=lines.append)

    assert (code, lines[-1]) == (0, "overall: 0 passed, 0 failed, 0 skipped in 1 passes: ok")


def test_rejects_an_undeclared_test_module(tmp_path: Path) -> None:
    """A test module without a declaration stops the run and is named."""
    root = _suite_tree(tmp_path, {"test_base.py": ""})
    (root / "tests" / "test_bare.py").write_text("def test_x():\n    pass\n")
    with pytest.raises(ValueError, match="test_bare.py"):
        run_suite(root, runner=StubRunner(), echo=lambda _line: None)
