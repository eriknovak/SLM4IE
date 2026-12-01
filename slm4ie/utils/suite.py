"""Plan the test suite as one pytest pass per conflict-free set of dependency groups.

Each test module declares the dependency groups it needs in one module-level
line, `pytestmark = pytest.mark.dependency_groups("corpus", "analysis")`; no
arguments means the base environment. The declaration is read from source,
never by importing the module, because importing is what fails in an
environment that lacks the groups. `run_suite` runs each pass with
`uv run --exact` in its own environment under `.venv-tests/`, so the main
`.venv` stays untouched. Standard library only, so it runs in the base
environment.
"""

import ast
import os
import subprocess
import tempfile
import tomllib
import xml.etree.ElementTree as ElementTree
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeIs

# ===============================
# Constants
# ===============================

MARKER_NAME = "dependency_groups"
MARK_VARIABLE = "pytestmark"
MARK_NAMESPACE = "mark"
TESTS_DIR = "tests"
PYPROJECT_FILE = "pyproject.toml"
TEST_MODULE_GLOB = "test_*.py"
ENVIRONMENTS_DIR = ".venv-tests"
BASE_KEY = "base"
SLOW_FILTER = "not slow"
# pytest exits 5 when nothing is collected, as when -m deselects every test
NO_TESTS_EXIT_CODE = 5

Runner = Callable[[list[str], dict[str, str], Path], int]

# ===============================
# Main functions
# ===============================


@dataclass(frozen=True)
class Pass:
    """One pytest run in one environment.

    Attributes:
        groups: Sorted dependency groups the pass installs; empty for base.
        modules: Sorted test modules the pass runs.
    """

    groups: tuple[str, ...]
    modules: tuple[Path, ...]


@dataclass(frozen=True)
class SuitePlan:
    """The passes of a suite run and the modules left out of it.

    Attributes:
        passes: The passes in run order.
        skipped: Modules left out, each with the skipped groups it needs.
    """

    passes: tuple[Pass, ...]
    skipped: Mapping[Path, tuple[str, ...]]


@dataclass(frozen=True)
class _PassResult:
    """What one pass reported.

    Attributes:
        passed: Tests that passed.
        failed: Tests that failed or errored.
        skipped: Tests that were skipped.
        exit_code: Exit code of the pass's command.
    """

    passed: int
    failed: int
    skipped: int
    exit_code: int

    @property
    def is_failed(self) -> bool:
        """Tell whether the pass failed: a failed test, or a non-zero exit other than nothing collected."""
        return self.failed > 0 or self.exit_code not in (0, NO_TESTS_EXIT_CODE)


def read_declared_groups(path: Path) -> tuple[str, ...] | None:
    """Read the dependency groups a test module declares, without importing it.

    The declaration is a module-level `pytestmark` assignment holding a
    `dependency_groups` marker, alone or inside a list.

    Args:
        path: Test module to read.

    Returns:
        The declared groups, sorted and unique; an empty tuple when the module
        declares the base environment; `None` when it declares nothing.

    Raises:
        ValueError: If a marker argument is not a string literal.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    # the last module-level assignment wins, as at import time
    declared = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == MARK_VARIABLE for target in node.targets
        ):
            declared = _groups_in_value(node.value, path)
    return declared


def read_conflicts(pyproject: Path) -> list[frozenset[str]]:
    """Read the conflicting dependency groups from `[tool.uv] conflicts`.

    Entries that name extras or packages rather than groups are left out,
    because a test pass installs groups only.

    Args:
        pyproject: Path to the project's `pyproject.toml`.

    Returns:
        One set per conflict entry; no two groups of a set may share a pass.
    """
    with pyproject.open("rb") as file:
        config = tomllib.load(file)

    entries = config.get("tool", {}).get("uv", {}).get("conflicts", [])
    return [frozenset(item["group"] for item in entry if "group" in item) for entry in entries]


def plan_passes(module_groups: Mapping[Path, Iterable[str]], conflicts: Iterable[frozenset[str]]) -> list[Pass]:
    """Pack test modules into passes whose groups hold no conflicting pair.

    Distinct group sets are placed greedily, base first and then in sorted
    order, each into the first pass it fits, so the plan does not depend on
    the order of `module_groups`.

    Args:
        module_groups: Declared groups of each test module.
        conflicts: Sets of groups that may not share an environment.

    Returns:
        The passes in run order; every module lands in exactly one.

    Raises:
        ValueError: If a module's own groups conflict, so no pass can hold it.
    """
    conflicts = list(conflicts)
    by_set: dict[tuple[str, ...], list[Path]] = {}
    for module, groups in module_groups.items():
        by_set.setdefault(tuple(sorted(set(groups))), []).append(module)

    # refuse a module that no environment can satisfy
    for group_set, modules in by_set.items():
        if _has_conflict(set(group_set), conflicts):
            raise ValueError(f"test module {sorted(modules)[0]} needs conflicting groups {list(group_set)}")

    # place each group set in the first pass it fits
    pass_groups: list[set[str]] = []
    pass_modules: list[list[Path]] = []
    for group_set in sorted(by_set):
        fits = (i for i, groups in enumerate(pass_groups) if not _has_conflict(groups | set(group_set), conflicts))
        index = next(fits, None)
        if index is None:
            pass_groups.append(set())
            pass_modules.append([])
            index = len(pass_groups) - 1
        pass_groups[index] |= set(group_set)
        pass_modules[index].extend(by_set[group_set])

    return [
        Pass(groups=tuple(sorted(groups)), modules=tuple(sorted(modules)))
        for groups, modules in zip(pass_groups, pass_modules, strict=True)
    ]


def pass_key(groups: Sequence[str]) -> str:
    """Name a pass by its groups, for its environment directory and the CI matrix.

    Args:
        groups: Sorted groups of the pass.

    Returns:
        The groups joined by `-`, or `base` for none.
    """
    return "-".join(groups) or BASE_KEY


def plan_suite(root: Path, skip_groups: Iterable[str] = ()) -> SuitePlan:
    """Plan the passes for every test module of a project.

    Args:
        root: Project root holding `pyproject.toml` and `tests/`.
        skip_groups: Groups whose modules are left out of the plan.

    Returns:
        The passes over the remaining modules, and the modules left out.

    Raises:
        ValueError: If a test module declares no groups, naming every such module.
    """
    module_groups = {
        module.relative_to(root): read_declared_groups(module)
        for module in sorted((root / TESTS_DIR).rglob(TEST_MODULE_GLOB))
    }
    undeclared = [str(module) for module, groups in module_groups.items() if groups is None]
    if undeclared:
        raise ValueError(f"test modules declare no {MARKER_NAME} marker: {', '.join(undeclared)}")

    # leave out every module that needs a skipped group
    skip = set(skip_groups)
    skipped = {
        module: tuple(sorted(skip & set(groups))) for module, groups in module_groups.items() if skip & set(groups)
    }
    kept = {module: groups for module, groups in module_groups.items() if module not in skipped}

    passes = plan_passes(kept, read_conflicts(root / PYPROJECT_FILE))
    return SuitePlan(passes=tuple(passes), skipped=skipped)


def skipped_lines(plan: SuitePlan) -> list[str]:
    """Describe each module a plan leaves out, with the reason.

    Args:
        plan: The suite plan.

    Returns:
        One line per skipped module, in path order.
    """
    return [
        f"skipped {module}: needs group {', '.join(groups)} ({' '.join(f'--skip-group {g}' for g in groups)})"
        for module, groups in sorted(plan.skipped.items())
    ]


def run_command(command: list[str], env: dict[str, str], cwd: Path) -> int:
    """Run a command with extra environment variables, streaming its output.

    Args:
        command: The command and its arguments.
        env: Variables set on top of the current environment.
        cwd: Working directory.

    Returns:
        The command's exit code.
    """
    return subprocess.run(command, env={**os.environ, **env}, cwd=cwd, check=False).returncode


def run_suite(
    root: Path,
    *,
    runner: Runner = run_command,
    paths: Sequence[str] = (),
    skip_groups: Iterable[str] = (),
    pass_number: int | None = None,
    slow: bool = False,
    echo: Callable[[str], None] = print,
) -> int:
    """Run the test suite as one pytest pass per conflict-free set of groups.

    Each pass runs `uv run --exact --group <g>... pytest` in its own
    environment under `.venv-tests/`, on its own modules only. Counts come
    from the JUnit report of each pass.

    Args:
        root: Project root holding `pyproject.toml` and `tests/`.
        runner: Runs one command; `run_command` by default.
        paths: Test paths or node ids relative to `root`; each pass runs the
            ones among its modules, and a pass holding none is not run.
        skip_groups: Groups whose modules are left out; each module is printed and
            the overall line counts them.
        pass_number: Run only this pass, numbered from 1 as in the plan.
        slow: Include the tests marked `slow`.
        echo: Prints one line of the summary.

    Returns:
        0 when every pass ran green, 1 otherwise.

    Raises:
        ValueError: If a module is undeclared, `pass_number` is not in the
            plan, or a path matches no test module.
    """
    plan = plan_suite(root, skip_groups)
    for line in skipped_lines(plan):
        echo(line)

    # pick the passes to run, numbered as in the full plan
    numbered = list(enumerate(plan.passes, start=1))
    if pass_number is not None:
        if not 1 <= pass_number <= len(numbered):
            raise ValueError(f"pass {pass_number} is not in the plan, which has {len(numbered)} passes")
        numbered = [numbered[pass_number - 1]]
    known = [module for suite_pass in plan.passes for module in suite_pass.modules] + list(plan.skipped)
    unmatched = [path for path in paths if not _targets(known, [path])]
    if unmatched:
        raise ValueError(f"test paths match no test module: {', '.join(unmatched)}")

    # run each pass on its share of the selection
    results = []
    with tempfile.TemporaryDirectory() as reports:
        for number, suite_pass in numbered:
            targets = _targets(suite_pass.modules, paths)
            if not targets:
                continue
            result = _run_pass(suite_pass.groups, targets, root, Path(reports) / f"pass-{number}.xml", runner, slow)
            line = f"pass {number} ({', '.join(suite_pass.groups) or BASE_KEY}): "
            line += f"{result.passed} passed, {result.failed} failed, {result.skipped} skipped"
            if result.is_failed and result.failed == 0:
                line += f", exit code {result.exit_code}"
            echo(line)
            results.append(result)

    # summarise the run
    is_failed = any(result.is_failed for result in results)
    passed = sum(result.passed for result in results)
    failed = sum(result.failed for result in results)
    skipped = sum(result.skipped for result in results)
    status = "failed" if is_failed else "ok"
    left_out = ""
    if plan.skipped:
        groups = sorted({group for module_groups in plan.skipped.values() for group in module_groups})
        noun = "module" if len(plan.skipped) == 1 else "modules"
        flags = " ".join(f"--skip-group {group}" for group in groups)
        left_out = f"; {len(plan.skipped)} {noun} left out ({flags})"
    echo(f"overall: {passed} passed, {failed} failed, {skipped} skipped in {len(results)} passes{left_out}: {status}")
    return 1 if is_failed else 0


# ===============================
# Helper functions
# ===============================


def _groups_in_value(value: ast.expr, path: Path) -> tuple[str, ...] | None:
    """Find the `dependency_groups` marker in a `pytestmark` value.

    Args:
        value: Right-hand side of the `pytestmark` assignment.
        path: Module being read, named in errors.

    Returns:
        The marker's groups, sorted and unique, or `None` without the marker.

    Raises:
        ValueError: If a marker argument is not a string literal.
    """
    candidates = value.elts if isinstance(value, ast.List | ast.Tuple) else [value]
    for candidate in candidates:
        if not _is_groups_marker(candidate):
            continue
        groups = []
        for argument in candidate.args:
            if not (isinstance(argument, ast.Constant) and isinstance(argument.value, str)):
                raise ValueError(
                    f"{path}:{argument.lineno}: {MARKER_NAME} takes string literals, got {ast.unparse(argument)}"
                )
            groups.append(argument.value)
        return tuple(sorted(set(groups)))
    return None


def _is_groups_marker(node: ast.expr) -> TypeIs[ast.Call]:
    """Tell whether a node is a `pytest.mark.dependency_groups(...)` or `mark.dependency_groups(...)` call.

    Args:
        node: Expression to test.

    Returns:
        True for a call of the marker.
    """
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == MARKER_NAME):
        return False
    owner = node.func.value
    return (isinstance(owner, ast.Attribute) and owner.attr == MARK_NAMESPACE) or (
        isinstance(owner, ast.Name) and owner.id == MARK_NAMESPACE
    )


def _has_conflict(groups: set[str], conflicts: Iterable[frozenset[str]]) -> bool:
    """Tell whether a set of groups holds two members of one conflict set.

    Args:
        groups: Groups one environment would install.
        conflicts: Sets of groups that may not share an environment.

    Returns:
        True when some conflict set has two or more members in `groups`.
    """
    return any(len(groups & conflict) > 1 for conflict in conflicts)


def _targets(modules: Sequence[Path], paths: Sequence[str]) -> list[str]:
    """Select the pytest targets among some modules that a list of paths names.

    A path naming a module, or a node id inside it, is kept as given; a
    directory stands for each of the modules under it; no paths at all
    stand for every module.

    Args:
        modules: Test modules relative to the project root.
        paths: Test paths or node ids relative to the project root.

    Returns:
        The targets in path order, without repeats.
    """
    if not paths:
        return [str(module) for module in modules]
    targets: list[str] = []
    for path in paths:
        file_part, separator, node = path.partition("::")
        file_path = Path(file_part)
        for module in modules:
            if module == file_path:
                target = f"{module}{separator}{node}"
            elif file_path in module.parents:
                target = str(module)
            else:
                continue
            if target not in targets:
                targets.append(target)
    return targets


def _run_pass(
    groups: Sequence[str], targets: Sequence[str], root: Path, report: Path, runner: Runner, slow: bool
) -> _PassResult:
    """Run one pass with `uv run --exact` in its own environment and read its counts.

    Args:
        groups: Groups the pass installs.
        targets: Test modules or node ids to run.
        root: Project root, the working directory.
        report: Where pytest writes its JUnit report.
        runner: Runs the command.
        slow: Include the tests marked `slow`.

    Returns:
        The pass's counts and exit code.
    """
    # build the command
    command = ["uv", "run", "--exact"]
    for group in groups:
        command += ["--group", group]
    command += ["pytest", f"--dependency-groups={','.join(groups)}", "--junitxml", str(report)]
    if not slow:
        command += ["-m", SLOW_FILTER]
    command += targets

    env = {"UV_PROJECT_ENVIRONMENT": str(root / ENVIRONMENTS_DIR / pass_key(groups))}
    exit_code = runner(command, env, root)

    # read the counts; a missing report, as when the sync failed, counts as nothing run
    tests = failed = skipped = 0
    if report.exists():
        for suite in ElementTree.parse(report).getroot().iter("testsuite"):
            tests += int(suite.get("tests", 0))
            failed += int(suite.get("failures", 0)) + int(suite.get("errors", 0))
            skipped += int(suite.get("skipped", 0))
    return _PassResult(passed=tests - failed - skipped, failed=failed, skipped=skipped, exit_code=exit_code)
