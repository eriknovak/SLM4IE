"""Tests for the root `tests/conftest.py`: group declarations and per-pass collection."""

from pathlib import Path

import pytest

# pytester loads with this module only, so the rest of the suite runs without it
pytest_plugins = ["pytester"]

pytestmark = pytest.mark.dependency_groups()

# ===============================
# Test Data
# ===============================

ROOT_CONFTEST = Path(__file__).with_name("conftest.py")

BASE_MODULE = """
import pytest

pytestmark = pytest.mark.dependency_groups()

def test_base():
    pass
"""

CORPUS_MODULE = """
import pytest

pytestmark = [pytest.mark.dependency_groups("corpus")]

def test_corpus():
    pass
"""

# imports a package no environment holds, so collecting it is an error
EVALUATION_MODULE = """
import pytest
import package_missing_from_every_environment

pytestmark = pytest.mark.dependency_groups("evaluation")

def test_evaluation():
    pass
"""

UNDECLARED_MODULE = """
def test_undeclared():
    pass
"""

MALFORMED_MODULE = """
import pytest

GROUP = "corpus"
pytestmark = pytest.mark.dependency_groups(GROUP)

def test_malformed():
    pass
"""

UNPARSABLE_MODULE = """
import pytest

pytestmark = pytest.mark.dependency_groups(

def test_unparsable():
    pass
"""

# ===============================
# Fixtures
# ===============================


@pytest.fixture
def fixture_tree(pytester: pytest.Pytester) -> pytest.Pytester:
    """Lay out the root conftest beside a base, a corpus and an unimportable evaluation module."""
    pytester.makeconftest(ROOT_CONFTEST.read_text(encoding="utf-8"))
    pytester.makepyfile(test_base=BASE_MODULE, test_corpus=CORPUS_MODULE, test_evaluation=EVALUATION_MODULE)
    return pytester


# ===============================
# Tests
# ===============================


@pytest.mark.parametrize(
    ("arguments", "outcomes"),
    [
        (["--dependency-groups="], {"passed": 1}),
        (["--dependency-groups=corpus"], {"passed": 2}),
        (["--dependency-groups=", "test_base.py", "test_evaluation.py"], {"passed": 1}),
        ([], {"errors": 1}),
    ],
    ids=["base-pass", "corpus-pass", "base-pass-named-modules", "no-option"],
)
def test_pass_collects_only_its_modules(
    fixture_tree: pytest.Pytester, arguments: list[str], outcomes: dict[str, int]
) -> None:
    """A pass leaves out modules outside its groups before import; without the option all are imported."""
    result = fixture_tree.runpytest(*arguments)

    result.assert_outcomes(**outcomes)


@pytest.mark.parametrize("arguments", [["--dependency-groups="], []], ids=["base-pass", "no-option"])
def test_undeclared_module_fails_naming_it(fixture_tree: pytest.Pytester, arguments: list[str]) -> None:
    """A test module without a declaration fails the run, and the error names the module."""
    fixture_tree.makepyfile(test_undeclared=UNDECLARED_MODULE)

    result = fixture_tree.runpytest(*arguments)

    assert result.ret != pytest.ExitCode.OK
    result.stdout.fnmatch_lines(["*test_undeclared.py*declares no dependency_groups marker*"])


@pytest.mark.parametrize("arguments", [["--dependency-groups="], []], ids=["base-pass", "no-option"])
@pytest.mark.parametrize(
    ("module", "error"),
    [
        (MALFORMED_MODULE, "*test_broken.py:4: dependency_groups takes string literals, got GROUP*"),
        (UNPARSABLE_MODULE, "*ERROR collecting test_broken.py*"),
    ],
    ids=["malformed-marker", "unparsable"],
)
def test_broken_module_fails_alone(
    fixture_tree: pytest.Pytester, module: str, error: str, arguments: list[str]
) -> None:
    """A module whose declaration cannot be read fails naming itself, and a named sibling still runs."""
    fixture_tree.makepyfile(test_broken=module)

    # go on past the collection error, so the sibling's outcome shows
    result = fixture_tree.runpytest(*arguments, "--continue-on-collection-errors", "test_base.py", "test_broken.py")

    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines([error])
