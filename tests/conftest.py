"""Root test configuration: every test module declares its dependency groups, and a pass collects only its own.

A test module declares the groups it needs with
`pytestmark = pytest.mark.dependency_groups("corpus")`; no arguments means the
base environment. `--dependency-groups=<g1,g2>` names the groups of the current
pass, and an empty value names the base pass. With the option, a module needing
a group outside the pass is left out before it is imported, whether found
in a directory or named on the command line. With or without it,
a test module that declares nothing fails the run.
"""

from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import pytest

from slm4ie.utils.suite import MARKER_NAME, TEST_MODULE_GLOB, read_declared_groups

# ===============================
# Constants
# ===============================

OPTION = "--dependency-groups"
OPTION_DEST = "dependency_groups"

# ===============================
# Collectors
# ===============================


class BadDeclarationModule(pytest.File):
    """A test module whose declaration is missing or malformed; collecting it fails without importing it."""

    def __init__(self, *, message: str, **kwargs: Any) -> None:
        """Keep the error the collection reports.

        Args:
            message: What is wrong with the declaration, naming the module.
            **kwargs: Passed on to `pytest.File`.
        """
        super().__init__(**kwargs)
        self.message = message

    def collect(self) -> list[pytest.Item]:
        """Fail the collection of the module.

        Raises:
            pytest.Collector.CollectError: Always, with the declaration error.
        """
        raise self.CollectError(self.message)


class OutsidePassModule(pytest.File):
    """A test module needing a group outside the current pass; it collects nothing and is never imported."""

    def collect(self) -> list[pytest.Item]:
        """Collect no tests from the module.

        Returns:
            An empty list.
        """
        return []


# ===============================
# Hooks
# ===============================


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the option naming the dependency groups of the current pass."""
    parser.addoption(
        OPTION,
        dest=OPTION_DEST,
        default=None,
        help="comma-separated dependency groups of this pass; empty for the base pass. "
        "Test modules needing other groups are not collected.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register the marker that declares a test module's dependency groups."""
    config.addinivalue_line("markers", f"{MARKER_NAME}(*groups): dependency groups the test module needs")


def pytest_pycollect_makemodule(module_path: Path, parent: pytest.Collector) -> pytest.File | None:
    """Stand a collector that never imports the module in for an undeclared module or one outside the pass.

    It runs for modules found in a directory and for modules named on the command
    line alike, which `pytest_ignore_collect` does not.

    Returns:
        A failing collector for an undeclared or malformed declaration, an empty one for a module
        outside the pass, or None for the default collector.
    """
    if not fnmatch(module_path.name, TEST_MODULE_GLOB):
        return None

    # an unparsable module goes to the default collector, which reports it as usual
    try:
        groups = read_declared_groups(module_path)
    except SyntaxError:
        return None
    except ValueError as error:
        return BadDeclarationModule.from_parent(parent, path=module_path, message=str(error))
    if groups is None:
        message = (
            f"{module_path} declares no {MARKER_NAME} marker; add "
            f'`pytestmark = pytest.mark.{MARKER_NAME}("<group>", ...)`, or no arguments for the base environment'
        )
        return BadDeclarationModule.from_parent(parent, path=module_path, message=message)

    # outside a pass every declared module is collected
    pass_option = parent.config.getoption(OPTION_DEST)
    if pass_option is None:
        return None
    pass_groups = {group.strip() for group in pass_option.split(",") if group.strip()}
    if not set(groups) <= pass_groups:
        return OutsidePassModule.from_parent(parent, path=module_path)
    return None
