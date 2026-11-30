"""Run the test suite as one pytest pass per conflict-free set of dependency groups.

One CLI over `slm4ie.utils.suite`. Some dependency groups conflict in
`[tool.uv] conflicts`, so no single environment holds every test's imports.
Each test module declares its groups with
`pytestmark = pytest.mark.dependency_groups(...)`, and the modules are packed
into passes whose groups can share an environment. Each pass runs in its own
environment under `.venv-tests/`, so the main `.venv` stays untouched.

    plan   list the passes with their module counts; --json emits the CI matrix
    run    run every pass, or one with --pass N; trailing test paths limit the
           run to the passes that hold them; slow tests run only with --slow

Both take --skip-group G, repeatable, which leaves out every module needing G
and prints each one with the reason; `run` also counts them on its overall
line. The exit code is 0 when every pass is green, 1 when a pass failed, and 2
for a usage or plan error (an undeclared module, an unknown pass, a path that
matches no module).

Examples:
    Run the whole suite, then only the tests under tests/finetune:

        uv run python scripts/run_test_suite.py run
        uv run python scripts/run_test_suite.py run tests/finetune

    Emit the CI matrix without the modules that need `analysis`, then run pass 2:

        uv run python scripts/run_test_suite.py plan --json --skip-group analysis
        uv run python scripts/run_test_suite.py run --pass 2 --skip-group analysis
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from slm4ie.utils.io import find_project_root
from slm4ie.utils.suite import BASE_KEY, pass_key, plan_suite, run_suite, skipped_lines

# ===============================
# Logging
# ===============================

logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

# a usage error exits 2 as argparse and pytest do, so a plan error shares it
FAILED_EXIT_CODE = 1
ERROR_EXIT_CODE = 2

# ===============================
# Helper functions
# ===============================


def _add_skip_group(parser: argparse.ArgumentParser) -> None:
    """Add the repeatable `--skip-group` flag to a subcommand.

    Args:
        parser: The subcommand parser.
    """
    parser.add_argument(
        "--skip-group",
        action="append",
        default=[],
        metavar="GROUP",
        help="Leave out every test module that needs this group, repeatable.",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Optional argument list (defaults to `sys.argv`).

    Returns:
        Parsed namespace, including the selected subcommand in `command`.

    Raises:
        SystemExit: If no subcommand is given.
    """
    parser = argparse.ArgumentParser(description="Run the test suite as one pass per conflict-free group set.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan_parser = subparsers.add_parser("plan", help="List the passes with their module counts.")
    plan_parser.add_argument("--json", action="store_true", help="Emit the passes as a GitHub Actions matrix.")
    _add_skip_group(plan_parser)

    run_parser = subparsers.add_parser("run", help="Run the passes.")
    run_parser.add_argument("paths", nargs="*", default=[], help="Test paths or node ids; default the whole suite.")
    run_parser.add_argument("--pass", dest="pass_number", type=int, default=None, help="Run only this pass (from 1).")
    run_parser.add_argument("--slow", action="store_true", help="Include the tests marked slow.")
    _add_skip_group(run_parser)

    return parser.parse_args(argv)


def _relative_to_root(path: str, root: Path) -> str:
    """Rewrite a test path or node id given from the current directory against the project root.

    Args:
        path: Test path or node id as typed.
        root: Project root.

    Returns:
        The same target, its file part relative to `root`.
    """
    file_part, separator, node = path.partition("::")
    return f"{os.path.relpath(Path(file_part).resolve(), root)}{separator}{node}"


def _plan(args: argparse.Namespace) -> int:
    """List the passes, as text or as the CI matrix.

    Args:
        args: Parsed arguments for the `plan` subcommand.

    Returns:
        Process exit code.
    """
    try:
        plan = plan_suite(find_project_root(), args.skip_group)
    except ValueError as exc:
        logger.error("%s", exc)
        return ERROR_EXIT_CODE

    # keep stdout pure JSON for the matrix
    for line in skipped_lines(plan):
        print(line, file=sys.stderr if args.json else sys.stdout)
    if args.json:
        include = [
            {"pass": number, "key": pass_key(suite_pass.groups), "groups": ",".join(suite_pass.groups)}
            for number, suite_pass in enumerate(plan.passes, start=1)
        ]
        print(json.dumps({"include": include}))
        return 0
    for number, suite_pass in enumerate(plan.passes, start=1):
        print(f"pass {number} ({', '.join(suite_pass.groups) or BASE_KEY}): {len(suite_pass.modules)} modules")
    return 0


def _run(args: argparse.Namespace) -> int:
    """Run the selected passes.

    Args:
        args: Parsed arguments for the `run` subcommand.

    Returns:
        Process exit code.
    """
    root = find_project_root()
    try:
        code = run_suite(
            root,
            paths=[_relative_to_root(path, root) for path in args.paths],
            skip_groups=args.skip_group,
            pass_number=args.pass_number,
            slow=args.slow,
        )
    except ValueError as exc:
        logger.error("%s", exc)
        return ERROR_EXIT_CODE
    return FAILED_EXIT_CODE if code else 0


# ===============================
# Main function
# ===============================


def main() -> None:
    """Dispatch the selected subcommand."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    handlers = {"plan": _plan, "run": _run}
    sys.exit(handlers[args.command](args))


if __name__ == "__main__":
    main()
