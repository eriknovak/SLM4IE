"""Argument-parsing helpers shared by the scripts in `scripts/`.

Every CLI in this repo selects work the same way (positional keys or `--all`,
and for task registry entries a named `--collection`), resolves a config path
against the project root, and writes per-key logs under
`logs/<name>/<timestamp>/`. A script that logs to MLflow can also take tags as
repeated `--tag KEY=VALUE` through `add_tags` and `parse_tags`. These helpers
own that shape so each script only declares what is genuinely its own.

Helpers only: nothing here parses `sys.argv`, exits, or defines a `main`, so
`slm4ie` stays an importable library.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from slm4ie.utils.io import find_project_root

# ===============================
# Logging
# ===============================

logger = logging.getLogger(__name__)

# ===============================
# Selection
# ===============================


def add_keys(
    parser: argparse.ArgumentParser,
    dest: str,
    item_help: str,
    all_help: str,
    collection_help: str | None = None,
) -> None:
    """Add the positional-keys / `--all` selection pair to `parser`.

    Args:
        parser: Parser to extend.
        dest: Name of the positional argument (e.g. `datasets`, `entries`).
        item_help: Help text for the positional argument.
        all_help: Help text for `--all`.
        collection_help: Help text for `--collection NAME`, a third exclusive
            choice naming a task registry collection; None leaves it out.
    """
    target = parser.add_mutually_exclusive_group()
    target.add_argument(dest, nargs="*", default=[], help=item_help)
    target.add_argument("--all", action="store_true", help=all_help)
    if collection_help is not None:
        add_collection(target, collection_help)


def add_collection(parser: argparse.ArgumentParser | argparse._MutuallyExclusiveGroup, help_text: str) -> None:
    """Add the `--collection NAME` option to `parser` or a mutually exclusive group.

    Args:
        parser: Parser or group to extend.
        help_text: Help text for the option.
    """
    parser.add_argument("--collection", default=None, metavar="NAME", help=help_text)


def validate_keys(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    dest: str,
) -> None:
    """Fail unless exactly one of the positional keys, `--all` or `--collection` was given.

    argparse accepts a `nargs="*"` positional inside a required mutually
    exclusive group even when empty, so the exclusive-or is checked by hand.

    Args:
        parser: Parser used to report the error.
        args: Parsed arguments to validate.
        dest: Name of the positional argument added by `add_keys`.

    Raises:
        SystemExit: If more than one or none of the selection forms was provided.
    """
    selected = getattr(args, dest)
    collection = getattr(args, "collection", None)
    forms = [form for form, given in ((dest, selected), ("--all", args.all), ("--collection", collection)) if given]
    if len(forms) > 1:
        parser.error(f"arguments {' and '.join(forms)} are mutually exclusive")
    if not forms:
        choices = f"{dest} --all" + (" --collection" if hasattr(args, "collection") else "")
        parser.error(f"one of the arguments {choices} is required")


def resolve_collection(
    name: str,
    collections: Mapping[str, Sequence[str]],
    answers: Callable[[str], bool] = lambda key: True,
) -> list[str]:
    """Return the entry keys of a named collection that a script answers.

    Each skipped entry is logged on one `info` line naming the entry and its
    task family, the first part of its `<task>/<dataset>` key.

    Args:
        name: The collection name.
        collections: Every declared collection mapped to its entry keys.
        answers: Tells whether the calling script can answer an entry key.

    Returns:
        The collection's keys that `answers` accepts, in the collection's order.

    Raises:
        ValueError: If no collection is declared under `name`, naming it and the declared ones.
    """
    if name not in collections:
        raise ValueError(f"unknown collection {name!r}; declared collections: {sorted(collections)}")
    keys = []
    for key in collections[name]:
        if answers(key):
            keys.append(key)
        else:
            logger.info("skipped entry=%s family=%s: this script cannot answer it", key, key.split("/", 1)[0])
    return keys


# ===============================
# Shared options
# ===============================


def add_workers(parser: argparse.ArgumentParser, help_text: str, default: int = 0) -> None:
    """Add the `--max-workers` flag to `parser`.

    Args:
        parser: Parser to extend.
        help_text: Help text describing what the workers do for this command.
        default: Worker count without the flag; 0 sizes it automatically.
    """
    parser.add_argument("--max-workers", type=int, default=default, help=help_text)


def add_tags(parser: argparse.ArgumentParser) -> None:
    """Add the repeatable `--tag KEY=VALUE` MLflow tag flag to `parser`.

    Args:
        parser: Parser to extend.
    """
    parser.add_argument(
        "--tag", action="append", default=[], metavar="KEY=VALUE", help="MLflow tag, repeatable, such as tier=scratch"
    )


def parse_tags(pairs: list[str]) -> dict[str, str]:
    """Turn the `--tag KEY=VALUE` arguments into a tag dict.

    Args:
        pairs: The raw `KEY=VALUE` strings, in the order given; a later key wins.

    Returns:
        The tags; each value is the text after the first `=`.

    Raises:
        ValueError: If a pair has no `=` or an empty key, naming the pair.
    """
    tags = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise ValueError(f"--tag takes KEY=VALUE, got {pair!r}")
        tags[key] = value
    return tags


def resolve_config(explicit: Path | None, *relative_parts: str) -> Path:
    """Return `explicit` when given, else the project-relative default path.

    Args:
        explicit: Path passed on the command line, or None.
        *relative_parts: Path segments of the default, relative to the project
            root (e.g. `"configs", "data", "datasets.yaml"`).

    Returns:
        The resolved config path.
    """
    if explicit is not None:
        return Path(explicit)
    return find_project_root().joinpath(*relative_parts)


def stamped_log_dir(name: str) -> Path:
    """Return a fresh per-run log directory under the project root.

    Args:
        name: Command name used as the log subdirectory (e.g. `download`).

    Returns:
        Path to `logs/<name>/<UTC timestamp>/`. The directory is not created;
        `run_parallel` creates it when it writes the first per-key log.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return find_project_root() / "logs" / name / stamp
