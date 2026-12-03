"""CLI over the pretraining-corpus curation pipeline.

Parses arguments and dispatches into `slm4ie.data.curate.run`, which owns the
eight stages, their sentinels and the invalidation cascade.

Two subcommands:

* `run` builds the corpus. With positional keys (e.g. `kzb solar`) it runs the
  four scoped stages (convert, language, quality, repetition) for the named
  datasets only; corpus stages never run in that mode. With `--all` it runs
  every stage for the selection: each enabled pretraining dataset in
  `extract.yaml`, minus those contained in another selected one, skipping
  sentinels that are already current. Every run first prints the selection.
  The corpus stages (exact_dedup, sentence_dedup, statistics) require `--all`:
  `--stage exact_dedup` without it is an error.
  An `--all` run warns about orphaned units (built units of datasets the
  selection does not keep); `--all --prune` deletes them before the build.
* `status` prints the selection (every catalog entry as selected or skipped
  with the reason, then the overlap warnings), then reports every unit (stage
  x dataset, or corpus stage) as current, stale with the reason, or missing,
  then every orphaned unit (a built unit of a dataset the selection does not
  keep) with its skip reason, and exits non-zero when any is stale.
  Read-only.

`--config` is required: an experiment may curate its own corpus variant, so the
shared registry is never assumed.

Examples:
    export CURATION=configs/data/curate.yaml

    # Scoped stages for two datasets; corpus stages run later.
    uv run python scripts/curate_pretraining_corpus.py run --config $CURATION kzb solar

    # Run (or resume) the full pipeline over every dataset.
    uv run python scripts/curate_pretraining_corpus.py run --config $CURATION --all

    # Re-run quality and every downstream stage.
    uv run python scripts/curate_pretraining_corpus.py run --config $CURATION --all \
        --force --stage quality

    # cpu_count // 2 workers (default is serial: 1 worker).
    uv run python scripts/curate_pretraining_corpus.py run --config $CURATION --all \
        --max-workers 0

    # Which units would the next run rebuild, and why?
    uv run python scripts/curate_pretraining_corpus.py status --config $CURATION
"""

import argparse
import logging
import sys
from pathlib import Path

from slm4ie.data.curate.run import curate
from slm4ie.data.curate.config import load_curate_config
from slm4ie.data.curate.status import ORPHANED, selection_report, status
from slm4ie.data.curate.stages import ALL_STAGE_NAMES, CORPUS_STAGES
from slm4ie.utils.cli import add_keys, validate_keys

# ===============================
# Defaults
# ===============================

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
INTERRUPTED_EXIT_CODE = 130

# ===============================
# Helper functions
# ===============================


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the arguments both subcommands share.

    Args:
        parser: Subcommand parser to extend.
    """
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the curation config, e.g. configs/data/curate.yaml.",
    )
    parser.add_argument(
        "--extract-config",
        type=Path,
        default=None,
        help="Path to extract.yaml (default: configs/data/extract.yaml).",
    )
    parser.add_argument("--input-dir", type=Path, default=None, help="Override the config's input_dir.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override the config's output_dir.")


# ===============================
# Main function
# ===============================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Optional argument list (defaults to `sys.argv`).

    Returns:
        Parsed namespace, including the selected subcommand in `command`.

    Raises:
        SystemExit: If the selection is missing, or a corpus-wide stage is
            requested for a subset of datasets.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Build the SLM4IE pretraining corpus stage-by-stage. Each stage writes a durable "
            "artifact under <output_dir>/ and a .complete sentinel; on rerun, stale stages "
            "auto-invalidate."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Build (or resume) the corpus.")
    add_keys(run_parser, "datasets", "Dataset keys to process.", "Process every dataset.")
    _add_common_arguments(run_parser)
    run_parser.add_argument(
        "--stage",
        choices=ALL_STAGE_NAMES,
        default="all",
        help="Stage to run. Default: all (skips finished stages).",
    )
    run_parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Force re-run. With --stage X: drop X's sentinel and all downstream sentinels. "
            "Without --stage: nuke <output_dir>."
        ),
    )
    run_parser.add_argument(
        "--prune",
        action="store_true",
        help=(
            "With --all: delete every orphaned unit (a built unit of a dataset the selection "
            "does not keep) before the build starts. Without it, orphans are kept and named in a warning."
        ),
    )
    run_parser.add_argument(
        "--max-workers",
        dest="workers",
        type=int,
        default=1,
        help="Parallel workers. 1=serial (default), 0=cpu_count//2, N=N.",
    )
    run_parser.add_argument(
        "--mlflow",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable/disable MLflow pretrain-build tracking (only on --all builds), overriding "
            "the config's mlflow.enabled. Default: defer to config."
        ),
    )

    status_parser = subparsers.add_parser(
        "status",
        help="Report which units are current, stale (and why) or missing; exits 1 when any is stale.",
    )
    _add_common_arguments(status_parser)

    args = parser.parse_args(argv)
    if args.command == "run":
        validate_keys(parser, args, "datasets")
        if args.datasets and args.stage in CORPUS_STAGES:
            parser.error(f"--stage {args.stage} is corpus-wide; run it with --all, not with positional dataset keys.")
        if args.prune and not args.all:
            parser.error("--prune removes units outside the selection; run it with --all, not with dataset keys.")
    return args


def main() -> None:
    """Dispatch the selected subcommand."""
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    args = parse_args()

    # report the unit status
    if args.command == "status":
        setup = load_curate_config(args.input_dir, args.output_dir, args.config, args.extract_config)
        for line in selection_report(setup):
            print(line)
        print()
        results = status(setup)
        for unit in results:
            print(f"{unit.stage:<15} {unit.dataset or '-':<28} {unit.state:<8} {unit.reason or ''}".rstrip())
        stale = sum(unit.state == "stale" for unit in results)
        orphaned = sum(unit.state == ORPHANED for unit in results)
        print(f"{len(results)} unit(s), {stale} stale, {orphaned} orphaned")
        if stale:
            raise SystemExit(1)
        return

    # build the corpus
    curate(
        datasets=args.datasets,
        run_all=args.all,
        stage=args.stage,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        force=args.force,
        prune=args.prune,
        workers=args.workers,
        pretrain_config=args.config,
        extract_config=args.extract_config,
        mlflow_enabled=args.mlflow,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(INTERRUPTED_EXIT_CODE)
