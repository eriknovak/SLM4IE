"""Prepare the shared data: download, extract, curate and convert the datasets.

One subcommand per step of the pipeline, each over its package in `slm4ie.data`:

    download      raw/<key>/...                     from configs/data/datasets.yaml
    extract       extracted/<key>.jsonl             from configs/data/datasets.yaml
    curate        curated/<stage>/<key>/...         from configs/data/curate.yaml
    tasks         tasks/<task>/<dataset>/<split>    from configs/data/tasks.yaml
    lexicons      lexicons/<dataset>.jsonl.gz       from configs/data/lexicons.yaml
    pretokenize   pretokenized/<corpus>/<tokenizer>-<length>/  from configs/data/pretokenize.yaml

`curate` builds the corpus stage by stage and reruns only stale units. With keys
it runs the per-dataset stages of those datasets; with `--all` it runs every
stage over the selection: each enabled pretraining dataset, minus those
contained in another selected one.

Args:
    keys: Dataset keys to process (`tasks`, `pretokenize`: entry keys, e.g. `ner/ssj500k`).
    --all: Process everything the settings file declares.
    --config: Settings file to read instead of the one named above.
    --force: Redo finished outputs. `curate` needs --stage and drops that stage and all later ones.
    --max-workers: Parallel workers (0 = auto, 1 = serial).
    --mlflow, --no-mlflow: [extract, curate, tasks] Override the settings file's MLflow tracking.
    --only-benchmarks: [download] Keep only benchmarks and lexicons.
    --exclude-benchmarks: [download] Keep only pretraining datasets.
    --stage: [curate] Run one stage instead of all of them.
    --prune: [curate] Delete built units of datasets the selection does not keep.
    --status: [curate] Report which units are current, stale or missing, and build nothing.
    --check: [pretokenize] Verify finished outputs against their manifest, and build nothing.
    --collection: [tasks] Process a named collection of the task registry.
    --variant: [tasks] SuperGLUE-SL variant to read.

Example:
    uv run --group data python scripts/prepare_datasets.py download --all
    uv run --group data python scripts/prepare_datasets.py extract kzb solar
    uv run --group corpus python scripts/prepare_datasets.py curate --all --max-workers 0
    uv run --group corpus python scripts/prepare_datasets.py curate --status
    uv run --group data python scripts/prepare_datasets.py tasks --collection slovene_benchmark
    uv run --group data python scripts/prepare_datasets.py lexicons --all
    uv run --group pretokenize python scripts/prepare_datasets.py pretokenize --all
    uv run --group pretokenize python scripts/prepare_datasets.py pretokenize --all --check
"""

import argparse
import logging
import sys
from pathlib import Path

from slm4ie.data.curate.config import load_curate_config
from slm4ie.data.curate.run import curate
from slm4ie.data.curate.stages import ALL_STAGE_NAMES, CORPUS_STAGES
from slm4ie.data.curate.status import ORPHANED, selection_report, status
from slm4ie.data.download.run import download_datasets
from slm4ie.data.extract.run import extract_datasets
from slm4ie.data.lexicons.run import convert_lexicons
from slm4ie.data.pretokenize import check_pretokenized, load_pretokenize_config, run_pretokenize
from slm4ie.data.tasks.config import load_tasks_config
from slm4ie.data.tasks.converters import CONVERTERS
from slm4ie.data.tasks.converters.superglue import DEFAULT_VARIANT, VARIANT_ZIPS
from slm4ie.data.tasks.run import convert_tasks
from slm4ie.utils.cli import (
    add_keys,
    add_workers,
    resolve_collection,
    resolve_config,
    stamped_log_dir,
    validate_keys,
)
from slm4ie.utils.parallel import configure_script_logging

# ===============================
# Logging
# ===============================

logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

ERROR_EXIT_CODE = 1
FAILED_EXIT_CODE = 2
INTERRUPTED_EXIT_CODE = 130

# ===============================
# Helper functions
# ===============================


def _add_download_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the `download` subcommand.

    Args:
        subparsers: The subparser registry to extend.
    """
    parser = subparsers.add_parser("download", help="Download raw datasets from their sources.")
    add_keys(
        parser,
        "datasets",
        "Dataset keys to download. Use --all for the full catalog.",
        "Download every dataset declared in the config.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to the dataset catalog YAML.")
    parser.add_argument("--force", action="store_true", help="Re-download even if output exists.")
    role = parser.add_mutually_exclusive_group()
    role.add_argument(
        "--only-benchmarks",
        action="store_true",
        help="Restrict selection to non-pretraining datasets (`role: benchmark` or `role: lexicon`).",
    )
    role.add_argument(
        "--exclude-benchmarks",
        action="store_true",
        help="Keep only pretraining datasets (`role: pretrain`) in the selection.",
    )
    add_workers(
        parser,
        "Datasets downloaded in parallel. 0=auto (min(4, n_datasets), polite to remote servers), 1=serial, N=N threads.",
    )


def _add_extract_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the `extract` subcommand.

    Args:
        subparsers: The subparser registry to extend.
    """
    parser = subparsers.add_parser("extract", help="Normalize raw downloads into unified JSONL.")
    add_keys(
        parser,
        "datasets",
        "Dataset keys to extract (e.g. 'kzb gigafida').",
        "Extract every dataset declared in the config.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to the dataset catalog YAML.")
    parser.add_argument("--force", action="store_true", help="Re-extract even if the output already exists.")
    parser.add_argument(
        "--mlflow",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable MLflow extraction tracking, overriding the config. Default: defer to config.",
    )
    add_workers(
        parser,
        (
            "Shard workers used WITHIN each dataset (datasets run sequentially). 0=auto (by cores, files and memory), "
            "1=parse every file in this process, N=N worker processes. Only datasets with enough input "
            "files are sharded."
        ),
    )


def _add_curate_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the `curate` subcommand.

    Args:
        subparsers: The subparser registry to extend.
    """
    parser = subparsers.add_parser("curate", help="Build (or resume) the corpus, stage by stage.")
    add_keys(
        parser,
        "datasets",
        "Dataset keys to run the per-dataset stages of.",
        "Run every stage over the selected datasets.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to the curation config YAML.")
    parser.add_argument(
        "--status",
        action="store_true",
        help="Report which units are current, stale (and why) or missing, and build nothing; exits 1 when any is stale.",
    )
    parser.add_argument(
        "--stage",
        choices=ALL_STAGE_NAMES,
        default="all",
        help="Stage to run. Default: all (skips finished stages).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="With --stage: delete the output of that stage and all later ones, then run the stage.",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help=(
            "With --all: delete every orphaned unit (a built unit of a dataset the selection "
            "does not keep) before the build starts. Without it, orphans are kept and named in a warning."
        ),
    )
    parser.add_argument(
        "--mlflow",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable MLflow tracking of an --all build, overriding the config. Default: defer to config.",
    )
    add_workers(parser, "Parallel workers. 1=serial (default), 0=cpu_count//2, N=N.", default=1)


def _add_tasks_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the `tasks` subcommand.

    Args:
        subparsers: The subparser registry to extend.
    """
    parser = subparsers.add_parser("tasks", help="Convert task datasets into per-split JSONL.")
    add_keys(
        parser,
        "entries",
        "Entry keys to process, e.g. 'ner/ssj500k'.",
        "Process every entry declared in tasks.yaml.",
        collection_help="Process the entries of a collection declared in tasks.yaml, e.g. 'slovene_benchmark'.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to tasks.yaml.")
    parser.add_argument("--force", action="store_true", help="Re-derive outputs even when every split exists.")
    parser.add_argument(
        "--mlflow",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable MLflow per-dataset tracking, overriding tasks.yaml. Default: defer to config.",
    )
    parser.add_argument(
        "--variant",
        choices=tuple(VARIANT_ZIPS),
        default=DEFAULT_VARIANT,
        help=f"SuperGLUE-SL variant to read; ignored by other families (default: {DEFAULT_VARIANT}).",
    )
    add_workers(parser, "Entries processed in parallel. 0=auto (by cores, items and memory), 1=serial, N=N workers.")


def _add_lexicons_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the `lexicons` subcommand.

    Args:
        subparsers: The subparser registry to extend.
    """
    parser = subparsers.add_parser("lexicons", help="Convert tokenizer-evaluation lexicons into JSONL.")
    add_keys(
        parser,
        "datasets",
        "Dataset keys to convert (subset of lexicons.yaml's `datasets`).",
        "Convert every dataset declared in lexicons.yaml.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to lexicons.yaml.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing <key>.jsonl.gz outputs.")
    add_workers(parser, "Datasets processed in parallel. 0=auto (by cores, items and memory), 1=serial, N=N workers.")


def _add_pretokenize_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the `pretokenize` subcommand.

    Args:
        subparsers: The subparser registry to extend.
    """
    parser = subparsers.add_parser("pretokenize", help="Tokenize the curated corpus for other projects.")
    add_keys(
        parser,
        "entries",
        "Entry keys to convert, e.g. 'sentence-dedup-looser/bpe-32000-modernbert-1024'.",
        "Convert every entry declared in pretokenize.yaml.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to pretokenize.yaml.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the finished outputs against their manifest, and build nothing; exits 2 when one has a problem.",
    )
    parser.add_argument("--force", action="store_true", help="Convert from scratch, replacing existing output.")
    add_workers(
        parser, "Input shards converted in parallel. 0=auto (by cores, items and memory), 1=serial, N=N workers."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Optional argument list (defaults to `sys.argv`).

    Returns:
        Parsed namespace, including the selected subcommand in `command`.

    Raises:
        SystemExit: If the selection is missing or invalid, or a corpus-wide
            curation stage is requested for a subset of datasets.
    """
    parser = argparse.ArgumentParser(
        description="Prepare the shared data: download, extract, curate and convert the datasets.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_download_parser(subparsers)
    _add_extract_parser(subparsers)
    _add_curate_parser(subparsers)
    _add_tasks_parser(subparsers)
    _add_lexicons_parser(subparsers)
    _add_pretokenize_parser(subparsers)

    args = parser.parse_args(argv)
    if args.command == "curate" and args.status:
        if args.datasets or args.all:
            parser.error("--status reports every unit; give it no dataset keys and no --all")
        return args

    # check the selection
    dest = "entries" if args.command in ("tasks", "pretokenize") else "datasets"
    validate_keys(parser, args, dest)
    if args.command == "curate":
        if args.datasets and args.stage in CORPUS_STAGES:
            parser.error(f"--stage {args.stage} is corpus-wide; run it with --all, not with dataset keys.")
        if args.force and args.stage == "all":
            parser.error("--force deletes built output; name the first stage to redo with --stage.")
        if args.prune and not args.all:
            parser.error("--prune removes units outside the selection; run it with --all, not with dataset keys.")
    return args


def _run_download(args: argparse.Namespace) -> int:
    """Download the selected datasets.

    Args:
        args: Parsed arguments for the `download` subcommand.

    Returns:
        Process exit code.
    """
    config_path = resolve_config(args.config, "configs", "data", "datasets.yaml")
    configure_script_logging(parallel=args.max_workers > 1, console_level=logging.WARNING)
    log_dir = stamped_log_dir("download")
    print(f"Logs: {log_dir}", file=sys.stderr)

    # download the datasets
    try:
        download_datasets(
            config_path=config_path,
            dataset_keys=None if args.all else args.datasets,
            force=args.force,
            only_benchmarks=args.only_benchmarks,
            exclude_benchmarks=args.exclude_benchmarks,
            max_workers=args.max_workers,
            log_dir=log_dir,
        )
    except Exception as exc:
        logger.error("Download failed: %s", exc)
        return ERROR_EXIT_CODE
    return 0


def _run_extract(args: argparse.Namespace) -> int:
    """Extract the selected datasets to unified JSONL.

    Args:
        args: Parsed arguments for the `extract` subcommand.

    Returns:
        Process exit code.
    """
    config_path = resolve_config(args.config, "configs", "data", "datasets.yaml")
    configure_script_logging(parallel=args.max_workers > 1, console_level=logging.WARNING)
    log_dir = stamped_log_dir("extract")
    print(f"Logs: {log_dir}", file=sys.stderr)

    # extract the datasets
    try:
        extract_datasets(
            config_path=config_path,
            dataset_keys=None if args.all else args.datasets,
            force=args.force,
            max_workers=args.max_workers,
            log_dir=log_dir,
            mlflow_enabled=args.mlflow,
        )
    except Exception as exc:
        logger.error("Extraction failed: %s", exc)
        return ERROR_EXIT_CODE
    return 0


def _run_curate(args: argparse.Namespace) -> int:
    """Build the corpus, or report where it stands.

    Args:
        args: Parsed arguments for the `curate` subcommand.

    Returns:
        Process exit code.
    """
    config_path = resolve_config(args.config, "configs", "data", "curate.yaml")
    configure_script_logging(parallel=False)

    # report the selection and every unit, and build nothing
    if args.status:
        setup = load_curate_config(config_path)
        for line in selection_report(setup):
            print(line)
        print()
        units = status(setup)
        for unit in units:
            print(f"{unit.stage:<15} {unit.dataset or '-':<28} {unit.state:<8} {unit.reason or ''}".rstrip())
        stale = sum(unit.state == "stale" for unit in units)
        orphaned = sum(unit.state == ORPHANED for unit in units)
        print(f"{len(units)} unit(s), {stale} stale, {orphaned} orphaned")
        return ERROR_EXIT_CODE if stale else 0

    # build the corpus
    curate(
        datasets=args.datasets,
        run_all=args.all,
        stage=args.stage,
        force=args.force,
        prune=args.prune,
        workers=args.max_workers,
        curate_config=config_path,
        mlflow_enabled=args.mlflow,
    )
    return 0


def _run_tasks(args: argparse.Namespace) -> int:
    """Convert the selected task-registry entries.

    Args:
        args: Parsed arguments for the `tasks` subcommand.

    Returns:
        Process exit code.
    """
    config_path = resolve_config(args.config, "configs", "data", "tasks.yaml")
    # set up logging first, so the collection's skip lines reach the console
    configure_script_logging(parallel=False)

    # resolve a collection to the entries a registered converter reads
    entry_keys = None if args.all else args.entries
    if args.collection:
        try:
            registry = load_tasks_config(config_path)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            logger.error("%s", exc.args[0] if exc.args else exc)
            return ERROR_EXIT_CODE
        converter_of = {entry.key: entry.converter for entry in registry.entries}
        registered = set(CONVERTERS)
        try:
            entry_keys = resolve_collection(
                args.collection, registry.collections, answers=lambda key: converter_of[key] in registered
            )
        except ValueError as exc:
            logger.error("%s", exc)
            return ERROR_EXIT_CODE

    # convert the task entries
    try:
        summary = convert_tasks(
            config_path=config_path,
            entry_keys=entry_keys,
            force=args.force,
            mlflow_enabled=args.mlflow,
            max_workers=args.max_workers,
            options={"variant": args.variant},
        )
    except KeyError as exc:
        # print the message itself: str(KeyError) wraps it in quotes
        logger.error("%s", exc.args[0] if exc.args else exc)
        return ERROR_EXIT_CODE
    return FAILED_EXIT_CODE if summary.failed else 0


def _run_lexicons(args: argparse.Namespace) -> int:
    """Convert the selected tokenizer-evaluation datasets.

    Args:
        args: Parsed arguments for the `lexicons` subcommand.

    Returns:
        Process exit code.
    """
    # convert the datasets
    summary = convert_lexicons(
        config_path=resolve_config(args.config, "configs", "data", "lexicons.yaml"),
        datasets_config_path=resolve_config(None, "configs", "data", "datasets.yaml"),
        dataset_keys=None if args.all else args.datasets,
        force=args.force,
        max_workers=args.max_workers,
    )

    # map the summary to an exit code
    if summary.failed:
        return FAILED_EXIT_CODE
    # a named dataset that produced nothing failed; in an --all run a missing download is expected
    if not args.all and summary.skipped:
        return ERROR_EXIT_CODE
    return 0


def _run_pretokenize(args: argparse.Namespace) -> int:
    """Convert the selected entries, or check their finished outputs.

    Args:
        args: Parsed arguments for the `pretokenize` subcommand.

    Returns:
        Process exit code.
    """
    config_path = resolve_config(args.config, "configs", "data", "pretokenize.yaml")
    configure_script_logging(parallel=args.max_workers != 1, console_level=logging.INFO)

    # load the registry and select the entries
    try:
        config = load_pretokenize_config(config_path)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        logger.error("%s", exc.args[0] if exc.args else exc)
        return ERROR_EXIT_CODE
    keys = sorted(config.entries) if args.all else args.entries
    unknown = sorted(set(keys) - set(config.entries))
    if unknown:
        logger.error("Unknown pretokenize entries %s; declared: %s", unknown, sorted(config.entries))
        return ERROR_EXIT_CODE

    # check the finished outputs, and build nothing
    if args.check:
        failed = False
        for key in keys:
            report = check_pretokenized(config.entries[key].output_dir)
            for warning in report.warnings:
                logger.warning("%s: %s", key, warning)
            for problem in report.problems:
                logger.error("%s: %s", key, problem)
            logger.info("%s: %s", key, "ok" if report.ok else f"{len(report.problems)} problems")
            failed = failed or not report.ok
        return FAILED_EXIT_CODE if failed else 0

    # convert the entries
    try:
        summary = run_pretokenize(config, keys, force=args.force, max_workers=args.max_workers)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        logger.error("%s", exc.args[0] if exc.args else exc)
        return ERROR_EXIT_CODE
    for key, parts in summary.failed.items():
        logger.error("%s: %d input shards failed: %s", key, len(parts), ", ".join(parts))
    return FAILED_EXIT_CODE if summary.failed else 0


def main() -> None:
    """Dispatch the selected subcommand."""
    args = parse_args()

    # dispatch the subcommand
    handlers = {
        "download": _run_download,
        "extract": _run_extract,
        "curate": _run_curate,
        "tasks": _run_tasks,
        "lexicons": _run_lexicons,
        "pretokenize": _run_pretokenize,
    }
    sys.exit(handlers[args.command](args))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(INTERRUPTED_EXIT_CODE)
