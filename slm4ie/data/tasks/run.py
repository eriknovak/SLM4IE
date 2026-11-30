"""Shared run loop, ABC, and registry for the task converters.

The task converters (per family, such as `spans`, or per source, such as `slorel`) all read the
same `configs/data/tasks.yaml` registry and share one output convention -- one
gzipped JSONL per declared split under
`<roots.tasks>/<task>/<dataset>/<split>.jsonl.gz`. Only the per-family record
transform genuinely differs. This module owns everything the three used to
copy-paste:

* `convert_tasks`, the argv-free entry point: entry-key resolution and the
  parallel dispatch with its skip / write / count / log wrapper and MLflow
  tracking tail. Each entry is routed to the converter its registry entry
  names, so one invocation can span every task family;
* the `TaskConverter` ABC and its `@register_converter` registry, mirroring the
  tokenizer route (`BaseTokenizer` + `@register_tokenizer`);
* the shared `synthesize_id` id helper.

Each family only provides `iter_examples` and a declared `SplitPolicy`.
Family-specific options (SuperGLUE's variant) reach `iter_examples` through
`ConvertContext.options`.

Role gating lives here too: a `held_out` entry never writes a `train` split --
its declared splits are trimmed to everything except `train` before any output
file is opened. Nothing is dropped, only re-bucketed. For hash-policy families
the population is spread across the remaining eval splits (`val`/`test` split
~50/50 when `train` is absent) rather than collapsing the whole train bucket
into one split; for source-policy families (SuperGLUE) the `train.jsonl` source
file is simply never read. Held-out eval uses the labeled `val` split, so
`train` -- not the blind, unlabeled `test` set -- is the split dropped. A
`finetune_only` entry keeps every declared split, as `finetune_and_eval` does.
"""

from __future__ import annotations

import abc
import enum
import gzip
import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from slm4ie.data.extract.records import iter_joined_records
from slm4ie.data.tasks.config import (
    TaskEntry,
    TasksRoots,
    load_tasks_config,
    resolve_output_dir,
)
from slm4ie.data.tasks.splits import (
    SPLIT_TRAIN,
    all_outputs_exist,
    hash_split,
    outputs_for_splits,
    write_jsonl_splits,
)
from slm4ie.data.tasks.tracking import log_tasks_runs
from slm4ie.utils.cli import stamped_log_dir
from slm4ie.utils.parallel import (
    configure_script_logging,
    choose_workers,
    run_parallel,
)

# ===============================
# Logging
# ===============================

logger = logging.getLogger(__name__)

# ===============================
# Constants
# ===============================

#: Zero-pad width for the `idx-<N>` fallback id, shared across families so a
#: synthesized id has one consistent shape regardless of the converter.
_IDX_PAD: int = 8

#: Val-split percent boundary used when `train` has been dropped from a
#: hash-policy entry (held-out re-bucketing): the population that would have
#: gone to `train`/`val`/`test` is spread ~50/50 across the remaining
#: `val`/`test` splits instead of collapsing into one.
_HELD_OUT_VAL_PCT: int = 50


# ===============================
# Split policy and run context
# ===============================


class SplitPolicy(enum.Enum):
    """How a converter's yielded split key maps to an output split.

    Attributes:
        HASH: The converter yields `(stable_id, example)`; the run loop assigns
            the split by hashing the id across the entry's target splits.
        SOURCE: The converter yields `(source_split_name, example)`; the
            run loop keeps that split verbatim.
    """

    HASH = "hash"
    SOURCE = "source"


class ConvertContext:
    """Per-run options handed to every `iter_examples` call.

    The run loop builds one context per run and passes it to every entry's
    conversion. It must be picklable because it crosses the process pool, so it
    holds only plain data.

    Attributes:
        options: Converter-specific options (e.g. `{"variant": "humant"}` for
            SuperGLUE). Empty for converters that read no options.
    """

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        """Initialize the context.

        Args:
            options: Converter-specific options, or None for an empty mapping.
        """
        self.options: dict[str, Any] = dict(options or {})


# ===============================
# Shared record helpers
# ===============================


def synthesize_id(
    record: dict[str, Any],
    dataset: str,
    index: int,
    pad: int = _IDX_PAD,
) -> str:
    """Synthesize a stable id for one source record across task families.

    Resolution order, covering every case the three converters used to handle
    separately:

    1. A non-empty `uid` (document-shaped extracted records).
    2. An explicit `id` / `idx` (SuperGLUE records): kept as-is when it
       already contains a `":"`, otherwise prefixed with the record's `source`
       (falling back to `dataset`). A dict (e.g. MultiRC-style compound ids) is
       joined with `"-"` under the same prefix.
    3. `"<source>:<doc_id>"` when a `doc_id` is present.
    4. `"<source-or-dataset>:idx-<zero-padded-index>"` as a last resort.

    Args:
        record: Source record.
        dataset: Entry dataset name, used as the id prefix when the record
            carries no `source` field.
        index: Zero-based record position, used only for the last-resort id.
        pad: Zero-pad width for the last-resort `idx-<N>` id.

    Returns:
        A string id, stable for the record within its originating split.
    """
    uid = record.get("uid")
    if uid:
        return str(uid)

    # fall back to the explicit id, the doc id or the index
    source = record.get("source", dataset)
    raw = record.get("id") if record.get("id") is not None else record.get("idx")
    if isinstance(raw, bool):
        raw = None
    if isinstance(raw, (str, int)):
        text = str(raw)
        return text if ":" in text else f"{source}:{text}"
    if isinstance(raw, dict):
        parts = [str(v) for v in raw.values() if v is not None]
        if parts:
            return f"{source}:{'-'.join(parts)}"

    doc_id = record.get("doc_id")
    if doc_id is not None:
        return f"{source}:{doc_id}"
    return f"{source}:idx-{index:0{pad}d}"


def label_allow_set(entry: TaskEntry) -> set[str] | None:
    """Return the entry's label allow-list as a string set, or None.

    Shared by the label-filtering families so the `entry.labels` -> set
    coercion lives in one place.

    Args:
        entry: The task entry.

    Returns:
        A set of accepted label strings, or None when the entry declares no
        closed label set.
    """
    if entry.labels is None:
        return None
    return {str(lbl) for lbl in entry.labels}


def iter_extracted_records(entry: TaskEntry, roots: TasksRoots) -> Iterator[dict[str, Any]]:
    """Yield joined records from an entry's `extracted` sources.

    Reads each source key's `<key>.jsonl` text file joined with its optional
    `<key>.annotations.jsonl.gz` sidecar. Shared by the document-shaped families
    (`spans`, `sentiment`) so the extraction-tree read lives in one place.
    Records whose `doc_id` occurs in a `source.exclude` key's text file are
    dropped, as are the documents `source.exclude_doc_ids` names, and with
    `source.annotated_in` only records whose `doc_id` has entity spans in one
    of those keys' annotations are kept.

    Args:
        entry: A task entry whose `source.kind` is `extracted`.
        roots: Filesystem roots.

    Yields:
        Joined records (text plus, when present, an `annotations` field).

    Raises:
        FileNotFoundError: If a source, excluded `<key>.jsonl` or
            `annotated_in` annotations file is missing.
        ValueError: If a `source.exclude_doc_ids` id matches no document.
    """
    # collect the doc ids the annotated_in sources annotate
    annotated: set[str] | None = None
    if entry.source.annotated_in:
        annotated = set()
        for key in entry.source.annotated_in:
            path = roots.extracted / f"{key}.annotations.jsonl.gz"
            if not path.exists():
                raise FileNotFoundError(f"annotated_in source for {entry.task}/{entry.dataset}: {path} does not exist.")
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                annotated.update(row["doc_id"] for row in map(json.loads, fh) if row.get("spans") is not None)

    # collect the doc ids of the excluded sources and single documents
    excluded: set[str] = set(entry.source.exclude_doc_ids)
    for key in entry.source.exclude:
        path = roots.extracted / f"{key}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Excluded source for {entry.task}/{entry.dataset}: {path} does not exist.")
        with path.open(encoding="utf-8") as fh:
            excluded.update(json.loads(line)["doc_id"] for line in fh if line.strip())
    # yield the joined records, dropping excluded and unannotated documents
    dropped = 0
    unannotated = 0
    seen_doc_ids: set[str] = set()
    for key in entry.source.keys:
        text_path = roots.extracted / f"{key}.jsonl"
        ann_path = roots.extracted / f"{key}.annotations.jsonl.gz"
        if not text_path.exists():
            raise FileNotFoundError(f"Source for {entry.task}/{entry.dataset}: {text_path} does not exist.")
        ann_arg: Path | None = ann_path if ann_path.exists() else None
        for record in iter_joined_records(text_path, ann_arg):
            if record.get("doc_id") in excluded:
                seen_doc_ids.add(record["doc_id"])
                dropped += 1
                continue
            if annotated is not None and record.get("doc_id") not in annotated:
                unannotated += 1
                continue
            yield record

    # a listed doc id that matches no document is stale; fail rather than keep it silently
    unmatched = sorted(set(entry.source.exclude_doc_ids) - seen_doc_ids)
    if unmatched:
        raise ValueError(f"{entry.task}/{entry.dataset}: source.exclude_doc_ids match no document: {unmatched}")

    # report the dropped documents
    if entry.source.exclude or entry.source.exclude_doc_ids:
        named = [*entry.source.exclude, *entry.source.exclude_doc_ids]
        logger.info("%s/%s: dropped %d document(s) of %s", entry.task, entry.dataset, dropped, ", ".join(named))
    if annotated is not None:
        logger.info(
            "%s/%s: dropped %d document(s) %s does not annotate",
            entry.task,
            entry.dataset,
            unannotated,
            ", ".join(entry.source.annotated_in),
        )


# ===============================
# Converter registry and base class
# ===============================

_CONVERTER_REGISTRY: dict[str, type[TaskConverter]] = {}


def register_converter(name: str):
    """Return a decorator registering a `TaskConverter` subclass by name.

    Mirrors `slm4ie.tokenizers.registry.register_tokenizer`. The name must match
    the converter name resolved for entries in `tasks.yaml`.

    Args:
        name: Registry key (e.g. `"spans"`).

    Returns:
        A class decorator that registers the class and returns it unchanged.
    """

    def decorator(cls: type[TaskConverter]) -> type[TaskConverter]:
        """Register `cls` under the captured name.

        Args:
            cls: The `TaskConverter` subclass being registered.

        Returns:
            The same class, unchanged.
        """
        _CONVERTER_REGISTRY[name] = cls
        return cls

    return decorator


def get_converter(name: str) -> TaskConverter:
    """Instantiate the registered converter for `name`.

    Args:
        name: Registry key (e.g. `"spans"`).

    Returns:
        A fresh instance of the registered converter class.

    Raises:
        KeyError: If no converter is registered under `name`.
    """
    if name not in _CONVERTER_REGISTRY:
        raise KeyError(f"Converter {name!r} not found. Available: {sorted(_CONVERTER_REGISTRY)}")
    return _CONVERTER_REGISTRY[name]()


def available_converters() -> list[str]:
    """Return the names of every registered converter, sorted.

    Import `slm4ie.data.tasks.converters` first, which registers them.
    """
    return sorted(_CONVERTER_REGISTRY)


class TaskConverter(abc.ABC):
    """Abstract base for a single task converter.

    A concrete converter declares its registry `name`, its `split_policy`, and
    a one-line `description`, then implements `iter_examples`. Family-specific
    options reach `iter_examples` through `ConvertContext.options`.

    Attributes:
        name: Converter name matching `tasks.yaml`; set by subclasses.
        split_policy: How yielded split keys map to output splits.
        description: One-line description of what the converter produces.
    """

    name: str = "base"
    split_policy: SplitPolicy = SplitPolicy.HASH
    description: str = "Convert task datasets into per-split JSONL."

    @abc.abstractmethod
    def iter_examples(
        self,
        entry: TaskEntry,
        roots: TasksRoots,
        ctx: ConvertContext,
        splits: list[str],
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield `(split_key, example)` pairs for one entry.

        For `SplitPolicy.HASH`, `split_key` is a stable id the run loop hashes
        into one of `splits`. For `SplitPolicy.SOURCE`, `split_key` is the
        output split name itself, and the converter must read only the source
        files for the splits in `splits` (so a `held_out` entry never reads its
        `train` source).

        Args:
            entry: The task entry to convert.
            roots: Filesystem roots.
            ctx: Per-run options from the CLI.
            splits: Target split names after the role gate (`train` removed
                for `held_out`).

        Yields:
            `(split_key, example_dict)` pairs.
        """


# ===============================
# Conversion run loop
# ===============================


def target_splits(entry: TaskEntry) -> list[str]:
    """Return the split names to write for `entry`, applying the role gate.

    A `held_out` entry never writes a `train` split; every other declared split
    is kept. `finetune_and_eval` and `finetune_only` entries keep every
    declared split.

    Args:
        entry: The task entry.

    Returns:
        Declared split names in registry order, minus `train` when the entry is
        `held_out`.
    """
    names = list(entry.splits.keys())
    if entry.role == "held_out":
        return [name for name in names if name != SPLIT_TRAIN]
    return names


def assign_hash_split(key: str, targets: list[str]) -> str:
    """Assign `key` to one of `targets` by deterministic hash bucket.

    When `train` is among `targets`, the standard 70/15/15 train/val/test
    boundaries apply. When `train` has been dropped (held-out re-bucketing), the
    whole population is spread ~50/50 across the remaining `val`/`test` splits
    instead of collapsing the train bucket into the first split.

    Args:
        key: Stable id of the example.
        targets: Target split names (already role-gated).

    Returns:
        One of the names in `targets`.
    """
    if SPLIT_TRAIN in targets:
        return hash_split(key, targets)
    return hash_split(key, targets, train_pct=0, val_pct=_HELD_OUT_VAL_PCT)


def assign_source_split(key: str, candidates: tuple[str, ...], splits: list[str]) -> str:
    """Assign an example of one source split to one of the output splits it may go to.

    A source split that maps to one output split keeps it; one that maps to
    several (a labelled dev set split into val and test) is hash-split by `key`
    across those the role gate kept.

    Args:
        key: Stable key of the example, or of the group that must share a split.
        candidates: The output splits the example's source split may go to.
        splits: Target split names after the role gate.

    Returns:
        One of `candidates` that is in `splits`.

    Raises:
        ValueError: If the role gate kept none of `candidates`.
    """
    kept = [split for split in candidates if split in splits]
    if not kept:
        raise ValueError(f"none of the splits {list(candidates)} is a target split; targets: {splits}")
    return kept[0] if len(kept) == 1 else assign_hash_split(key, kept)


def split_key_of(entry: TaskEntry, metadata: dict[str, Any], doc_key: str) -> str:
    """Return the split key a converter yields for one document.

    Without a `split_on` rule the document's stable id is returned, and the run
    loop hashes it into a split. With one, the rule's split is returned; a
    document whose value falls to a list-valued `otherwise` is hash-split
    across the listed splits by its id.

    Args:
        entry: The task entry.
        metadata: The document's metadata, read by the entry's `split_on`.
        doc_key: The document's stable id.

    Returns:
        The stable id to hash, or the split name when the entry sets `split_on`.
    """
    if entry.split_on is None:
        return doc_key
    split = entry.split_on.split_of(metadata)
    return split if isinstance(split, str) else assign_hash_split(doc_key, list(split))


def convert_entry(
    key: str,
    *,
    entry: TaskEntry,
    roots: TasksRoots,
    ctx: ConvertContext,
    converter: TaskConverter,
    force: bool = False,
) -> dict[str, int] | None:
    """Convert one entry, writing one gzipped JSONL per target split.

    Applies the role gate (`target_splits`), skips when every target output
    already exists (unless `force`), streams the converter's examples through
    the split policy, and writes them.

    Args:
        key: Entry key `"<task>/<dataset>"` (used for logging).
        entry: The parsed task entry.
        roots: Filesystem roots.
        ctx: Per-run options from the CLI.
        converter: The converter instance the entry names.
        force: Re-derive even when every target output already exists.

    Returns:
        Mapping `{split: written_count}`, or None when the outputs already
        existed and `force` is False.
    """
    # resolve the target outputs
    output_dir = resolve_output_dir(entry, roots)
    targets = target_splits(entry)
    target_files = {split: entry.splits[split] for split in targets}
    outputs = outputs_for_splits(output_dir, target_files)

    if not force and all_outputs_exist(outputs):
        logger.info(
            "Skipping %s: every split already exists at %s (use --force to overwrite).",
            key,
            output_dir,
        )
        return None

    # convert and write the examples
    logger.info("Converting %s -> %s", key, output_dir)
    examples = converter.iter_examples(entry, roots, ctx, targets)
    if converter.split_policy is SplitPolicy.HASH and entry.split_on is None:
        pairs: Iterator[tuple[str, dict[str, Any]]] = (
            (assign_hash_split(split_key, targets), example) for split_key, example in examples
        )
    else:
        pairs = examples

    counts = write_jsonl_splits(pairs, outputs)
    total = sum(counts.values())
    logger.info("Wrote %d records across splits %s for %s", total, counts, key)
    return counts


def resolve_keys(entries: list[TaskEntry], requested: list[str] | None = None) -> list[str]:
    """Resolve which entry keys to process.

    Args:
        entries: Task registry entries in declaration order.
        requested: `<task>/<dataset>` keys to process, or None for every entry.

    Returns:
        List of entry keys, preserving registry order.

    Raises:
        KeyError: If a requested key is not declared in the registry.
    """
    known = [f"{e.task}/{e.dataset}" for e in entries]
    if requested is None:
        return known

    unknown = [k for k in requested if k not in known]
    if unknown:
        raise KeyError(f"Unknown task entries: {unknown}. Known: {sorted(known)}")
    return list(requested)


@dataclass
class TasksSummary:
    """Outcome of a task-conversion run.

    Attributes:
        records: Records written per converted entry key.
        skipped: Keys whose outputs already existed.
        failed: Keys whose conversion raised.
    """

    records: dict[str, int] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


def convert_tasks(
    config_path: Path,
    entry_keys: list[str] | None = None,
    force: bool = False,
    mlflow_enabled: bool | None = None,
    max_workers: int = 0,
    options: dict[str, Any] | None = None,
) -> TasksSummary:
    """Convert the selected task-registry entries to per-split JSONL.

    Each entry is routed to the converter its registry entry names, so one call
    can span every task family. Entries are dispatched with bounded concurrency
    and the MLflow tracking tail runs once at the end.

    Args:
        config_path: Path to `configs/data/tasks.yaml`.
        entry_keys: `<task>/<dataset>` keys to convert, or None for every entry.
        force: Re-derive outputs even when every split already exists.
        mlflow_enabled: Override for `tasks.yaml::mlflow.enabled`, or None to
            defer to the config.
        max_workers: Worker processes. 0=auto (cpu_count // 2), 1=serial.
        options: Converter-specific options passed to every `iter_examples`
            call (e.g. `{"variant": "humant"}` for SuperGLUE).

    Returns:
        Per-key record counts plus the skipped and failed keys.

    Raises:
        KeyError: If a requested key is not declared in the registry.
    """
    import slm4ie.data.tasks.converters  # noqa: F401  (registers converters on import)

    # load the registry and resolve the entries
    tasks_config = load_tasks_config(config_path)
    by_key = {f"{e.task}/{e.dataset}": e for e in tasks_config.entries}
    keys = resolve_keys(tasks_config.entries, entry_keys)
    if not keys:
        logger.warning("No entries to process in %s.", config_path)
        return TasksSummary()

    # prepare the converters and the workers
    ctx = ConvertContext(options=options)
    converters = {key: get_converter(by_key[key].converter) for key in keys}
    workers = choose_workers(max_workers, len(keys), tasks_config.workers.memory_per_worker_gb, label="tasks")
    configure_script_logging(parallel=workers > 1)
    roots = tasks_config.roots

    def kwargs_for(key: str) -> dict[str, Any]:
        """Return per-entry keyword arguments for `convert_entry`.

        Args:
            key: The entry key being dispatched.

        Returns:
            Keyword arguments for `convert_entry`.
        """
        return {
            "entry": by_key[key],
            "roots": roots,
            "ctx": ctx,
            "converter": converters[key],
            "force": force,
        }

    # convert the entries in parallel
    results, failures = run_parallel(
        convert_entry,
        keys,
        max_workers=workers,
        desc="tasks",
        pool="process",
        kwargs_for=kwargs_for,
        log_dir=stamped_log_dir("tasks"),
        max_items_per_worker=tasks_config.workers.max_items_per_worker,
    )

    # summarize the run
    summary = TasksSummary(
        records={k: sum(v.values()) for k, v in results.items() if v is not None},
        skipped=[k for k, v in results.items() if v is None],
        failed=[k for k, _ in failures],
    )
    logger.info(
        "Done. Processed %d entr(ies); %d skipped; %d records written. Failed: %s",
        len(summary.records),
        len(summary.skipped),
        sum(summary.records.values()),
        summary.failed or "none",
    )

    # track the processed entries
    processed = [k for k in keys if k not in set(summary.failed)]
    log_tasks_runs(tasks_config, by_key, processed, mlflow_enabled=mlflow_enabled, force=force)
    return summary
