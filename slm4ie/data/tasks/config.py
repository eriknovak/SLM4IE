"""Loader and resolver for the SLM4IE task registry.

The task registry (`configs/data/tasks.yaml`) declares every downstream
fine-tuning or evaluation target under a `<task>/<dataset>` key. This
module loads the YAML, validates its shape, resolves the converter for
each entry, and provides helpers for mapping entries to source/output
paths on disk.
"""

import dataclasses
import re
from pathlib import Path
from typing import Any, Literal

import yaml

from slm4ie.data.download.config import contained_in, load_download_config
from slm4ie.utils.io import find_project_root, resolve_project_path
from slm4ie.utils.parallel import WorkerSettings, parse_worker_settings

# ===============================
# Constants
# ===============================

_KEY_PATTERN = re.compile(r"^[a-z_]+/[a-z0-9_]+$")
_VALID_ROLES = {"finetune_and_eval", "held_out", "finetune_only"}
# roles kept out of every zero-shot training mix
_ISOLATED_ROLES = {"held_out", "finetune_only"}
_VALID_KINDS = {"extracted", "raw"}
# task families whose records carry no closed label set; every other family must declare `labels`
LABEL_FREE_FAMILIES = frozenset({"extractive_qa", "keyphrase"})
# converters that read an entry's `split_on`
_SPLIT_ON_CONVERTERS = {"spans", "pos"}

# ===============================
# Config classes
# ===============================


@dataclasses.dataclass
class TasksRoots:
    """Filesystem roots referenced by the task registry.

    Attributes:
        extracted: Root of the extracted dataset tree.
        raw: Root of the raw dataset tree.
        tasks: Root under which `<task>/<dataset>/` output is written.
    """

    extracted: Path
    raw: Path
    tasks: Path


@dataclasses.dataclass
class EntrySource:
    """Source descriptor for a single task entry.

    Attributes:
        kind: Either `"extracted"` (resolved against
            `TasksRoots.extracted` as a `<key>.jsonl` file) or
            `"raw"` (resolved against `TasksRoots.raw` as a
            subdirectory).
        keys: Non-empty list of source keys.
        exclude: Catalog keys whose documents are dropped from the source
            by `doc_id`, so a superset can be held out against a contained
            training source. `extracted` sources only.
        annotated_in: Catalog keys that mark which documents carry the
            annotation layer: only documents whose `doc_id` has entity spans
            in one of these keys' annotations are kept. `extracted` sources
            only.
        exclude_doc_ids: Single documents dropped from the source by
            `doc_id`, each with its reason in the registry. `extracted`
            sources only.
    """

    kind: Literal["extracted", "raw"]
    keys: list[str]
    exclude: list[str] = dataclasses.field(default_factory=list)
    annotated_in: list[str] = dataclasses.field(default_factory=list)
    exclude_doc_ids: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class SplitOn:
    """Assigns splits from a document metadata field instead of a hash.

    Attributes:
        field: The `Document.metadata` field read.
        values: Split name -> the field values that go to it.
        otherwise: Where a document whose value is in no list goes: one split
            name, or a tuple of split names the run loop hash-splits the
            document across by its id.
    """

    field: str
    values: dict[str, list[str]]
    otherwise: str | tuple[str, ...]

    def split_of(self, metadata: dict[str, Any]) -> str | tuple[str, ...]:
        """Return the split of a document from its metadata.

        Args:
            metadata: The document's metadata.

        Returns:
            The split name, or the tuple of splits to hash the document across
            when its value falls to a list-valued `otherwise`.

        Raises:
            KeyError: If the metadata lacks the field, which would otherwise
                send the document silently to `otherwise`.
        """
        if self.field not in metadata:
            raise KeyError(f"document metadata has no split_on field {self.field!r}: {sorted(metadata)}")
        value = metadata[self.field]
        return next((split for split, listed in self.values.items() if value in listed), self.otherwise)


@dataclasses.dataclass
class TaskEntry:
    """A single `<task>/<dataset>` entry from the task registry.

    Attributes:
        task: First segment of the entry key (e.g. `"ner"`).
        dataset: Second segment of the entry key (e.g. `"ssj500k"`).
        role: `"finetune_and_eval"`, `"held_out"` or `"finetune_only"`. A
            `finetune_only` entry keeps its train split for per-entry
            fine-tuning but is isolated like a `held_out` one.
        source: Source descriptor.
        splits: Mapping from split name (`"train"` / `"val"` /
            `"test"`) to the output filename for that split.
        labels: List of label values for the task. `None` only for a family in
            `LABEL_FREE_FAMILIES`, which has no closed label set.
        suite: Optional benchmark suite name (e.g.
            `"superglue_sl"`).
        language: ISO language code (e.g. `"sl"`).
        license: License identifier for the dataset.
        converter: Resolved converter module name (e.g.
            `"spans"`). Defaults from the registry's
            `converters:` map and may be overridden per entry.
        split_on: Optional metadata-field split replacing the hash split,
            for a source that publishes its own split; `spans` and `pos` only.
    """

    task: str
    dataset: str
    role: Literal["finetune_and_eval", "held_out", "finetune_only"]
    source: EntrySource
    splits: dict[str, str]
    labels: list[Any] | None
    suite: str | None
    language: str
    license: str
    converter: str
    split_on: SplitOn | None = None

    @property
    def key(self) -> str:
        """The entry's registry key, `<task>/<dataset>`."""
        return f"{self.task}/{self.dataset}"


@dataclasses.dataclass
class TasksConfig:
    """Fully parsed task registry.

    Attributes:
        roots: Filesystem roots.
        converter_defaults: Default converter name per task family.
        entries: All task entries in declaration order.
        mlflow: MLflow tracking settings (`enabled`, `experiment`,
            `tracking_uri`) for post-hoc per-dataset tracking.
        workers: Memory per worker and items per worker of the conversion pool.
        collections: Named collections, each mapped to its entry keys in the
            order the registry lists them.
    """

    roots: TasksRoots
    converter_defaults: dict[str, str]
    entries: list[TaskEntry]
    mlflow: dict[str, Any] = dataclasses.field(default_factory=dict)
    workers: WorkerSettings = dataclasses.field(default_factory=WorkerSettings)
    collections: dict[str, list[str]] = dataclasses.field(default_factory=dict)


# ===============================
# Loader and resolvers
# ===============================


def load_tasks_config(yaml_path: Path, download_config: Path | None = None) -> TasksConfig:
    """Loads and validates `configs/data/tasks.yaml`.

    Args:
        yaml_path: Path to the task registry YAML.
        download_config: Download catalog whose `contains` relations the
            source isolation check reads; defaults to the project's
            `configs/data/download.yaml`. Without one, only shared keys are caught.

    Returns:
        A fully parsed and validated `TasksConfig`.

    Raises:
        FileNotFoundError: If `yaml_path` does not exist.
        ValueError: If the YAML structure violates any registry
            invariant (missing fields, malformed keys, unknown role
            or source kind, empty source keys, a malformed `workers`
            section, a collection naming a key that is no entry, etc.), or a
            training and a held-out or
            fine-tune-only entry of one task share documents (see
            `check_source_isolation`).
        KeyError: If an entry's task has no default converter in the
            `converters:` map and no per-entry `converter:`
            override.
    """
    if not yaml_path.exists():
        raise FileNotFoundError(f"Task registry not found: {yaml_path}")

    # read the YAML file
    with yaml_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Task registry must be a mapping at the top level; got {type(raw).__name__}")

    # parse roots, converter defaults and entries
    roots = _parse_roots(raw.get("roots"))
    converter_defaults = _parse_converter_defaults(raw.get("converters"))
    entries_raw = raw.get("entries")
    if not isinstance(entries_raw, dict) or not entries_raw:
        raise ValueError("Task registry `entries:` must be a non-empty mapping.")

    entries: list[TaskEntry] = []
    for key, value in entries_raw.items():
        entries.append(_parse_entry(key, value, converter_defaults))
    collections = _parse_collections(raw.get("collections"), {e.key for e in entries})

    # check the train/held-out source isolation
    catalog_path = download_config or find_project_root() / "configs" / "data" / "download.yaml"
    catalog = load_download_config(catalog_path).datasets if catalog_path.is_file() else {}
    check_source_isolation(entries, {key: contained_in(catalog, key) for key in catalog})

    # build the config
    return TasksConfig(
        roots=roots,
        converter_defaults=converter_defaults,
        entries=entries,
        mlflow=raw.get("mlflow") or {},
        workers=parse_worker_settings(raw.get("workers"), f"Task registry {yaml_path}"),
        collections=collections,
    )


def check_source_isolation(entries: list[TaskEntry], contains: dict[str, set[str]]) -> None:
    """Reject a training and a held-out entry of one task whose sources share documents.

    A `finetune_only` entry counts as held out. Two such entries may not read
    the same source key, and no key on one side
    may contain (transitively) a key on the other unless that side excludes
    the contained key's documents.

    Args:
        entries: Parsed task entries.
        contains: Every catalog key mapped to the keys it contains, transitively.

    Raises:
        ValueError: Naming both entries and the shared or containing key, for
            every violating pair.
    """
    # pair every training entry with the held-out entries of its task
    problems: list[str] = []
    train = [e for e in entries if e.role == "finetune_and_eval"]
    held = [e for e in entries if e.role in _ISOLATED_ROLES]
    for a in train:
        for b in held:
            if a.task != b.task:
                continue
            pair = f"{a.key} (finetune_and_eval) and {b.key} ({b.role})"
            for x in a.source.keys:
                for y in b.source.keys:
                    if x == y:
                        problems.append(f"{pair} share source {x}")
                    for outer, outer_source, inner in ((x, a.source, y), (y, b.source, x)):
                        if inner in contains.get(outer, set()) and not _excludes(outer_source, inner, contains):
                            problems.append(f"{pair}: {outer} contains {inner}")
    if problems:
        raise ValueError("Task sources are not isolated:\n  - " + "\n  - ".join(problems))


def resolve_source_paths(entry: TaskEntry, roots: TasksRoots) -> list[Path]:
    """Resolves source paths for a task entry.

    For `kind="extracted"`, each key resolves to
    `roots.extracted / f"{key}.jsonl"`. For `kind="raw"`, each
    key resolves to `roots.raw / key` (a directory).

    Args:
        entry: A task entry.
        roots: Filesystem roots.

    Returns:
        One path per source key in declaration order.

    Raises:
        ValueError: If `entry.source.kind` is not recognized.
    """
    if entry.source.kind == "extracted":
        return [roots.extracted / f"{k}.jsonl" for k in entry.source.keys]
    if entry.source.kind == "raw":
        return [roots.raw / k for k in entry.source.keys]
    raise ValueError(f"Unknown source kind {entry.source.kind!r} for {entry.task}/{entry.dataset}")


def resolve_output_dir(entry: TaskEntry, roots: TasksRoots) -> Path:
    """Returns the output directory for a task entry.

    Args:
        entry: A task entry.
        roots: Filesystem roots.

    Returns:
        `roots.tasks / entry.task / entry.dataset`.
    """
    return roots.tasks / entry.task / entry.dataset


# ===============================
# Private helpers
# ===============================


def _excludes(source: EntrySource, key: str, contains: dict[str, set[str]]) -> bool:
    """Return whether *source* drops *key*'s documents, directly or through an excluded superset."""
    return any(key == x or key in contains.get(x, set()) for x in source.exclude)


def _parse_roots(raw: Any) -> TasksRoots:
    """Parses and validates the `roots:` block.

    Args:
        raw: Raw value of the `roots:` key from the YAML.

    Returns:
        Parsed `TasksRoots`.

    Raises:
        ValueError: If any required root is missing or not a string.
    """
    if not isinstance(raw, dict):
        raise ValueError("Task registry `roots:` must be a mapping.")
    for required in ("extracted", "raw", "tasks"):
        if required not in raw:
            raise ValueError(f"Task registry `roots.{required}` is required.")
        if not isinstance(raw[required], str) or not raw[required]:
            raise ValueError(f"Task registry `roots.{required}` must be a non-empty string.")
    return TasksRoots(
        extracted=resolve_project_path(raw["extracted"]),
        raw=resolve_project_path(raw["raw"]),
        tasks=resolve_project_path(raw["tasks"]),
    )


def _parse_converter_defaults(raw: Any) -> dict[str, str]:
    """Parses and validates the `converters:` defaults map.

    Args:
        raw: Raw value of the `converters:` key from the YAML.

    Returns:
        Mapping from task family to converter name.

    Raises:
        ValueError: If the map is missing, empty, or contains
            non-string values.
    """
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Task registry `converters:` must be a non-empty mapping.")
    out: dict[str, str] = {}
    for task, converter in raw.items():
        if not isinstance(task, str) or not task:
            raise ValueError(f"Converter map keys must be non-empty strings; got {task!r}")
        if not isinstance(converter, str) or not converter:
            raise ValueError(f"Converter for task {task!r} must be a non-empty string.")
        out[task] = converter
    return out


def _parse_collections(raw: Any, known: set[str]) -> dict[str, list[str]]:
    """Parses and validates the optional `collections:` map.

    Args:
        raw: Raw value of the `collections:` key from the YAML, or None.
        known: Every entry key the registry declares.

    Returns:
        Mapping from collection name to its entry keys, empty when the map is absent.

    Raises:
        ValueError: If the map or a collection is malformed, or a collection
            names a key that is no registry entry.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("Task registry `collections:` must be a mapping of name -> list of entry keys.")
    out: dict[str, list[str]] = {}
    for name, keys in raw.items():
        if not isinstance(keys, list) or not keys:
            raise ValueError(f"Task registry collection {name!r} must be a non-empty list of entry keys.")
        for key in keys:
            if not isinstance(key, str) or key not in known:
                raise ValueError(f"Task registry collection {name!r} names {key!r}, which is not a registry entry.")
        out[str(name)] = list(keys)
    return out


def _parse_entry(key: Any, value: Any, converter_defaults: dict[str, str]) -> TaskEntry:
    """Parses and validates a single entry under `entries:`.

    Args:
        key: Entry key from the YAML (expected `<task>/<dataset>`).
        value: Entry body mapping.
        converter_defaults: Default converter map from the registry.

    Returns:
        Parsed `TaskEntry`.

    Raises:
        ValueError: On any structural violation, or a labelled family without `labels`.
        KeyError: If no converter can be resolved for the entry.
    """
    if not isinstance(key, str) or not _KEY_PATTERN.match(key):
        raise ValueError(
            f"Entry key {key!r} must match '<task>/<dataset>' (lowercase/underscore task, lowercase/digit/underscore dataset)."
        )
    if not isinstance(value, dict):
        raise ValueError(f"Entry {key!r} body must be a mapping.")

    task, dataset = key.split("/", 1)

    # validate role, source, splits and labels
    role = value.get("role")
    if role not in _VALID_ROLES:
        raise ValueError(f"Entry {key!r} role must be one of {sorted(_VALID_ROLES)}; got {role!r}")

    source = _parse_source(key, value.get("source"))
    splits = _parse_splits(key, value.get("splits"))
    labels = _parse_labels(key, value.get("labels"))
    if not labels and task not in LABEL_FREE_FAMILIES:
        raise ValueError(
            f"Entry {key!r} needs `labels`: task family {task!r} is labelled "
            f"(label-free families: {sorted(LABEL_FREE_FAMILIES)})."
        )

    # validate suite, language and license
    if "suite" not in value:
        raise ValueError(f"Entry {key!r} must declare `suite` (may be null).")
    suite = value["suite"]
    if suite is not None and not isinstance(suite, str):
        raise ValueError(f"Entry {key!r} `suite` must be a string or null.")

    language = value.get("language")
    if not isinstance(language, str) or not language:
        raise ValueError(f"Entry {key!r} `language` must be a non-empty string.")

    license_ = value.get("license")
    if not isinstance(license_, str) or not license_:
        raise ValueError(f"Entry {key!r} `license` must be a non-empty string.")

    # resolve the converter
    converter_override = value.get("converter")
    if converter_override is not None:
        if not isinstance(converter_override, str) or not converter_override:
            raise ValueError(f"Entry {key!r} `converter` override must be a non-empty string.")
        converter = converter_override
    elif task in converter_defaults:
        converter = converter_defaults[task]
    else:
        raise KeyError(
            f"No converter resolved for entry {key!r}: task {task!r} has no "
            f"entry in `converters:` and no per-entry override."
        )

    split_on = _parse_split_on(key, value.get("split_on"), splits, role, converter)

    # build the entry
    return TaskEntry(
        task=task,
        dataset=dataset,
        role=role,
        source=source,
        splits=splits,
        labels=labels,
        suite=suite,
        language=language,
        license=license_,
        converter=converter,
        split_on=split_on,
    )


def _parse_split_on(key: str, raw: Any, splits: dict[str, str], role: str, converter: str) -> SplitOn | None:
    """Parses and validates an entry's optional `split_on:` block.

    Args:
        key: Owning entry key, used for error messages.
        raw: Raw `split_on` mapping, or None.
        splits: The entry's declared splits.
        role: The entry's role; a `held_out` entry may not name `train`.
        converter: The entry's converter; only `spans` and `pos` read `split_on`.

    Returns:
        Parsed `SplitOn`, or None when the block is absent.

    Raises:
        ValueError: If the block is malformed, names an undeclared split, or
            sits on an entry whose converter does not read it.
    """
    if raw is None:
        return None
    if converter not in _SPLIT_ON_CONVERTERS:
        raise ValueError(
            f"Entry {key!r} `split_on` needs one of the converters {sorted(_SPLIT_ON_CONVERTERS)}; got {converter!r}."
        )
    if not isinstance(raw, dict) or not isinstance(raw.get("field"), str) or not isinstance(raw.get("values"), dict):
        raise ValueError(f"Entry {key!r} `split_on` must map `field`, `values` and `otherwise`.")
    values = {str(split): [str(v) for v in listed] for split, listed in raw["values"].items()}
    otherwise = raw.get("otherwise")
    if isinstance(otherwise, list):
        if not otherwise:
            raise ValueError(f"Entry {key!r} `split_on.otherwise` must name at least one split.")
        otherwise = tuple(otherwise)
    fallback = list(otherwise) if isinstance(otherwise, tuple) else [otherwise]
    allowed = {s for s in splits if not (role == "held_out" and s == "train")}
    for split in [*values, *fallback]:
        if split not in allowed:
            raise ValueError(f"Entry {key!r} `split_on` names split {split!r}, not among {sorted(allowed)}.")
    return SplitOn(field=raw["field"], values=values, otherwise=otherwise)


def _parse_source(key: str, raw: Any) -> EntrySource:
    """Parses and validates an entry's `source:` block.

    Args:
        key: Owning entry key, used for error messages.
        raw: Raw `source` mapping.

    Returns:
        Parsed `EntrySource`.

    Raises:
        ValueError: If kind is unknown or keys are missing/invalid.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"Entry {key!r} `source` must be a mapping.")
    kind = raw.get("kind")
    if kind not in _VALID_KINDS:
        raise ValueError(f"Entry {key!r} source.kind must be one of {sorted(_VALID_KINDS)}; got {kind!r}")
    keys = raw.get("keys")
    if not isinstance(keys, list) or not keys:
        raise ValueError(f"Entry {key!r} `source.keys` must be a non-empty list.")
    for k in keys:
        if not isinstance(k, str) or not k:
            raise ValueError(f"Entry {key!r} `source.keys` entries must be non-empty strings.")
    exclude = _extracted_string_list(key, raw, "exclude", "dataset keys", kind)
    annotated_in = _extracted_string_list(key, raw, "annotated_in", "dataset keys", kind)
    exclude_doc_ids = _extracted_string_list(key, raw, "exclude_doc_ids", "document ids", kind)
    return EntrySource(
        kind=kind,
        keys=list(keys),
        exclude=exclude,
        annotated_in=annotated_in,
        exclude_doc_ids=exclude_doc_ids,
    )


def _extracted_string_list(key: str, raw: dict[str, Any], field: str, what: str, kind: str) -> list[str]:
    """Read an optional `source.<field>` list of non-empty strings that only an `extracted` source may set.

    Args:
        key: Owning entry key, used for error messages.
        raw: Raw `source` mapping.
        field: The list's key in `source`.
        what: What the strings name, for the error message.
        kind: The source kind.

    Returns:
        The list, empty when the field is unset.

    Raises:
        ValueError: If the value is not a list of non-empty strings, or is set on a non-`extracted` source.
    """
    values = raw.get(field) or []
    if not isinstance(values, list) or not all(isinstance(v, str) and v for v in values):
        raise ValueError(f"Entry {key!r} `source.{field}` must be a list of {what}.")
    if values and kind != "extracted":
        raise ValueError(f"Entry {key!r} `source.{field}` needs an `extracted` source.")
    return list(values)


def _parse_splits(key: str, raw: Any) -> dict[str, str]:
    """Parses and validates an entry's `splits:` block.

    Args:
        key: Owning entry key, used for error messages.
        raw: Raw `splits` mapping.

    Returns:
        Mapping from split name to output filename.

    Raises:
        ValueError: If splits is empty or values are not strings.
    """
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Entry {key!r} `splits` must be a non-empty mapping.")
    out: dict[str, str] = {}
    for split_name, filename in raw.items():
        if not isinstance(split_name, str) or not split_name:
            raise ValueError(f"Entry {key!r} split names must be non-empty strings.")
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"Entry {key!r} split {split_name!r} filename must be a non-empty string.")
        out[split_name] = filename
    return out


def _parse_labels(key: str, raw: Any) -> list[Any] | None:
    """Parses and validates an entry's `labels` field.

    Args:
        key: Owning entry key, used for error messages.
        raw: Raw `labels` value (list or null).

    Returns:
        The list of labels, or `None` if absent / null.

    Raises:
        ValueError: If `labels` is present but not a list.
    """
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ValueError(f"Entry {key!r} `labels` must be a list or null.")
    return list(raw)
