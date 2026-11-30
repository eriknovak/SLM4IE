"""SuperGLUE-SL (`superglue`) converter backend.

Turns the SuperGLUE-SL subtasks (NLI / QA / coref / WSD / COPA) into their
task-family `TypedDict` rows:

* `nli/cb` / `nli/rte`  -> `NliExample`
* `qa/boolq`              -> `QaBooleanExample`
* `qa/multirc`            -> `QaBooleanExample` (one row per passage/question/answer)
* `coref/wsc`             -> `CorefExample`
* `wsd/wic`               -> `WsdExample` (no registry entry: WiC is in neither
  SuperGLUE-SL bundle; kept for a future Slovene WiC source)
* `commonsense/copa`      -> `CommonsenseCopaExample`

The source `test` files of both bundles carry no gold labels, so they are
never read. The converter assigns each record's output split itself (the
SOURCE split policy) from the labelled source `train` and `val` files:

* an entry whose target splits hold `train` (`finetune_and_eval`,
  `finetune_only`) keeps source `train` as `train` and splits source `val`
  into `val` / `test`;
* a `held_out` entry pools source `train` and `val` and splits them into
  `val` / `test`.

Both splits hash the record's split key, `<subtask>/<source split>/<index>`,
with the run loop's `assign_hash_split`. A record without a recognised gold
label is dropped and counted, never given a default. Each example id names
the source split and the record's position in its source file, since the
source `idx` repeats within a file.

The distribution is expected under `<roots.raw>/superglue_sl/`, and the
`--variant` flag (default `humant`) selects the translated variant. A variant
is an unpacked directory (`SuperGLUE-HumanT/`) or the downloaded zip
(`SuperGLUE-HumanT.zip`), read in place, with the subtask folders directly
under it or under its `json/` folder.
"""

import json
import logging
import zipfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from slm4ie.data.schema import (
    CommonsenseCopaExample,
    CorefExample,
    NliExample,
    QaBooleanExample,
    WsdExample,
)
from slm4ie.data.tasks.config import TaskEntry, TasksRoots
from slm4ie.data.tasks.run import (
    ConvertContext,
    SplitPolicy,
    TaskConverter,
    assign_hash_split,
    label_allow_set,
    register_converter,
)
from slm4ie.data.tasks.splits import SPLIT_TRAIN, SPLIT_VAL

# ===============================
# Logging
# ===============================

logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

#: Variant used when the caller passes no `variant` option.
DEFAULT_VARIANT = "humant"

#: Truthy string spellings recognized by `coerce_bool`.
_TRUE_TOKENS = frozenset({"true", "1", "yes", "y", "t"})

#: Falsy string spellings recognized by `coerce_bool`.
_FALSE_TOKENS = frozenset({"false", "0", "no", "n", "f"})

#: Map each `<task>/<dataset>` to its SuperGLUE subtask directory.
SUBTASK_DIRS: dict[str, str] = {
    "nli/cb": "CB",
    "nli/rte": "RTE",
    "qa/boolq": "BoolQ",
    "qa/multirc": "MultiRC",
    "coref/wsc": "WSC",
    "wsd/wic": "WiC",
    "commonsense/copa": "COPA",
}

#: A source location: a directory on disk, or a folder inside a downloaded zip.
SourcePath = Path | zipfile.Path

#: Folder inside the downloaded zips that holds the subtask folders.
_ZIP_SUBTASK_PARENT = "json"

#: Variant subdirectory candidates for each `--variant` value. A downloaded
#: `<candidate>.zip` stands in for the directory when it is not unpacked.
VARIANT_DIRS: dict[str, tuple[str, ...]] = {
    "humant": ("SuperGLUE-HumanT", "HumanT"),
    "googlemt": ("SuperGLUE-GoogleMT", "GoogleMT"),
}

#: Source filenames to try (per split) inside each subtask directory. The
#: unlabelled source `test` files are deliberately absent: they are never read.
_SPLIT_FILENAMES: dict[str, tuple[str, ...]] = {
    SPLIT_TRAIN: ("train.jsonl", "train.json"),
    SPLIT_VAL: ("val.jsonl", "val.json"),
}

# ===============================
# Helper functions
# ===============================


def coerce_bool(value: Any) -> bool | None:
    """Coerce common boolean spellings to `bool`.

    The SuperGLUE-SL bundles spell the boolean labels of BoolQ, MultiRC, WSC and
    WiC inconsistently, so native booleans, numeric 0/1, the string spellings
    in `_TRUE_TOKENS` / `_FALSE_TOKENS` (case-insensitive, trimmed) and 0/1
    written as a decimal string (`"1.0"`, MultiRC's `"0,0"`) are all accepted.

    Args:
        value: A value pulled from a record.

    Returns:
        `True` or `False` for recognized inputs, None otherwise.
    """
    # native and numeric values
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value) if value in (0, 1) else None

    # string spellings, then 0/1 written with a dot or comma decimal
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUE_TOKENS:
            return True
        if lowered in _FALSE_TOKENS:
            return False
        try:
            number = float(lowered.replace(",", "."))
        except ValueError:
            return None
        return bool(number) if number in (0, 1) else None
    return None


def _allowed(label: Any, allow: set[str] | None) -> Any:
    """Return *label* when it is a recognised gold label, None otherwise.

    Args:
        label: The parsed label, or None when the record has none.
        allow: The entry's label allow-list as strings, or None for no closed set.

    Returns:
        The label unchanged, or None when it is missing or outside `allow`.
    """
    if label is None or (allow is not None and str(label) not in allow):
        return None
    return label


def _copa_label(value: Any) -> int | None:
    """Parse a COPA choice index, accepting an int or a string of digits.

    Args:
        value: The raw `label` value of a COPA record.

    Returns:
        The choice index, or None when the value is missing or not an index.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _find_variant_root(raw_dir: Path, variant: str, stack: ExitStack) -> SourcePath:
    """Return the directory, or the downloaded zip, holding the subtask folders.

    An unpacked variant directory wins over its zip. A zip is read in place,
    so conversion writes nothing under `raw/`.

    Args:
        raw_dir: Root of the SuperGLUE-SL raw bundle (`<roots.raw>/superglue_sl`).
        variant: One of `humant` / `googlemt`.
        stack: Exit stack that closes an opened zip when conversion ends.

    Returns:
        The variant directory, or the root of the variant's zip.

    Raises:
        FileNotFoundError: If no candidate matches on disk.
    """
    # look for a variant folder, then its zip, else the bundle root
    candidates = VARIANT_DIRS.get(variant, ())
    for name in candidates:
        path = raw_dir / name
        if path.is_dir():
            return path
    for name in candidates:
        archive = raw_dir / f"{name}.zip"
        if archive.is_file():
            return zipfile.Path(stack.enter_context(zipfile.ZipFile(archive)))
    if (raw_dir / "BoolQ").is_dir():
        return raw_dir
    raise FileNotFoundError(
        f"Could not find SuperGLUE {variant!r} variant directory or zip in {raw_dir}. Tried: {candidates}."
    )


def _find_subtask_dir(variant_root: SourcePath, subtask: str) -> SourcePath | None:
    """Return the subtask folder matching *subtask* case-insensitively.

    The folder sits directly under the variant root or under its `json/`
    folder, as in the downloaded zips.

    Args:
        variant_root: Variant root.
        subtask: Canonical subtask name (e.g. `BoolQ`).

    Returns:
        The matching folder, or None when absent.
    """
    for parent in (variant_root, variant_root / _ZIP_SUBTASK_PARENT):
        if not parent.is_dir():
            continue
        for child in parent.iterdir():
            if child.is_dir() and child.name.lower() == subtask.lower():
                return child
    return None


def _route_source_splits(targets: list[str]) -> list[tuple[str, list[str]]]:
    """Map each labelled source split to the output splits its records go to.

    Args:
        targets: Target split names after the role gate.

    Returns:
        `(source_split, output_splits)` pairs in reading order. A record of the
        source split is hashed across `output_splits`; a single name means the
        records keep that split.
    """
    eval_targets = [split for split in targets if split != SPLIT_TRAIN]
    routes: list[tuple[str, list[str]]] = []
    if SPLIT_TRAIN in targets:
        routes.append((SPLIT_TRAIN, [SPLIT_TRAIN]))
    elif eval_targets:
        routes.append((SPLIT_TRAIN, eval_targets))
    if eval_targets:
        routes.append((SPLIT_VAL, eval_targets))
    return routes


def _source_path_for_split(subtask_dir: SourcePath, split: str) -> SourcePath | None:
    """Return the source JSONL path for *split* inside *subtask_dir*.

    Args:
        subtask_dir: Per-subtask directory.
        split: Source split name (`train` / `val`).

    Returns:
        First existing candidate path, or None when absent.
    """
    # a zip member is not a `Path`, so the shared disk-path finder does not apply
    candidates = (subtask_dir / name for name in _SPLIT_FILENAMES.get(split, ()))
    return next((path for path in candidates if path.exists()), None)


def _iter_source_records(path: SourcePath) -> Iterator[dict[str, Any]]:
    """Yield the JSON records of a source file on disk or inside a zip.

    Args:
        path: The source JSONL file.

    Yields:
        Parsed JSON records, skipping blank lines.
    """
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _members(container: Any) -> Iterable[Any]:
    """Return the items of a MultiRC list, or the values of one keyed by index.

    Args:
        container: A `questions` or `answers` value: a list, a dict keyed by
            index, or None.

    Returns:
        The items in source order.
    """
    if isinstance(container, dict):
        return container.values()
    return container or []


# ===============================
# Record converters
# ===============================


def _convert_nli(
    record: dict[str, Any],
    example_id: str,
    allow: set | None,
) -> NliExample | None:
    """Convert one CB/RTE record to an `NliExample`.

    Args:
        record: Source record.
        example_id: The example's id, unique within the entry.
        allow: Optional label allow-list.

    Returns:
        The `NliExample`, or None when required fields are missing or the label
        is missing or outside `allow`.
    """
    premise = record.get("premise")
    hypothesis = record.get("hypothesis")
    raw_label = record.get("label")
    label = _allowed(str(raw_label) if raw_label not in (None, "") else None, allow)
    if premise is None or hypothesis is None or label is None:
        return None
    return NliExample(
        id=example_id,
        premise=str(premise),
        hypothesis=str(hypothesis),
        label=label,
    )


def _convert_boolq(
    record: dict[str, Any],
    example_id: str,
    allow: set | None,
) -> QaBooleanExample | None:
    """Convert one BoolQ record to a `QaBooleanExample`.

    Args:
        record: Source record.
        example_id: The example's id, unique within the entry.
        allow: Optional label allow-list.

    Returns:
        The `QaBooleanExample`, or None when required fields are missing or the
        label is missing or unrecognised.
    """
    passage = record.get("passage") or record.get("paragraph")
    question = record.get("question")
    label = _allowed(coerce_bool(record.get("label")), allow)
    if passage is None or question is None or label is None:
        return None
    return QaBooleanExample(
        id=example_id,
        passage=str(passage),
        question=str(question),
        label=label,
    )


def _convert_wsc(
    record: dict[str, Any],
    example_id: str,
    allow: set | None,
) -> CorefExample | None:
    """Convert one WSC record to a `CorefExample`.

    Args:
        record: Source record with `target` span1/span2 fields.
        example_id: The example's id, unique within the entry.
        allow: Optional label allow-list.

    Returns:
        The `CorefExample`, or None when required fields are missing or the
        label is missing or unrecognised.
    """
    # read the fields, preferring the nested target
    text = record.get("text")
    target = record.get("target") or {}
    span1_text = target.get("span1_text") or record.get("span1_text")
    span2_text = target.get("span2_text") or record.get("span2_text")
    span1_index = target.get("span1_index", record.get("span1_index"))
    span2_index = target.get("span2_index", record.get("span2_index"))
    label = _allowed(coerce_bool(record.get("label")), allow)
    if text is None or span1_text is None or span2_text is None or label is None:
        return None

    # build the span dicts
    span1: dict[str, Any] = {"text": str(span1_text)}
    span2: dict[str, Any] = {"text": str(span2_text)}
    if span1_index is not None:
        span1["start"] = int(span1_index)
        span1["end"] = int(span1_index) + len(str(span1_text).split())
    if span2_index is not None:
        span2["start"] = int(span2_index)
        span2["end"] = int(span2_index) + len(str(span2_text).split())
    return CorefExample(
        id=example_id,
        text=str(text),
        span1=span1,
        span2=span2,
        label=label,
    )


def _convert_wic(
    record: dict[str, Any],
    example_id: str,
    allow: set | None,
) -> WsdExample | None:
    """Convert one WiC record to a `WsdExample`.

    Args:
        record: Source record.
        example_id: The example's id, unique within the entry.
        allow: Optional label allow-list.

    Returns:
        The `WsdExample`, or None when required fields are missing or the label
        is missing or unrecognised.
    """
    sentence1 = record.get("sentence1")
    sentence2 = record.get("sentence2")
    word = record.get("word")
    label = _allowed(coerce_bool(record.get("label")), allow)
    if sentence1 is None or sentence2 is None or word is None or label is None:
        return None
    return WsdExample(
        id=example_id,
        sentence1=str(sentence1),
        sentence2=str(sentence2),
        word=str(word),
        label=label,
    )


def _convert_copa(
    record: dict[str, Any],
    example_id: str,
    allow: set | None,
) -> CommonsenseCopaExample | None:
    """Convert one COPA record to a `CommonsenseCopaExample`.

    Args:
        record: Source record.
        example_id: The example's id, unique within the entry.
        allow: Optional label allow-list (the registry's COPA labels are `[0, 1]`).

    Returns:
        The `CommonsenseCopaExample`, or None when required fields are missing or
        the label is missing or not an allowed choice index.
    """
    premise = record.get("premise")
    choice1 = record.get("choice1")
    choice2 = record.get("choice2")
    question = record.get("question", "cause")
    label = _allowed(_copa_label(record.get("label")), allow)
    if premise is None or choice1 is None or choice2 is None or label is None:
        return None
    return CommonsenseCopaExample(
        id=example_id,
        premise=str(premise),
        choice1=str(choice1),
        choice2=str(choice2),
        question=str(question),
        label=label,
    )


def _convert_multirc(
    record: dict[str, Any],
    passage_id: str,
    allow: set[str] | None,
) -> list[QaBooleanExample | None]:
    """Flatten one MultiRC passage into per-answer `QaBooleanExample` rows.

    Args:
        record: Native MultiRC record with nested
            `passage.questions[].answers[]` structure; the downloaded bundles
            key the questions and answers by index instead of listing them.
        passage_id: The passage's id, unique within the entry; each answer's id
            adds the positions of its question and answer.
        allow: Optional label allow-list.

    Returns:
        One `QaBooleanExample` per `(passage, question, answer)` triple, or None
        for an answer whose label is missing or unrecognised.
    """
    # read the passage fields
    passage = record.get("passage") or {}
    paragraph_text = passage.get("text", "")
    examples: list[QaBooleanExample | None] = []
    for q_pos, question in enumerate(_members(passage.get("questions"))):
        q_text = question.get("question", "")
        for a_pos, answer in enumerate(_members(question.get("answers"))):
            # build an id unique within the entry
            example_id = f"{passage_id}-q{q_pos}-a{a_pos}"

            # one row per answer, None when it has no gold label
            label = _allowed(coerce_bool(answer.get("label")), allow)
            if label is None:
                examples.append(None)
                continue
            combined_question = f"{q_text}\n{answer.get('text', '')}".strip()
            examples.append(
                QaBooleanExample(
                    id=example_id,
                    passage=str(paragraph_text),
                    question=combined_question,
                    label=label,
                )
            )
    return examples


def _convert_source_file(
    src_path: SourcePath,
    key: str,
    split: str,
    outputs: list[str],
    allow: set[str] | None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield `(output_split, example)` pairs for one labelled source file.

    Each record's split key, `<subtask>/<source split>/<index>`, is hashed
    across `outputs`, so all answers of a MultiRC passage share one split. The
    example id names the source split and the record's position, since the
    source `idx` repeats within a file. The counts are logged once the file is
    read: examples kept and records with a gold label at `info` (for MultiRC
    the records are passages), dropped examples at `warning`.

    Args:
        src_path: The source JSONL file.
        key: Entry key `<task>/<dataset>`.
        split: Source split name (`train` / `val`).
        outputs: Output splits the file's records are hashed across.
        allow: Optional label allow-list.

    Yields:
        `(output_split, example_dict)` pairs.
    """
    # convert each record, counting what is kept and dropped
    subtask = SUBTASK_DIRS[key]
    dataset = key.split("/", 1)[1]
    convert = _RECORD_CONVERTERS[key]
    kept = dropped = labelled = 0
    for index, record in enumerate(_iter_source_records(src_path)):
        output = assign_hash_split(f"{subtask}/{split}/{index}", outputs)
        result = convert(record, f"{dataset}:{split}:{index}", allow)
        examples = result if isinstance(result, list) else [result]
        dropped += sum(example is None for example in examples)
        kept_here = [example for example in examples if example is not None]
        labelled += bool(kept_here)
        kept += len(kept_here)
        for example in kept_here:
            yield output, dict(example)

    # report the counts
    logger.info(
        "%s: kept %d example(s) from %d labelled record(s) of source split %r: %s",
        key,
        kept,
        labelled,
        split,
        src_path,
    )
    if dropped:
        logger.warning(
            "%s: dropped %d record(s) of source split %r with no recognised gold label or a missing field: %s",
            key,
            dropped,
            split,
            src_path,
        )


# ===============================
# Converter class
# ===============================

#: Per-task-family record converter callable, keyed by `<task>/<dataset>`.
#: Each returns the example dict, or None when a required field or the gold
#: label is missing; MultiRC returns a list of those, one per answer.
_RECORD_CONVERTERS: dict[
    str,
    Callable[[dict[str, Any], str, set | None], Any],
] = {
    "nli/cb": _convert_nli,
    "nli/rte": _convert_nli,
    "qa/boolq": _convert_boolq,
    "qa/multirc": _convert_multirc,
    "coref/wsc": _convert_wsc,
    "wsd/wic": _convert_wic,
    "commonsense/copa": _convert_copa,
}


@register_converter("superglue")
class SuperglueConverter(TaskConverter):
    """Converter for the SuperGLUE-SL subtask families."""

    name = "superglue"
    split_policy = SplitPolicy.SOURCE
    description = (
        "Convert SuperGLUE-SL subtasks into per-split task JSONL under <roots.tasks>/<task>/<dataset>/<split>.jsonl.gz."
    )

    def iter_examples(
        self,
        entry: TaskEntry,
        roots: TasksRoots,
        ctx: ConvertContext,
        splits: list[str],
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield `(output_split, example)` pairs for one SuperGLUE entry.

        Only the labelled source `train` and `val` files are read; the
        unlabelled source `test` file never is. `_route_source_splits` says
        which output splits each source file feeds, and `_convert_source_file`
        hashes each record's split key across them. A record without a
        recognised gold label is dropped, never given a default, and the
        counts are logged per source file.

        Args:
            entry: Task entry assigned to `superglue`.
            roots: Filesystem roots.
            ctx: Per-run options carrying the `variant` selection.
            splits: Target split names after the role gate.

        Yields:
            `(output_split, example_dict)` pairs for the SOURCE split policy.

        Raises:
            FileNotFoundError: If the SuperGLUE-SL bundle is missing.
            ValueError: If the entry has no registered subtask mapping or a
                non-`raw` source kind.
        """
        # guards: subtask mapping and source kind
        variant = ctx.options.get("variant", DEFAULT_VARIANT)
        key = f"{entry.task}/{entry.dataset}"
        subtask = SUBTASK_DIRS.get(key)
        if subtask is None:
            raise ValueError(f"No SuperGLUE subtask mapping registered for {key!r}.")

        if entry.source.kind != "raw":
            raise ValueError(f"superglue only supports source.kind='raw'; got {entry.source.kind!r} for {key}.")

        with ExitStack() as stack:
            # locate the subtask folder, on disk or inside the variant's zip
            bundle = roots.raw / entry.source.keys[0]
            variant_root = _find_variant_root(bundle, variant, stack)
            subtask_dir = _find_subtask_dir(variant_root, subtask)
            if subtask_dir is None:
                raise FileNotFoundError(f"Subtask directory {subtask!r} not found under {variant_root}.")

            # convert each labelled source file's records
            allow = label_allow_set(entry)
            for split, outputs in _route_source_splits(splits):
                src_path = _source_path_for_split(subtask_dir, split)
                if src_path is None:
                    logger.warning("No source file for split %r of %s in %s; skipping split.", split, key, subtask_dir)
                    continue

                yield from _convert_source_file(src_path, key, split, outputs, allow)
