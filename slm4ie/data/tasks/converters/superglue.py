"""SuperGLUE-SL (`superglue`) converter backend.

Turns the SuperGLUE-SL subtasks (NLI / QA / coref / COPA) into their
task-family `TypedDict` rows:

* `nli/cb` / `nli/rte`  -> `NliExample`
* `qa/boolq`              -> `QaBooleanExample`
* `qa/multirc`            -> `QaBooleanExample` (one row per passage/question/answer)
* `coref/wsc`             -> `CorefExample`
* `commonsense/copa`      -> `CommonsenseCopaExample`

The source `test` files of both bundles carry no gold labels, so they are
never read. The converter assigns each record's output split itself (the
SOURCE split policy) from the labelled source `train` and `val` files:

* an entry whose target splits hold `train` (`finetune_and_eval`,
  `finetune_only`) keeps source `train` as `train` and splits source `val`
  into `val` / `test`;
* a `held_out` entry pools source `train` and `val` and splits them into
  `val` / `test`.

Both splits hash the record's split key, `<subtask>/<source split>/<index>`.
MultiRC fine-tuning ranks labelled validation passages by hash because
independent buckets can leave the tiny test set empty. Other splits use
the run loop's `assign_hash_split`. A record without a recognised gold
label is dropped and counted, never given a default. Each example id names
the source split and the record's position in its source file, since the
source `idx` repeats within a file.

The distribution is expected under `<roots.raw>/superglue_sl/`, and the
`--variant` flag (default `humant`) selects the translated variant: the
downloaded zip (`SuperGLUE-HumanT.zip`), read in place, with each subtask's
`train.jsonl` and `val.jsonl` under `json/<Subtask>/`.
"""

import hashlib
import json
import logging
import zipfile
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from slm4ie.data.schema import (
    CommonsenseCopaExample,
    CorefExample,
    NliExample,
    QaBooleanExample,
)
from slm4ie.data.tasks.config import TaskEntry, TasksRoots
from slm4ie.data.tasks.run import (
    ConvertContext,
    SplitPolicy,
    TaskConverter,
    assign_hash_split,
    label_allow_set,
)
from slm4ie.data.tasks.splits import SPLIT_TEST, SPLIT_TRAIN, SPLIT_VAL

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
    "commonsense/copa": "COPA",
}

#: The downloaded zip of each `--variant` value.
VARIANT_ZIPS: dict[str, str] = {
    "humant": "SuperGLUE-HumanT.zip",
    "googlemt": "SuperGLUE-GoogleMT.zip",
}

#: Folder inside each zip that holds the subtask folders.
_ZIP_SUBTASK_PARENT = "json"

# ===============================
# Helper functions
# ===============================


def coerce_bool(value: Any) -> bool | None:
    """Coerce common boolean spellings to `bool`.

    The SuperGLUE-SL bundles spell the boolean labels of BoolQ, MultiRC and WSC
    inconsistently, so native booleans, numeric 0/1, the string spellings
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


def _iter_source_records(path: zipfile.Path) -> Iterator[dict[str, Any]]:
    """Yield the JSON records of a source file inside a zip.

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
    src_path: zipfile.Path,
    key: str,
    split: str,
    outputs: list[str],
    allow: set[str] | None,
    *,
    rank_passages: bool,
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
        rank_passages: Divide labelled validation passages by hash rank.

    Yields:
        `(output_split, example_dict)` pairs.
    """
    # convert each record, counting what is kept and dropped
    subtask = SUBTASK_DIRS[key]
    dataset = key.split("/", 1)[1]
    convert = _RECORD_CONVERTERS[key]
    passages: list[tuple[bytes, int, list[dict[str, Any]]]] = []
    kept = dropped = labelled = 0
    for index, record in enumerate(_iter_source_records(src_path)):
        split_key = f"{subtask}/{split}/{index}"
        result = convert(record, f"{dataset}:{split}:{index}", allow)
        examples = result if isinstance(result, list) else [result]
        dropped += sum(example is None for example in examples)
        kept_here = [example for example in examples if example is not None]
        labelled += bool(kept_here)
        kept += len(kept_here)
        if rank_passages and kept_here:
            digest = hashlib.blake2s(split_key.encode()).digest()
            passages.append((digest, index, kept_here))
            continue
        output = assign_hash_split(split_key, outputs)
        for example in kept_here:
            yield output, dict(example)

    # keep all answers together and give validation the odd passage
    passages.sort(key=lambda item: (item[0], item[1]))
    for rank, (_, _, answers) in enumerate(passages):
        output = SPLIT_TEST if rank < len(passages) // 2 else SPLIT_VAL
        for answer in answers:
            yield output, dict(answer)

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
    "commonsense/copa": _convert_copa,
}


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

        # locate the subtask folder inside the variant's zip
        archive = roots.raw / entry.source.keys[0] / VARIANT_ZIPS[variant]
        if not archive.is_file():
            raise FileNotFoundError(f"SuperGLUE {variant!r} zip not found: {archive}")
        with zipfile.ZipFile(archive) as bundle:
            subtask_dir = zipfile.Path(bundle) / _ZIP_SUBTASK_PARENT / subtask
            if not subtask_dir.is_dir():
                raise FileNotFoundError(f"Subtask folder {_ZIP_SUBTASK_PARENT}/{subtask} not found in {archive}.")

            # convert each labelled source file's records
            allow = label_allow_set(entry)
            for split, outputs in _route_source_splits(splits):
                # the unlabelled source `test` file is never read
                src_path = subtask_dir / f"{split}.jsonl"
                if not src_path.exists():
                    logger.warning("No source file for split %r of %s in %s; skipping split.", split, key, subtask_dir)
                    continue

                rank_passages = (
                    key == "qa/multirc"
                    and SPLIT_TRAIN in splits
                    and split == SPLIT_VAL
                    and set(outputs) == {SPLIT_VAL, SPLIT_TEST}
                )
                yield from _convert_source_file(src_path, key, split, outputs, allow, rank_passages=rank_passages)
