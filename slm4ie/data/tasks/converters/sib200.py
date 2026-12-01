"""SIB-200 (`sib200`) converter backend.

Turns the Slovene part of SIB-200 (`slv_Latn`) into `TopicExample` rows,
keeping its published train, dev and test split (`dev` becomes `val`):

    {"id": "sib200:548", "text": "...", "label": "sports"}

The source is the three tab-separated files under `<roots.raw>/<key>/`, each
with an `index_id`, a `category` and a `text` column. A text holding a quote is
CSV-quoted (wrapped in quotes, inner quotes doubled), which the reader undoes.
A sentence whose category
is not one of the entry's labels is refused and counted.
"""

import csv
import logging
from collections.abc import Iterator
from typing import Any

from slm4ie.data.schema import TopicExample
from slm4ie.data.tasks.config import TaskEntry, TasksRoots
from slm4ie.data.tasks.run import (
    ConvertContext,
    SplitPolicy,
    TaskConverter,
    label_allow_set,
    register_converter,
)

# ===============================
# Logging
# ===============================

logger = logging.getLogger(__name__)

# ===============================
# Constants
# ===============================

# output split -> its source file
SPLIT_FILES: dict[str, str] = {"train": "train.tsv", "val": "dev.tsv", "test": "test.tsv"}

# ===============================
# SIB-200 converter
# ===============================


@register_converter("sib200")
class Sib200Converter(TaskConverter):
    """Converter for SIB-200's Slovene part: one topic example per sentence, published split kept."""

    name = "sib200"
    split_policy = SplitPolicy.SOURCE
    description = (
        "Convert SIB-200 (slv_Latn) into per-split topic task JSONL under "
        "<roots.tasks>/<task>/<dataset>/<split>.jsonl.gz."
    )

    def iter_examples(
        self,
        entry: TaskEntry,
        roots: TasksRoots,
        ctx: ConvertContext,
        splits: list[str],
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield `(split, TopicExample)` pairs, one per accepted sentence.

        Args:
            entry: The SIB-200 task entry.
            roots: Filesystem roots.
            ctx: Per-run options (unused by this converter).
            splits: Target split names after the role gate.

        Yields:
            `(split_name, example)` pairs.

        Raises:
            ValueError: If the entry source kind is not `raw`, or a split is not one SIB-200 publishes.
            FileNotFoundError: If a split's file is missing.
        """
        if entry.source.kind != "raw":
            raise ValueError(f"sib200 only supports source.kind='raw'; got {entry.source.kind!r} for {entry.key}.")
        unknown = sorted(set(splits) - set(SPLIT_FILES))
        if unknown:
            raise ValueError(f"{entry.key}: splits {unknown} are not among SIB-200's {sorted(SPLIT_FILES)}")

        # read each split's sentences
        allow = label_allow_set(entry)
        refused = 0
        for split in splits:
            path = roots.raw / entry.source.keys[0] / SPLIT_FILES[split]
            if not path.is_file():
                raise FileNotFoundError(f"SIB-200 file for {entry.key} not found: {path}")
            with path.open(encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    if allow is not None and row["category"] not in allow:
                        refused += 1
                        continue
                    example = TopicExample(id=f"sib200:{row['index_id']}", text=row["text"], label=row["category"])
                    yield split, dict(example)

        # report the refused sentences
        if refused:
            logger.warning("%s: refused %d sentence(s) whose category is not among the labels", entry.key, refused)
