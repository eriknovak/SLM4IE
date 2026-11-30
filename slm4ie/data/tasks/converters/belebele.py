"""Belebele (`belebele`) converter backend.

Turns the Slovene part of Belebele (`slv_Latn`) into `ReadingMcExample` rows:

    {"id": "belebele:0", "passage": "...", "question": "...", "choices": ["...", "...", "...", "..."], "label": 0}

The source is `slv_Latn.jsonl` under `<roots.raw>/<key>/`, Belebele's only
split, so every question goes to test. The label is the zero-based index of the
correct choice, from the source's one-based `correct_answer_num`.
"""

from collections.abc import Iterator
from typing import Any

from slm4ie.data.schema import ReadingMcExample
from slm4ie.data.tasks.config import TaskEntry, TasksRoots
from slm4ie.data.tasks.run import (
    ConvertContext,
    SplitPolicy,
    TaskConverter,
    register_converter,
)
from slm4ie.data.tasks.splits import SPLIT_TEST, iter_jsonl

# ===============================
# Constants
# ===============================

SOURCE_FILE = "slv_Latn.jsonl"
CHOICE_FIELDS = ("mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4")

# ===============================
# Belebele converter
# ===============================


@register_converter("belebele")
class BelebeleConverter(TaskConverter):
    """Converter for Belebele's Slovene part: every question goes to test."""

    name = "belebele"
    split_policy = SplitPolicy.SOURCE
    description = (
        "Convert Belebele (slv_Latn) into reading-comprehension task JSONL under "
        "<roots.tasks>/<task>/<dataset>/test.jsonl.gz."
    )

    def iter_examples(
        self,
        entry: TaskEntry,
        roots: TasksRoots,
        ctx: ConvertContext,
        splits: list[str],
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield `("test", ReadingMcExample)` pairs, one per question.

        Args:
            entry: The Belebele task entry.
            roots: Filesystem roots.
            ctx: Per-run options (unused by this converter).
            splits: Target split names after the role gate; only `test` is written.

        Yields:
            `("test", example)` pairs.

        Raises:
            ValueError: If the entry source kind is not `raw`, or its splits are not just `test`.
            FileNotFoundError: If the source file is missing.
        """
        if entry.source.kind != "raw":
            raise ValueError(f"belebele only supports source.kind='raw'; got {entry.source.kind!r} for {entry.key}.")
        if splits != [SPLIT_TEST]:
            raise ValueError(f"{entry.key}: Belebele has only a test split; the entry declares {splits}")

        # read every question
        path = roots.raw / entry.source.keys[0] / SOURCE_FILE
        for index, record in enumerate(iter_jsonl(path)):
            example = ReadingMcExample(
                id=f"belebele:{index}",
                passage=record["flores_passage"],
                question=record["question"],
                choices=[record[field] for field in CHOICE_FIELDS],
                label=int(record["correct_answer_num"]) - 1,
            )
            yield SPLIT_TEST, dict(example)
