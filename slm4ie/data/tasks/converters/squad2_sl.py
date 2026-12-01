"""Slovene SQuAD 2.0 (`squad2_sl`) converter backend.

Turns the machine-translated Slovene SQuAD 2.0 (CLARIN.SI handle 11356/1756)
into `ExtractiveQaExample` rows:

    {"id": "squad2_sl:56ddde6b9a695914005b9628", "context": "...", "question": "...",
     "answers": [{"text": "Franciji", "start": 147}]}

The source is the two JSON files under `<roots.raw>/<key>/`, each a flat list of
questions. Source train stays train; the source dev set is hash-split by
article title into val and test, so the questions on one article land in the
same split. Translation moved some answers: an answer is kept where its text
stands at its offset, else at the first place its text occurs in the context,
else dropped. A question that had answers and keeps none is dropped too, since
an empty list would mark it unanswerable.
"""

import json
import logging
from collections.abc import Iterator
from typing import Any

from slm4ie.data.schema import Answer, ExtractiveQaExample
from slm4ie.data.tasks.config import TaskEntry, TasksRoots
from slm4ie.data.tasks.run import (
    ConvertContext,
    SplitPolicy,
    TaskConverter,
    assign_source_split,
    register_converter,
)

# ===============================
# Logging
# ===============================

logger = logging.getLogger(__name__)

# ===============================
# Constants
# ===============================

# source file -> the output splits its questions may go to
SOURCE_SPLITS: dict[str, tuple[str, ...]] = {
    "squad2-slo-mt-train.json": ("train",),
    "squad2-slo-mt-dev.json": ("val", "test"),
}

# ===============================
# Helper functions
# ===============================


def aligned_answers(context: str, texts: list[str], starts: list[int]) -> tuple[list[Answer], int, int]:
    """Return a question's answers that occur in its context, each at a true offset.

    Args:
        context: The passage.
        texts: The answer texts.
        starts: The answer offsets, parallel to `texts`.

    Returns:
        The kept answers without repeats, the number moved to where their text
        occurs, and the number dropped because their text is empty or does not occur.
    """
    answers: list[Answer] = []
    moved = dropped = 0
    for text, start in zip(texts, starts, strict=True):
        # an empty text matches any offset, so it is refused before the check
        if not text:
            dropped += 1
            continue
        if context[start : start + len(text)] != text:
            start = context.find(text)
            if start < 0:
                dropped += 1
                continue
            moved += 1
        answer = Answer(text=text, start=start)
        if answer not in answers:
            answers.append(answer)
    return answers, moved, dropped


# ===============================
# Slovene SQuAD 2.0 converter
# ===============================


@register_converter("squad2_sl")
class Squad2SlConverter(TaskConverter):
    """Converter for the Slovene SQuAD 2.0: train kept, dev hash-split by article into val and test."""

    name = "squad2_sl"
    split_policy = SplitPolicy.SOURCE
    description = (
        "Convert the Slovene SQuAD 2.0 into per-split extractive-QA task JSONL under "
        "<roots.tasks>/<task>/<dataset>/<split>.jsonl.gz."
    )

    def iter_examples(
        self,
        entry: TaskEntry,
        roots: TasksRoots,
        ctx: ConvertContext,
        splits: list[str],
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield `(split, ExtractiveQaExample)` pairs from the two source files.

        Args:
            entry: The Slovene SQuAD 2.0 task entry.
            roots: Filesystem roots.
            ctx: Per-run options (unused by this converter).
            splits: Target split names after the role gate.

        Yields:
            `(split_name, example)` pairs.

        Raises:
            ValueError: If the entry source kind is not `raw`.
            FileNotFoundError: If a source file is missing.
        """
        if entry.source.kind != "raw":
            raise ValueError(f"squad2_sl only supports source.kind='raw'; got {entry.source.kind!r} for {entry.key}.")

        # read each source file the role gate keeps
        moved = dropped = lost = 0
        for filename, candidates in SOURCE_SPLITS.items():
            if not any(split in splits for split in candidates):
                continue
            path = roots.raw / entry.source.keys[0] / filename
            if not path.is_file():
                raise FileNotFoundError(f"Slovene SQuAD 2.0 file for {entry.key} not found: {path}")
            with path.open(encoding="utf-8") as fh:
                questions = json.load(fh)["data"]
            for question in questions:
                texts, starts = question["answers"]["text"], question["answers"]["answer_start"]
                answers, n_moved, n_dropped = aligned_answers(question["context"], texts, starts)
                moved, dropped = moved + n_moved, dropped + n_dropped
                if texts and not answers:
                    lost += 1
                    continue
                example = ExtractiveQaExample(
                    id=f"squad2_sl:{question['id']}",
                    context=question["context"],
                    question=question["question"],
                    answers=answers,
                )
                yield assign_source_split(question["title"], candidates, splits), dict(example)

        # report the answers translation moved or lost
        logger.info(
            "%s: moved %d answer(s) to where their text occurs, dropped %d, and %d question(s) with none left",
            entry.key,
            moved,
            dropped,
            lost,
        )
