"""SI-NLI (`si_nli`) converter backend.

Turns the Slovene natural-language-inference set SI-NLI (CLARIN.SI handle
11356/1707) into `NliExample` rows:

    {"id": "si_nli:P4392", "premise": "...", "hypothesis": "...", "label": "entailment"}

The source is the `SI-NLI.zip` bundle under `<roots.raw>/<key>/`, read in place.
Its test labels are hidden behind the SloBENCH leaderboard, so source train
stays train and the labelled source dev is hash-split into val and test. The
hash key is the premise: SI-NLI writes three hypotheses per premise, and all
three land in the same split. A row whose label is not one of the entry's
labels is refused and counted.
"""

import csv
import io
import logging
import zipfile
from collections.abc import Iterator
from typing import Any

from slm4ie.data.schema import NliExample
from slm4ie.data.tasks.config import TaskEntry, TasksRoots
from slm4ie.data.tasks.run import (
    ConvertContext,
    SplitPolicy,
    TaskConverter,
    assign_source_split,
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

ARCHIVE = "SI-NLI.zip"
# source member -> the output splits its rows may go to
SOURCE_SPLITS: dict[str, tuple[str, ...]] = {
    "SI-NLI/train.tsv": ("train",),
    "SI-NLI/dev.tsv": ("val", "test"),
}

# ===============================
# SI-NLI converter
# ===============================


@register_converter("si_nli")
class SiNliConverter(TaskConverter):
    """Converter for SI-NLI: train kept, the labelled dev hash-split into val and test."""

    name = "si_nli"
    split_policy = SplitPolicy.SOURCE
    description = "Convert SI-NLI into per-split NLI task JSONL under <roots.tasks>/<task>/<dataset>/<split>.jsonl.gz."

    def iter_examples(
        self,
        entry: TaskEntry,
        roots: TasksRoots,
        ctx: ConvertContext,
        splits: list[str],
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield `(split, NliExample)` pairs from the SI-NLI bundle.

        Args:
            entry: The SI-NLI task entry.
            roots: Filesystem roots.
            ctx: Per-run options (unused by this converter).
            splits: Target split names after the role gate.

        Yields:
            `(split_name, example)` pairs.

        Raises:
            ValueError: If the entry source kind is not `raw`.
            FileNotFoundError: If the bundle is missing.
        """
        if entry.source.kind != "raw":
            raise ValueError(f"si_nli only supports source.kind='raw'; got {entry.source.kind!r} for {entry.key}.")
        archive = roots.raw / entry.source.keys[0] / ARCHIVE
        if not archive.is_file():
            raise FileNotFoundError(f"SI-NLI bundle for {entry.key} not found: {archive}")

        # read each labelled source split the role gate keeps
        allow = label_allow_set(entry)
        refused = 0
        with zipfile.ZipFile(archive) as bundle:
            for member, candidates in SOURCE_SPLITS.items():
                if not any(split in splits for split in candidates):
                    continue
                with bundle.open(member) as raw:
                    rows = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"), delimiter="\t")
                    for row in rows:
                        if allow is not None and row["label"] not in allow:
                            refused += 1
                            continue
                        split = assign_source_split(row["premise"], candidates, splits)
                        example = NliExample(
                            id=f"si_nli:{row['pair_id']}",
                            premise=row["premise"],
                            hypothesis=row["hypothesis"],
                            label=row["label"],
                        )
                        yield split, dict(example)

        # report the refused rows
        if refused:
            logger.warning("%s: refused %d row(s) whose label is not among %s", entry.key, refused, sorted(allow))
