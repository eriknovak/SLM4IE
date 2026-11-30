"""Universal Dependencies treebank (`conllu`) converter backend.

Turns the UPOS tags of a Universal Dependencies treebank into `PosExample`
rows, one per sentence, keeping the treebank's published split:

    {"id": "ssj486.2609.9284", "words": ["S", "to", "prispodobo"], "tags": ["ADP", "DET", "NOUN"]}

The source is the treebank's CoNLL-U files under `<roots.raw>/<key>/`, named
`<treebank>-ud-{train,dev,test}.conllu` as UD releases ship them; `dev` becomes
`val`. A word is a line whose id is an integer: multiword-token ranges
(`1-2`) and empty nodes (`1.1`) are skipped, so the words are the syntactic
words the UPOS tags belong to. A sentence with a tag outside the entry's labels
is refused, and the refusals are counted and logged.
"""

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from slm4ie.data.schema import PosExample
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

# output split -> the CoNLL-U file suffix UD releases use for it
FILE_SUFFIXES: dict[str, str] = {"train": "-ud-train.conllu", "val": "-ud-dev.conllu", "test": "-ud-test.conllu"}
FORM_COLUMN = 1
UPOS_COLUMN = 3

# ===============================
# Helper functions
# ===============================


def iter_sentences(path: Path) -> Iterator[tuple[str | None, list[str], list[str]]]:
    """Yield the id, words and UPOS tags of every sentence in a CoNLL-U file.

    Args:
        path: The CoNLL-U file.

    Yields:
        `(sent_id, words, tags)` per sentence; `sent_id` is None when the
        sentence has no `# sent_id` comment.
    """
    sent_id: str | None = None
    words: list[str] = []
    tags: list[str] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                if words:
                    yield sent_id, words, tags
                sent_id, words, tags = None, [], []
            elif line.startswith("# sent_id"):
                sent_id = line.split("=", 1)[1].strip()
            elif not line.startswith("#"):
                columns = line.split("\t")
                if columns[0].isdigit():
                    words.append(columns[FORM_COLUMN])
                    tags.append(columns[UPOS_COLUMN])
    if words:
        yield sent_id, words, tags


def _treebank_file(directory: Path, split: str) -> Path:
    """Return the one CoNLL-U file of *split* in *directory*.

    Raises:
        FileNotFoundError: If no file, or more than one, ends with the split's suffix.
    """
    matches = sorted(directory.glob(f"*{FILE_SUFFIXES[split]}"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one *{FILE_SUFFIXES[split]} file in {directory}; found {matches}")
    return matches[0]


# ===============================
# CoNLL-U converter
# ===============================


@register_converter("conllu")
class ConlluConverter(TaskConverter):
    """Converter for Universal Dependencies treebanks: one POS example per sentence, published split kept."""

    name = "conllu"
    split_policy = SplitPolicy.SOURCE
    description = (
        "Convert the UPOS tags of a Universal Dependencies treebank into per-sentence task JSONL under "
        "<roots.tasks>/<task>/<dataset>/<split>.jsonl.gz."
    )

    def iter_examples(
        self,
        entry: TaskEntry,
        roots: TasksRoots,
        ctx: ConvertContext,
        splits: list[str],
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield `(split, PosExample)` pairs, one per accepted sentence.

        Args:
            entry: The treebank's POS task entry.
            roots: Filesystem roots.
            ctx: Per-run options (unused by this converter).
            splits: Target split names after the role gate.

        Yields:
            `(split_name, example)` pairs.

        Raises:
            ValueError: If the entry source kind is not `raw`, or a split is
                not one a UD release ships.
            FileNotFoundError: If a split's CoNLL-U file is missing.
        """
        if entry.source.kind != "raw":
            raise ValueError(f"conllu only supports source.kind='raw'; got {entry.source.kind!r} for {entry.key}.")
        unknown = sorted(set(splits) - set(FILE_SUFFIXES))
        if unknown:
            raise ValueError(f"{entry.key}: splits {unknown} are not among the treebank's {sorted(FILE_SUFFIXES)}")

        # read each split's file, refusing sentences with an unknown tag
        allow = label_allow_set(entry)
        directory = roots.raw / entry.source.keys[0]
        refused = 0
        for split in splits:
            path = _treebank_file(directory, split)
            for index, (sent_id, words, tags) in enumerate(iter_sentences(path)):
                if allow is not None and not set(tags) <= allow:
                    refused += 1
                    continue
                example_id = sent_id or f"{entry.dataset}:{split}-{index}"
                yield split, dict(PosExample(id=example_id, words=words, tags=tags))

        # report the refused sentences
        if refused:
            logger.warning("%s: refused %d sentence(s) with a tag outside the entry's labels", entry.key, refused)
