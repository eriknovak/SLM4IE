r"""SentiNews keyword set (`sentinews_keyphrase`) converter backend.

Turns the Slovenian keyword extraction dataset from SentiNews 1.0 (CLARIN.SI
handle 11356/1495) into `KeyphraseExample` rows:

    {"id": "sentinews_keyphrase:3f2a...", "text": "<title>\n\n<body>", "keyphrases": ["hrana", "podražitev"]}

The source is the two gzipped JSON-lines files under `<roots.raw>/<key>/`. An
example's text is the article's title and body, and its keyphrases are the
`;`-separated keywords. The id is a hash of the body, so a repeated article
keeps one id: its later copies are dropped, as is a train article whose body
also stands in test. Source test stays test; source train is hash-split into
train and val by the id.
"""

import hashlib
import logging
from collections.abc import Iterator
from typing import Any

from slm4ie.data.schema import KeyphraseExample
from slm4ie.data.tasks.config import TaskEntry, TasksRoots
from slm4ie.data.tasks.run import (
    ConvertContext,
    SplitPolicy,
    TaskConverter,
    assign_source_split,
    register_converter,
)
from slm4ie.data.tasks.splits import iter_jsonl

# ===============================
# Logging
# ===============================

logger = logging.getLogger(__name__)

# ===============================
# Constants
# ===============================

TRAIN_FILE = "slovenian_train.json.gz"
TEST_FILE = "slovenian_test.json.gz"
# source file -> the output splits its articles may go to; test is read first to drop its twins from train
SOURCE_SPLITS: dict[str, tuple[str, ...]] = {TEST_FILE: ("test",), TRAIN_FILE: ("train", "val")}
ID_HEX_CHARS = 16

# ===============================
# Helper functions
# ===============================


def article_id(body: str) -> str:
    """Return the stable id of an article, a hash of its body.

    Args:
        body: The article's body text.

    Returns:
        `sentinews_keyphrase:` followed by the first hex characters of the body's BLAKE2s digest.
    """
    return "sentinews_keyphrase:" + hashlib.blake2s(body.encode("utf-8")).hexdigest()[:ID_HEX_CHARS]


# ===============================
# SentiNews keyphrase converter
# ===============================


@register_converter("sentinews_keyphrase")
class SentinewsKeyphraseConverter(TaskConverter):
    """Converter for the SentiNews keyword set: test kept, train hash-split into train and val."""

    name = "sentinews_keyphrase"
    split_policy = SplitPolicy.SOURCE
    description = (
        "Convert the SentiNews keyword set into per-split keyphrase task JSONL under "
        "<roots.tasks>/<task>/<dataset>/<split>.jsonl.gz."
    )

    def iter_examples(
        self,
        entry: TaskEntry,
        roots: TasksRoots,
        ctx: ConvertContext,
        splits: list[str],
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield `(split, KeyphraseExample)` pairs from the two source files.

        Args:
            entry: The SentiNews keyphrase task entry.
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
            raise ValueError(
                f"sentinews_keyphrase only supports source.kind='raw'; got {entry.source.kind!r} for {entry.key}."
            )

        # read test, then train, keeping the first copy of each article
        seen: set[str] = set()
        repeated = 0
        for filename, candidates in SOURCE_SPLITS.items():
            path = roots.raw / entry.source.keys[0] / filename
            if not path.is_file():
                raise FileNotFoundError(f"SentiNews keyword file for {entry.key} not found: {path}")
            kept = any(split in splits for split in candidates)
            for record in iter_jsonl(path):
                example_id = article_id(record["body"])
                if example_id in seen:
                    repeated += 1
                    continue
                seen.add(example_id)
                if not kept:
                    continue
                keyphrases = list(dict.fromkeys(k.strip() for k in record["keywords"].split(";") if k.strip()))
                text = f"{record['title']}\n\n{record['body']}"
                example = KeyphraseExample(id=example_id, text=text, keyphrases=keyphrases)
                yield assign_source_split(example_id, candidates, splits), dict(example)

        # report the repeated articles
        logger.info("%s: dropped %d repeated article(s)", entry.key, repeated)
