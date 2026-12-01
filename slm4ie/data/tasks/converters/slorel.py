"""SloREL (`slorel`) converter backend.

Turns the Slovene relation-extraction corpus SloREL 1.1 (CLARIN.SI handle
11356/1730) into `RelationExample` rows, one per sentence, keeping its
published train, validation and test split:

    {"id": "slorel:test-0", "text": "...",
     "entities": [{"id": "13", "start": 227, "end": 230, "label": "LEXICAL", "kb_id": "Q30"}],
     "relations": [{"head": "13", "tail": "12", "label": "P131"}]}

The source is the `SloREL.zip` bundle under `<roots.raw>/<key>/`, read in place.
Each split is one XML file of `<sentence>` elements with no common root, so it
is streamed: the 175 MB train file never sits in memory whole. The published
train and validation files each hold every sentence twice, the copy with its
mention ids renumbered, so a sentence that repeats an earlier one of its split
(same text, mentions and relations) is dropped and counted. A mention keeps
its WikiData id as `kb_id` when the source gives one. A relation's label is its
WikiData property; SloREL's `P0`, the pair of mentions with no relation, is
dropped, so a pair with no link has no relation. The news part (`24ur/`) carries
no relations and is not read.
"""

import logging
import zipfile
from collections.abc import Iterator
from typing import IO, Any
from xml.etree import ElementTree

from slm4ie.data.schema import EntityMention, RelationExample, RelationLink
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

ARCHIVE = "SloREL.zip"
# output split -> its member in the bundle
SPLIT_MEMBERS: dict[str, str] = {
    "train": "SloREL/train.xml",
    "val": "SloREL/validation.xml",
    "test": "SloREL/test.xml",
}
NO_RELATION = "P0"
# the source writes the string "None" for a mention with no WikiData id
NO_KB_ID = {"", "None"}
CHUNK_BYTES = 1 << 20

# ===============================
# Helper functions
# ===============================


def iter_sentence_elements(stream: IO[bytes]) -> Iterator[ElementTree.Element]:
    """Yield each `<sentence>` element of a SloREL split file, one at a time.

    Args:
        stream: The split file, opened in binary mode.

    Yields:
        Every `<sentence>` element in file order; each is cleared after use.
    """
    # the file is a run of sentences under an XML declaration: give it a root
    parser = ElementTree.XMLPullParser(events=("end",))
    first = stream.readline()
    parser.feed(b"<root>")
    if not first.lstrip().startswith(b"<?xml"):
        parser.feed(first)
    while chunk := stream.read(CHUNK_BYTES):
        parser.feed(chunk)
        yield from _finished_sentences(parser)
    parser.feed(b"</root>")
    yield from _finished_sentences(parser)


def _finished_sentences(parser: ElementTree.XMLPullParser) -> Iterator[ElementTree.Element]:
    """Yield the sentences *parser* has finished since the last call, clearing each."""
    for _, element in parser.read_events():
        if element.tag == "sentence":
            yield element
            element.clear()


def sentence_example(element: ElementTree.Element, example_id: str, allow: set[str] | None) -> tuple[dict, int]:
    """Build a `RelationExample` from one `<sentence>` element.

    Args:
        element: The sentence element.
        example_id: The example's id.
        allow: The relation labels kept, or None to keep every label but `P0`.

    Returns:
        The example and the number of relations dropped for a label outside `allow`.
    """
    entities = []
    for entity in element.iter("entity"):
        mention = EntityMention(
            id=entity.get("id"), start=int(entity.get("start")), end=int(entity.get("end")), label=entity.get("type")
        )
        kb_id = entity.get("kbID", "")
        if kb_id not in NO_KB_ID:
            mention["kb_id"] = kb_id
        entities.append(dict(mention))
    relations, unknown = [], 0
    for relation in element.iter("relation"):
        label = relation.get("kbID")
        if label == NO_RELATION:
            continue
        if allow is not None and label not in allow:
            unknown += 1
            continue
        link = dict(RelationLink(head=relation.get("left_id"), tail=relation.get("right_id"), label=label))
        # the source repeats some <relation> elements within a sentence
        if link not in relations:
            relations.append(link)
    example = RelationExample(id=example_id, text=element.get("text"), entities=entities, relations=relations)
    return dict(example), unknown


def content_key(example: dict[str, Any]) -> tuple:
    """Return what makes two SloREL examples the same sentence, whatever their mention ids.

    Args:
        example: A `RelationExample` as built by `sentence_example`.

    Returns:
        The text, the mentions and the relations, each relation by its mentions' spans.
    """
    spans = {e["id"]: (e["start"], e["end"], e["label"], e.get("kb_id")) for e in example["entities"]}
    relations = tuple(sorted((spans[r["head"]], spans[r["tail"]], r["label"]) for r in example["relations"]))
    return example["text"], tuple(sorted(spans.values(), key=str)), relations


# ===============================
# SloREL converter
# ===============================


@register_converter("slorel")
class SlorelConverter(TaskConverter):
    """Converter for SloREL: one relation example per sentence, published split kept."""

    name = "slorel"
    split_policy = SplitPolicy.SOURCE
    description = (
        "Convert SloREL into per-split relation task JSONL under <roots.tasks>/<task>/<dataset>/<split>.jsonl.gz."
    )

    def iter_examples(
        self,
        entry: TaskEntry,
        roots: TasksRoots,
        ctx: ConvertContext,
        splits: list[str],
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield `(split, RelationExample)` pairs from the SloREL bundle.

        Args:
            entry: The SloREL task entry.
            roots: Filesystem roots.
            ctx: Per-run options (unused by this converter).
            splits: Target split names after the role gate.

        Yields:
            `(split_name, example)` pairs.

        Raises:
            ValueError: If the entry source kind is not `raw`, or a split is not one SloREL publishes.
            FileNotFoundError: If the bundle is missing.
        """
        if entry.source.kind != "raw":
            raise ValueError(f"slorel only supports source.kind='raw'; got {entry.source.kind!r} for {entry.key}.")
        unknown_splits = sorted(set(splits) - set(SPLIT_MEMBERS))
        if unknown_splits:
            raise ValueError(f"{entry.key}: splits {unknown_splits} are not among SloREL's {sorted(SPLIT_MEMBERS)}")
        archive = roots.raw / entry.source.keys[0] / ARCHIVE
        if not archive.is_file():
            raise FileNotFoundError(f"SloREL bundle for {entry.key} not found: {archive}")

        # stream each split's sentences, dropping the repeats within the split
        allow = label_allow_set(entry)
        dropped = 0
        repeats: dict[str, int] = {}
        with zipfile.ZipFile(archive) as bundle:
            for split in splits:
                seen: set[tuple] = set()
                repeats[split] = 0
                with bundle.open(SPLIT_MEMBERS[split]) as stream:
                    for index, element in enumerate(iter_sentence_elements(stream)):
                        example, unknown = sentence_example(element, f"slorel:{split}-{index}", allow)
                        key = content_key(example)
                        if key in seen:
                            repeats[split] += 1
                            continue
                        seen.add(key)
                        dropped += unknown
                        yield split, example

        # report the repeated sentences and the relations with an unknown label
        logger.info("%s: dropped repeated sentences per split: %s", entry.key, repeats)
        if dropped:
            logger.warning("%s: dropped %d relation(s) with a label outside the entry's labels", entry.key, dropped)
