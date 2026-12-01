"""SentiCoref (`senticoref`) converter backend.

Turns the Slovene entity-level sentiment corpus SentiCoref 1.0 (CLARIN.SI
handle 11356/1285) into `EntitySentimentExample` rows, one per entity with a
sentiment annotation:

    {"id": "senticoref:1:e7", "text": "...", "mentions": [{"start": 107, "end": 123}, ...],
     "entity_label": "PER", "label": "positive"}

The source is the `SentiCoref_1.0.zip` bundle under `<roots.raw>/<key>/`, read
in place: one WebAnno TSV 3.2 file per news article, whose columns hold the
named-entity, sentiment and coreference layers. An entity is a coreference
chain; its sentiment sits on one of its mentions, and every mention of the
chain becomes a span of the example. A sentiment span that is no chain's
mention joins the one chain whose mention it overlaps, else makes an entity of
that span alone. The entity's label is the most frequent label of the named
entities that equal one of its mentions; without one, the label of the named
entities inside its mentions when they agree. An entity with no such label, or
with several disagreeing ones, is dropped, as is one whose sentiments disagree.
The five-point scale is
mapped to three labels: 1 and 2 are `negative`, 3 is `neutral`, 4 and 5 are
`positive`. SentiCoref publishes no split, so the run loop hash-splits the
articles: every entity of one article lands in the same split.
"""

import logging
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import PurePosixPath
from typing import Any

from slm4ie.data.schema import CharSpan, EntitySentimentExample
from slm4ie.data.tasks.config import TaskEntry, TasksRoots
from slm4ie.data.tasks.run import (
    ConvertContext,
    SplitPolicy,
    TaskConverter,
    register_converter,
)

# ===============================
# Logging
# ===============================

logger = logging.getLogger(__name__)

# ===============================
# Constants
# ===============================

ARCHIVE = "SentiCoref_1.0.zip"
# the five-point scale's leading digit -> the three-way label
SENTIMENT_LABELS: dict[str, str] = {"1": "negative", "2": "negative", "3": "neutral", "4": "positive", "5": "positive"}
# WebAnno TSV columns: token id, character offsets, form, named entity, sentiment, coreference link, chain
OFFSETS, NAMED_ENTITY, SENTIMENT, COREF_LINK = 1, 3, 4, 5
# a layer value, with the annotation id that joins the tokens of a multi-token span
_LAYER_VALUE = re.compile(r"^(?P<value>.*?)(?:\[(?P<id>\d+)\])?$")
# a coreference link `*->6-2`: chain 6, its mention 2
_COREF_LINK = re.compile(r"^\*->(?P<chain>\d+)-(?P<mention>\d+)")

# ===============================
# Helper functions
# ===============================


def _layer_spans(rows: list[list[str]], column: int) -> dict[tuple[str, str], list[int]]:
    """Group the tokens of one layer into its annotations.

    Args:
        rows: The token rows of one document.
        column: The layer's column.

    Returns:
        `(value, annotation key)` mapped to the token indexes it covers, in
        document order; a single-token annotation's key is its token index.
    """
    spans: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(rows):
        if row[column] in ("_", ""):
            continue
        for item in row[column].split("|"):
            match = _LAYER_VALUE.match(item)
            key = match["id"] or f"t{index}"
            spans.setdefault((match["value"], key), []).append(index)
    return spans


def document_entities(text: str, rows: list[list[str]]) -> Iterator[tuple[str, dict[str, Any] | None]]:
    """Yield each entity of one SentiCoref document with a sentiment annotation.

    Args:
        text: The document text the offsets index.
        rows: The document's token rows, split on tabs.

    Yields:
        `(entity key, fields)` per sentiment-annotated entity, where `fields`
        holds `mentions`, `entity_label` and `label`, or is None for an entity
        that is dropped (no agreeing named-entity label, or disagreeing sentiments).
    """
    offsets = [tuple(map(int, row[OFFSETS].split("-"))) for row in rows]

    # collect the chains' mentions and the named-entity and sentiment spans
    mentions: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        for item in row[COREF_LINK].split("|"):
            if match := _COREF_LINK.match(item):
                mentions[(match["chain"], match["mention"])].append(index)
    chain_of = {tuple(tokens): chain for (chain, _), tokens in mentions.items()}
    named = {tuple(tokens): label for (label, _), tokens in _layer_spans(rows, NAMED_ENTITY).items()}

    # attach each sentiment to the chain of the mention it equals, else to the
    # one chain whose mention it overlaps, else keep the span as its own entity
    sentiments: dict[str, list[str]] = defaultdict(list)
    spans_of: dict[str, list[tuple[int, ...]]] = {}
    for (value, _), tokens in _layer_spans(rows, SENTIMENT).items():
        chain = chain_of.get(tuple(tokens))
        if chain is None:
            overlapping = {c for (c, _), t in mentions.items() if set(t) & set(tokens)}
            chain = overlapping.pop() if len(overlapping) == 1 else None
        key = f"e{chain}" if chain is not None else f"s{tokens[0]}-{tokens[-1]}"
        sentiments[key].append(SENTIMENT_LABELS[value.strip()[:1]])
        if chain is not None:
            spans_of[key] = [tuple(t) for (c, _), t in mentions.items() if c == chain]
        else:
            spans_of[key] = [tuple(tokens)]

    # build one example per entity
    for key, labels in sentiments.items():
        entity_label = _entity_label(spans_of[key], named)
        if len(set(labels)) > 1 or entity_label is None:
            yield key, None
            continue
        spans = [CharSpan(start=offsets[span[0]][0], end=offsets[span[-1]][1]) for span in spans_of[key]]
        spans.sort(key=lambda span: span["start"])
        yield key, {"mentions": spans, "entity_label": entity_label, "label": labels[0]}


def _entity_label(spans: list[tuple[int, ...]], named: dict[tuple[int, ...], str]) -> str | None:
    """Return an entity's named-entity label from the named entities of its mentions.

    Args:
        spans: The entity's mentions as token-index tuples.
        named: Every named entity's token-index tuple mapped to its label.

    Returns:
        The most frequent label of the named entities that equal a mention;
        without one, the label of the named entities inside the mentions when
        they all agree; else None.
    """
    exact = Counter(named[span] for span in spans if span in named)
    if exact:
        return exact.most_common(1)[0][0]
    inside = {label for tokens, label in named.items() for span in spans if set(tokens) <= set(span)}
    return inside.pop() if len(inside) == 1 else None


def _read_document(raw: bytes) -> tuple[str, list[list[str]]]:
    """Return the text and the token rows of one WebAnno TSV document."""
    text, rows = "", []
    for line in raw.decode("utf-8").split("\n"):
        line = line.rstrip("\r")
        if line.startswith("#Text="):
            text = line[len("#Text=") :]
        elif line and not line.startswith("#"):
            rows.append(line.split("\t"))
    return text, rows


# ===============================
# SentiCoref converter
# ===============================


@register_converter("senticoref")
class SenticorefConverter(TaskConverter):
    """Converter for SentiCoref: one example per sentiment-annotated entity, articles hash-split."""

    name = "senticoref"
    split_policy = SplitPolicy.HASH
    description = (
        "Convert SentiCoref into per-split entity-sentiment task JSONL under "
        "<roots.tasks>/<task>/<dataset>/<split>.jsonl.gz."
    )

    def iter_examples(
        self,
        entry: TaskEntry,
        roots: TasksRoots,
        ctx: ConvertContext,
        splits: list[str],
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield `(article id, EntitySentimentExample)` pairs from the SentiCoref bundle.

        Args:
            entry: The SentiCoref task entry.
            roots: Filesystem roots.
            ctx: Per-run options (unused by this converter).
            splits: Target split names (unused; the run loop hashes each article id).

        Yields:
            `(article_id, example)` pairs the run loop hashes into splits.

        Raises:
            ValueError: If the entry source kind is not `raw`.
            FileNotFoundError: If the bundle is missing.
        """
        if entry.source.kind != "raw":
            raise ValueError(f"senticoref only supports source.kind='raw'; got {entry.source.kind!r} for {entry.key}.")
        archive = roots.raw / entry.source.keys[0] / ARCHIVE
        if not archive.is_file():
            raise FileNotFoundError(f"SentiCoref bundle for {entry.key} not found: {archive}")

        # read every article, skipping the archive's macOS metadata
        dropped = 0
        with zipfile.ZipFile(archive) as bundle:
            members = [n for n in bundle.namelist() if n.endswith(".tsv") and not n.startswith("__MACOSX")]
            for member in sorted(members, key=lambda name: (len(name), name)):
                article = f"senticoref:{PurePosixPath(member).stem}"
                text, rows = _read_document(bundle.read(member))
                for key, fields in document_entities(text, rows):
                    if fields is None:
                        dropped += 1
                        continue
                    example = EntitySentimentExample(id=f"{article}:{key}", text=text, **fields)
                    yield article, dict(example)

        # report the dropped entities
        if dropped:
            logger.info(
                "%s: dropped %d entit(ies) with no agreeing named-entity label or disagreeing sentiments",
                entry.key,
                dropped,
            )
