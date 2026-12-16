"""GLiNER span models: training records, Slovene task conversion and windowed prediction.

GLiNER scores every word span of a text, up to a width cap, against the label
names it is prompted with, so one model extracts labels it never trained on. Its
training record is a list of words and a list of `[start, end, label]` spans whose
start and end are inclusive word indices.

English training data comes from Pile-NER (`urchade/pile-mistral-v0.1`), pinned to
one revision. A span whose indices fall outside its text is dropped and counted,
since GLiNER would index past the words.

Slovene task examples carry character spans over a whole document. They are cut
into the benchmark's sentence windows and split into words the way GLiNER splits
text at inference, so a character span becomes a word span only when it starts
and ends on word edges inside one window. Any other span is refused and counted.

Prediction reads each document in the same sentence windows, prompts every window
with the entry's fixed label strings, and adds the window's start to each predicted
span, so the spans come back as character offsets into the document under the
entry's own tags.
"""

import json
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from slm4ie.evaluation.prompts import MAX_WINDOW_CHARS, sentence_windows

# ===============================
# Defaults
# ===============================

# GLiNER's whitespace splitter: a word, hyphens and underscores inside, or a symbol
WORD_PATTERN = re.compile(r"\w+(?:[-_]\w+)*|\S")

# ===============================
# Records
# ===============================


class GlinerRecord(TypedDict):
    """One GLiNER training record.

    Attributes:
        tokenized_text: The text's words in order.
        ner: Entity spans as `[start, end, label]`, start and end inclusive
            word indices into `tokenized_text`.
        ner_labels: The label strings the record is trained against, present
            or not; without it GLiNER samples them from the batch.
    """

    tokenized_text: list[str]
    ner: list[tuple[int, int, str]]
    ner_labels: NotRequired[list[str]]


@dataclass(frozen=True)
class GlinerTrainingSet:
    """GLiNER training records read from a file, with the spans dropped on the way.

    Attributes:
        records: The records, in file order.
        dropped_spans: Spans removed because an index fell outside the words.
    """

    records: list[GlinerRecord]
    dropped_spans: int


def download_pile_ner(repo_id: str, revision: str, dest_dir: Path) -> Path:
    """Download the Pile-NER data file at a pinned revision, unless it is already there.

    Args:
        repo_id: HuggingFace dataset repository, such as `urchade/pile-mistral-v0.1`.
        revision: Commit sha of the repository to download.
        dest_dir: Folder that receives `data.json`.

    Returns:
        Path to the downloaded `data.json`.
    """
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id, "data.json", repo_type="dataset", revision=revision, local_dir=dest_dir))


def read_gliner_records(path: Path) -> GlinerTrainingSet:
    """Read GLiNER training records from a JSON list, dropping spans outside their text.

    Args:
        path: JSON file holding a list of `{"tokenized_text", "ner"}` objects.

    Returns:
        The records with every span inside its words, and the count of dropped spans.

    Raises:
        ValueError: If an item lacks `tokenized_text` or `ner`.
    """
    # read the list
    items = json.loads(path.read_text(encoding="utf-8"))

    # keep the spans whose word indices fall inside the text
    records: list[GlinerRecord] = []
    dropped = 0
    for index, item in enumerate(items):
        if "tokenized_text" not in item or "ner" not in item:
            raise ValueError(f"item {index} of {path} lacks 'tokenized_text' or 'ner': keys {sorted(item)}")
        words = list(item["tokenized_text"])
        spans = [(int(start), int(end), str(label)) for start, end, label in item["ner"]]
        kept = [span for span in spans if 0 <= span[0] <= span[1] < len(words)]
        dropped += len(spans) - len(kept)
        records.append({"tokenized_text": words, "ner": kept})

    return GlinerTrainingSet(records=records, dropped_spans=dropped)


# ===============================
# Task conversion
# ===============================


@dataclass(frozen=True)
class GlinerConversion:
    """GLiNER training records converted from task examples.

    Attributes:
        records: One record per sentence window, in document order.
        converted_spans: Gold spans carried into a record.
        refused_spans: Gold spans that split a word or cross a window edge.
    """

    records: list[GlinerRecord]
    converted_spans: int
    refused_spans: int


def split_gliner_words(text: str) -> list[tuple[str, int, int]]:
    """Split text into words the way GLiNER's whitespace splitter does.

    Args:
        text: The text to split.

    Returns:
        Each word with its start and exclusive end offset in `text`.
    """
    return [(match.group(), match.start(), match.end()) for match in WORD_PATTERN.finditer(text)]


def task_examples_to_gliner(
    examples: Iterable[Mapping[str, Any]],
    label_strings: Mapping[str, str],
    max_chars: int = MAX_WINDOW_CHARS,
) -> GlinerConversion:
    """Convert task-schema NER examples to GLiNER training records, one per sentence window.

    Each record is trained against every label string, so a window without a
    mention still teaches the model to predict none.

    Args:
        examples: Task examples of the shape `{"id", "text", "spans"}`, each span
            `{"start", "end", "label"}` with an exclusive character end.
        label_strings: Prompt string for each task label, such as `PER` to `person`.
        max_chars: Most characters a window of two or more sentences may span.

    Returns:
        The records with the counts of converted and refused spans.

    Raises:
        KeyError: If a span's label has no prompt string.
    """
    records: list[GlinerRecord] = []
    converted = refused = 0
    for example in examples:
        spans = list(example["spans"])
        for span in spans:
            if span["label"] not in label_strings:
                raise KeyError(f"label {span['label']!r} of example {example['id']!r} has no prompt string")

        # map each span to the window and words it starts and ends on
        placed = set()
        for window in sentence_windows(example["text"], max_chars):
            words = split_gliner_words(window.text)
            starts = {start + window.start: index for index, (_, start, _) in enumerate(words)}
            ends = {end + window.start: index for index, (_, _, end) in enumerate(words)}
            ner = []
            for position, span in enumerate(spans):
                if span["start"] in starts and span["end"] in ends:
                    ner.append((starts[span["start"]], ends[span["end"]], label_strings[span["label"]]))
                    placed.add(position)
            records.append(
                {
                    "tokenized_text": [word for word, _, _ in words],
                    "ner": ner,
                    "ner_labels": list(label_strings.values()),
                }
            )

        converted += len(placed)
        refused += len(spans) - len(placed)

    return GlinerConversion(records=records, converted_spans=converted, refused_spans=refused)


# ===============================
# Prediction
# ===============================


@dataclass(frozen=True)
class GlinerPredictions:
    """Spans a GLiNER model predicted for a list of documents.

    Attributes:
        spans: One list per document of `{"start", "end", "label", "score"}` spans in
            document character offsets, labelled with the entry's tags.
        windows: Sentence windows the documents were read in.
        truncated_windows: Windows longer than the model reads, in words or
            in backbone tokens with the label prompt.
        inference_seconds: Wall time of the model's inference call alone.
    """

    spans: list[list[dict[str, Any]]]
    windows: int
    truncated_windows: int
    inference_seconds: float


def predict_documents(
    model: Any,
    examples: Iterable[Mapping[str, Any]],
    label_strings: Mapping[str, str],
    threshold: float,
    batch_size: int,
    max_chars: int = MAX_WINDOW_CHARS,
) -> GlinerPredictions:
    """Predict entity spans for whole documents by reading them in sentence windows.

    Args:
        model: A loaded `gliner.GLiNER` model.
        examples: Task examples with `id` and `text`.
        label_strings: Prompt string for each of the entry's tags, such as `PER` to `person`.
        threshold: Lowest span score GLiNER keeps.
        batch_size: Windows GLiNER scores per forward pass.
        max_chars: Most characters a window of two or more sentences may span.

    Returns:
        The spans per document, the window and truncated window counts, and the inference time.
    """
    # cut every document into windows, remembering which document each came from
    documents = list(examples)
    windows = [
        (index, window) for index, doc in enumerate(documents) for window in sentence_windows(doc["text"], max_chars)
    ]
    prompts = list(label_strings.values())
    tags = {string: tag for tag, string in label_strings.items()}

    # predict every window and shift its spans to document offsets
    spans: list[list[dict[str, Any]]] = [[] for _ in documents]
    started = time.perf_counter()
    predicted = model.inference(
        [window.text for _, window in windows], prompts, threshold=threshold, batch_size=batch_size
    )
    seconds = time.perf_counter() - started
    for (index, window), entities in zip(windows, predicted, strict=True):
        for entity in entities:
            spans[index].append(
                {
                    "start": window.start + entity["start"],
                    "end": window.start + entity["end"],
                    "label": tags[entity["label"]],
                    "score": float(entity["score"]),
                }
            )

    truncated = sum(_is_truncated(model, window.text, prompts) for _, window in windows)
    return GlinerPredictions(spans=spans, windows=len(windows), truncated_windows=truncated, inference_seconds=seconds)


def _is_truncated(model: Any, text: str, prompts: list[str]) -> bool:
    """Tell whether GLiNER would cut a window, by its word cap or its backbone's token cap."""
    words = [word for word, _, _ in split_gliner_words(text)]
    if len(words) > model.config.max_len:
        return True
    tokenizer = model.data_processor.transformer_tokenizer
    # the streaming span model marks each label with its own token, the span model with ent_token
    label_token = getattr(model.config, "label_token", None) or model.config.ent_token
    prompt = [part for string in prompts for part in (label_token, string)] + [model.config.sep_token]
    return len(tokenizer(prompt + words, is_split_into_words=True)["input_ids"]) > tokenizer.model_max_length
