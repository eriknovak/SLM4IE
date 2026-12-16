"""Tests for slm4ie.evaluation.gliner_models."""

import json
from pathlib import Path

import pytest

from slm4ie.evaluation.gliner_models import (
    WORD_PATTERN,
    predict_documents,
    read_gliner_records,
    split_gliner_words,
    task_examples_to_gliner,
)
from slm4ie.evaluation.prompts import sentence_windows

pytestmark = pytest.mark.dependency_groups("evaluation")

# ===============================
# Test Data
# ===============================


LABEL_STRINGS = {"PER": "person", "LOC": "location"}

DOCUMENTS = [
    {"id": "doc-a", "text": "Ana Novak živi v Ljubljani. Rada ima Ljubljano in Bled."},
    {"id": "doc-b", "text": "Janez dela v Mariboru."},
]
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


@pytest.fixture(scope="module")
def tiny_gliner(tmp_path_factory):
    """Build an untrained GLiNER span model on a one-layer BERT saved to a temporary folder."""
    from gliner import GLiNER
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    # train a small WordPiece vocabulary on the fixture texts
    tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    texts = [doc["text"] for doc in DOCUMENTS] + list(LABEL_STRINGS.values())
    tokenizer.train_from_iterator(texts, trainers.WordPieceTrainer(vocab_size=200, special_tokens=SPECIAL_TOKENS))
    cls, sep = tokenizer.token_to_id("[CLS]"), tokenizer.token_to_id("[SEP]")
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", cls), ("[SEP]", sep)]
    )

    # save the backbone, then build the span model on it
    path = tmp_path_factory.mktemp("tiny-backbone")
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    ).save_pretrained(path)
    config = BertConfig(
        vocab_size=tokenizer.get_vocab_size(),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=128,
    )
    BertModel(config).save_pretrained(path)
    return GLiNER.from_config({"model_name": str(path), "hidden_size": 16, "max_width": 4, "max_len": 64})


def write_records(tmp_path: Path, items: list[dict]) -> Path:
    """Write GLiNER records as one JSON list into the test's temporary directory."""
    path = tmp_path / "data.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


# ===============================
# Reading training records
# ===============================


def test_read_gliner_records_drops_and_counts_spans_outside_the_words(tmp_path: Path) -> None:
    """A span indexing past its words is dropped and counted."""
    path = write_records(
        tmp_path,
        [
            {"tokenized_text": ["Ana", "lives", "in", "Ljubljana"], "ner": [[0, 0, "person"], [3, 4, "location"]]},
            {"tokenized_text": ["Hi"], "ner": [[0, 0, "greeting"]]},
        ],
    )

    training_set = read_gliner_records(path)

    assert training_set.records[0]["ner"] == [(0, 0, "person")]
    assert training_set.records[1]["ner"] == [(0, 0, "greeting")]
    assert training_set.dropped_spans == 1


def test_read_gliner_records_rejects_an_item_without_words(tmp_path: Path) -> None:
    """An item without words is refused, naming its position."""
    path = write_records(tmp_path, [{"ner": []}])

    with pytest.raises(ValueError, match="item 0"):
        read_gliner_records(path)


# ===============================
# Task conversion
# ===============================


def test_word_pattern_matches_the_gliner_whitespace_splitter() -> None:
    """The word pattern is GLiNER's own whitespace splitter."""
    from gliner.data_processing.tokenizer import WhitespaceTokenSplitter

    assert WORD_PATTERN.pattern == WhitespaceTokenSplitter().whitespace_pattern.pattern


def test_task_examples_to_gliner_maps_character_spans_to_words_covering_the_same_characters() -> None:
    """Character spans become word spans over the same characters, one record per window."""
    text = "Ana Novak živi v Ljubljani. Rada ima Ljubljano."
    example = {
        "id": "doc-1",
        "text": text,
        "spans": [{"start": 0, "end": 9, "label": "PER"}, {"start": 37, "end": 46, "label": "LOC"}],
    }

    conversion = task_examples_to_gliner([example], LABEL_STRINGS, max_chars=30)

    # two windows, one sentence each; the second starts at character 28
    first, second = conversion.records
    assert first["ner"] == [(0, 1, "person")]
    assert second["tokenized_text"][second["ner"][0][0]] == "Ljubljano"
    assert second["ner"] == [(2, 2, "location")]
    assert first["ner_labels"] == ["person", "location"]
    assert conversion.converted_spans == 2


def test_task_examples_to_gliner_refuses_and_counts_a_span_that_splits_a_word() -> None:
    """A span ending inside a word is refused and counted."""
    example = {"id": "doc-2", "text": "Ljubljanski grad stoji.", "spans": [{"start": 0, "end": 9, "label": "LOC"}]}

    conversion = task_examples_to_gliner([example], LABEL_STRINGS)

    assert conversion.records[0]["ner"] == []
    assert conversion.refused_spans == 1
    assert conversion.converted_spans == 0


def test_split_gliner_words_keeps_hyphenated_words_whole() -> None:
    """A hyphenated word stays one word; punctuation is its own."""
    assert [word for word, _, _ in split_gliner_words("Avstro-Ogrska, 1914.")] == ["Avstro-Ogrska", ",", "1914", "."]


# ===============================
# Prediction
# ===============================


def test_predict_documents_returns_one_span_list_per_document_in_document_offsets(tiny_gliner) -> None:
    """Predictions come back per document, on word edges of the document text."""
    # threshold 0 keeps every span the untrained model scores
    predictions = predict_documents(tiny_gliner, DOCUMENTS, LABEL_STRINGS, threshold=0.0, batch_size=8, max_chars=30)

    assert len(predictions.spans) == 2
    assert predictions.windows == 3
    assert predictions.truncated_windows == 0
    assert predictions.inference_seconds > 0
    second_window_start = sentence_windows(DOCUMENTS[0]["text"], 30)[1].start
    assert any(span["start"] >= second_window_start for span in predictions.spans[0])
    # every span starts and ends on a word edge of the document text
    for doc, spans in zip(DOCUMENTS, predictions.spans, strict=True):
        words = split_gliner_words(doc["text"])
        starts, ends = {start for _, start, _ in words}, {end for _, _, end in words}
        for span in spans:
            assert span["label"] in LABEL_STRINGS
            assert span["start"] in starts and span["end"] in ends


def test_predict_documents_keeps_each_span_score(tiny_gliner) -> None:
    """Each predicted span carries the score GLiNER gave it, so a higher threshold can be applied later."""
    predictions = predict_documents(tiny_gliner, DOCUMENTS, LABEL_STRINGS, threshold=0.0, batch_size=8, max_chars=30)

    spans = [span for document in predictions.spans for span in document]
    assert spans
    assert all(0.0 <= span["score"] <= 1.0 for span in spans)
