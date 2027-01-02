"""Tests for the two-arm silver annotator, rare-label generator, and D2 selector."""

import json
import sys
from pathlib import Path

import pytest

EXP_DIR = (
    Path(__file__).resolve().parents[3]
    / "experiments"
    / "programmes"
    / "slovene-training-data"
    / "2027-01-01-silver-ner-slovenian"
)
sys.path.insert(0, str(EXP_DIR))

from openrouter_client import ModelSpec, OpenRouterClient, SpendGuard  # noqa: E402
from silver_pipeline import (  # noqa: E402
    annotate_documents,
    generate_rare_passages,
    score_silver_vs_gold,
    select_winning_annotator,
)

# ===============================
# Test Data
# ===============================

DESCRIPTIONS = {
    "PER": "Person name.",
    "LOC": "Location name.",
    "ORG": "Organisation name.",
    "MISC": "Miscellaneous proper name.",
    "DERIV-PER": "Adjective derived from a person name.",
}

SPEC = ModelSpec(
    variant="claude-haiku-5-5",
    display_name="Claude Haiku 5.5",
    model="anthropic/claude-haiku-5.5",
    family="anthropic",
    usd_per_million_input=0.1,
    usd_per_million_output=0.5,
    accepts_seed=False,
    accepts_temperature=False,
    max_tokens=1000,
)


class _FakeResponse:
    def __init__(self, content: str, cost: float = 0.001):
        self._raw = json.dumps(
            {
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40, "cost": cost},
            }
        ).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


# ===============================
# Annotation arm tests
# ===============================


def test_annotate_documents_emits_schema_and_resumes_safely(tmp_path):
    docs = [
        {"id": "d1", "text": "Univerza v Ljubljani deluje v Ljubljani."},
        {"id": "d2", "text": "Prešernov dan praznujemo v Sloveniji."},
    ]
    calls = 0

    def fake_opener(request, timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            return _FakeResponse(
                json.dumps(
                    {
                        "mentions": [
                            {"text": "Univerza v Ljubljani", "label": "ORG"},
                            {"text": "Ljubljani", "label": "LOC"},
                        ]
                    }
                ),
                cost=0.002,
            )
        return _FakeResponse(
            json.dumps(
                {
                    "mentions": [
                        {"text": "Prešernov", "label": "DERIV-PER"},
                        {"text": "Sloveniji", "label": "LOC"},
                    ]
                }
            ),
            cost=0.003,
        )

    out_path = tmp_path / "annotated.jsonl"
    client = OpenRouterClient(SPEC, SpendGuard(cap_usd=1.0), api_key="test-key", opener=fake_opener)
    records = annotate_documents(docs, client, DESCRIPTIONS, out_path)
    assert len(records) == 2
    assert records[0]["source"] == "annotated"
    assert records[0]["parsed"] is True
    assert records[0]["substring_grounded_ok"] is True
    assert records[0]["spans"][0] == {"start": 0, "end": 20, "label": "ORG"}

    # second run must skip both completed ids without making new API calls
    client2 = OpenRouterClient(SPEC, SpendGuard(cap_usd=1.0), api_key="test-key", opener=fake_opener)
    resumed = annotate_documents(docs, client2, DESCRIPTIONS, out_path)
    assert len(resumed) == 2
    assert calls == 2
    assert client2.spend_guard.spent_usd == pytest.approx(0.005)


def test_annotate_documents_marks_unparseable_reply_without_empty_gold_injection(tmp_path):
    docs = [{"id": "bad1", "text": "Ljubljana je lepo mesto."}]

    def fake_opener(request, timeout):
        return _FakeResponse("not valid json at all")

    client = OpenRouterClient(SPEC, SpendGuard(cap_usd=1.0), api_key="test-key", opener=fake_opener)
    records = annotate_documents(docs, client, DESCRIPTIONS, tmp_path / "bad.jsonl", max_parse_retries=0)
    assert len(records) == 1
    assert records[0]["parsed"] is False
    assert records[0]["spans"] == []


# ===============================
# Rare-label generation tests
# ===============================


def test_generate_rare_passages_filters_near_duplicates_and_requires_target_label(tmp_path):
    forbidden_text = (
        "Včeraj je v središču Ljubljane potekal tradicionalni kulturni dogodek "
        "ki je pritegnil številne obiskovalce iz cele Slovenije in tujine ter "
        "predstavil bogato zgodovino slovenske književnosti in glasbe na glavnem trgu "
        "pred mestno hišo kjer so nastopili mladi umetniki iz Maribora in Celja."
    )
    valid_text = (
        "Na letošnjem posvetu v Mariboru so raziskovalci predstavili novo izdajo "
        "znanstvene monografije ter razpravljali o pomenu, ki ga ima Prešernov "
        "pesniški opus za sodobno slovensko kulturo in jezikoslovje. Udeleženci iz "
        "Univerze v Mariboru so poudarili sodelovanje med knjižnicami v Sloveniji "
        "in napovedali nadaljnje javne razprave v prihodnjem šolskem letu."
    )
    responses = iter(
        [
            # rejected: near-duplicate of forbidden validation/test text
            json.dumps({"text": forbidden_text, "mentions": [{"text": "Ljubljane", "label": "LOC"}]}),
            # accepted: clean native prose with target DERIV-PER and other labels
            json.dumps(
                {
                    "text": valid_text,
                    "mentions": [
                        {"text": "Mariboru", "label": "LOC"},
                        {"text": "Prešernov", "label": "DERIV-PER"},
                        {"text": "Univerze v Mariboru", "label": "ORG"},
                        {"text": "Sloveniji", "label": "LOC"},
                    ],
                }
            ),
        ]
    )

    def fake_opener(request, timeout):
        return _FakeResponse(next(responses), cost=0.002)

    train_examples = [
        {"id": "t1", "text": "Kardeljev trg v mestu.", "spans": [{"start": 0, "end": 9, "label": "DERIV-PER"}]}
    ]
    client = OpenRouterClient(SPEC, SpendGuard(cap_usd=1.0), api_key="test-key", opener=fake_opener)
    generated = generate_rare_passages(
        target_label="DERIV-PER",
        count=1,
        train_docs_with_label=train_examples,
        forbidden_val_test_texts=[forbidden_text],
        client=client,
        descriptions=DESCRIPTIONS,
        output_path=tmp_path / "gen.jsonl",
        max_attempts_factor=3.0,
    )
    assert len(generated) == 1
    assert generated[0]["source"] == "generated"
    assert generated[0]["target_label"] == "DERIV-PER"
    assert any(span["label"] == "DERIV-PER" for span in generated[0]["spans"])


# ===============================
# Scoring and D2 selection tests
# ===============================


def test_score_silver_vs_gold_and_d2_macro_floor():
    gold = [
        {
            "id": "d1",
            "text": "Univerza v Ljubljani in Prešernov trg.",
            "spans": [
                {"start": 0, "end": 20, "label": "ORG"},
                {"start": 24, "end": 33, "label": "DERIV-PER"},
            ],
        }
    ]
    silver = [
        {
            "id": "d1",
            "spans": [
                {"start": 0, "end": 20, "label": "ORG"},
                {"start": 24, "end": 33, "label": "DERIV-PER"},
            ],
            "unaligned": [],
            "parsed": True,
            "substring_grounded_ok": True,
            "valid_labels_ok": True,
            "cost_usd": 0.004,
        }
    ]
    summary = score_silver_vs_gold(silver, gold)
    assert summary["strict_micro_f1"] == pytest.approx(1.0)
    assert summary["strict_macro_f1"] == pytest.approx(1.0)
    assert summary["cost_per_1k_docs_usd"] == pytest.approx(4.0)

    # D2 must reject a cheap model that collapses on macro F1 even if micro F1 is within 1.5 points
    winner = select_winning_annotator(
        {
            "leader": {
                "strict_micro_f1": 0.940,
                "strict_macro_f1": 0.880,
                "parse_rate": 0.99,
                "substring_grounding_rate": 0.99,
                "valid_label_rate": 1.0,
                "cost_per_1k_docs_usd": 12.0,
            },
            "cheap-bad-macro": {
                "strict_micro_f1": 0.930,
                "strict_macro_f1": 0.800,
                "parse_rate": 0.99,
                "substring_grounding_rate": 0.99,
                "valid_label_rate": 1.0,
                "cost_per_1k_docs_usd": 1.0,
            },
            "cheap-good-macro": {
                "strict_micro_f1": 0.928,
                "strict_macro_f1": 0.860,
                "parse_rate": 0.98,
                "substring_grounding_rate": 0.98,
                "valid_label_rate": 1.0,
                "cost_per_1k_docs_usd": 3.0,
            },
        }
    )
    assert winner == "cheap-good-macro"
