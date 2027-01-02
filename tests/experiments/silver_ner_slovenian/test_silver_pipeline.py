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
    extract_centered_snippet,
    generate_rare_passages,
    parse_generated_answer,
    score_silver_vs_gold,
    select_winning_annotator,
)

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


def test_annotate_documents_verifies_provenance_on_resume(tmp_path):
    docs = [{"id": "d1", "text": "Univerza v Ljubljani deluje v Ljubljani."}]

    def fake_opener(request, timeout):
        return _FakeResponse(json.dumps({"mentions": [{"text": "Univerza v Ljubljani", "label": "ORG"}]}), cost=0.002)

    out_path = tmp_path / "annotated.jsonl"
    client = OpenRouterClient(SPEC, SpendGuard(cap_usd=1.0), api_key="test-key", opener=fake_opener)
    records = annotate_documents(docs, client, DESCRIPTIONS, out_path)
    assert len(records) == 1
    assert records[0]["grounded_mentions"] == 1

    # resuming with a different model variant must fail explicitly
    other_spec = ModelSpec(**{**SPEC.__dict__, "variant": "other-model", "model": "other/model"})
    other_client = OpenRouterClient(other_spec, SpendGuard(cap_usd=1.0), api_key="test-key", opener=fake_opener)
    with pytest.raises(ValueError, match="provenance"):
        annotate_documents(docs, other_client, DESCRIPTIONS, out_path)


def test_extract_centered_snippet_captures_late_target_span():
    prefix = "Uvodni odstavek brez entitet. " * 30  # > 900 chars
    target = "Prešernov"
    text = f"{prefix}{target} trg v Ljubljani je znan po vsej državi."
    start = text.index(target)
    doc = {"id": "late", "text": text, "spans": [{"start": start, "end": start + len(target), "label": "DERIV-PER"}]}
    snippet = extract_centered_snippet(doc, "DERIV-PER", max_chars=200)
    assert target in snippet
    assert len(snippet) <= 200


def test_parse_generated_answer_rejects_non_string_label_safely():
    bad_json = json.dumps({"text": "Besedilo.", "mentions": [{"text": "X", "label": ["LOC"]}]})
    assert parse_generated_answer(bad_json, DESCRIPTIONS.keys()) is None


def test_generate_rare_passages_persists_rejected_cost_and_fails_if_incomplete(tmp_path):
    ledger = tmp_path / "ledger.jsonl"

    def always_bad(request, timeout):
        return _FakeResponse("invalid json", cost=0.005)

    train_examples = [{"id": "t1", "text": "Kardeljev trg.", "spans": [{"start": 0, "end": 9, "label": "DERIV-PER"}]}]
    guard = SpendGuard(cap_usd=1.0, experiment_cap_usd=50.0, ledger_path=ledger)
    client = OpenRouterClient(SPEC, guard, api_key="test-key", opener=always_bad)
    with pytest.raises(RuntimeError, match="Incomplete generation"):
        generate_rare_passages(
            target_label="DERIV-PER",
            count=2,
            train_docs_with_label=train_examples,
            forbidden_val_test_texts=[],
            client=client,
            descriptions=DESCRIPTIONS,
            output_path=tmp_path / "gen.jsonl",
            max_attempts_factor=1.0,
        )
    # paid rejected replies must still be recorded in the persistent ledger
    restored = SpendGuard(cap_usd=1.0, experiment_cap_usd=50.0, ledger_path=ledger)
    assert restored.experiment_spent_usd == pytest.approx(0.01)


def test_score_silver_vs_gold_computes_mention_grounding_and_all_rules():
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
            "spans": [{"start": 0, "end": 20, "label": "ORG"}],
            "unaligned": [{"text": "Neznano", "label": "DERIV-PER"}],
            "parsed": True,
            "returned_mentions": 2,
            "valid_label_mentions": 2,
            "grounded_mentions": 1,
            "cost_usd": 0.004,
        }
    ]
    summary = score_silver_vs_gold(silver, gold)
    assert summary["substring_grounding_rate"] == pytest.approx(0.5)
    assert summary["valid_label_rate"] == pytest.approx(1.0)
    assert "relaxed_macro_f1" in summary
    assert "partial_macro_f1" in summary


def test_d2_selector_raises_when_no_model_meets_both_micro_and_macro_bounds():
    with pytest.raises(RuntimeError, match="both D2 accuracy bounds"):
        select_winning_annotator(
            {
                "micro-leader": {
                    "strict_micro_f1": 0.950,
                    "strict_macro_f1": 0.700,
                    "parse_rate": 0.99,
                    "substring_grounding_rate": 0.99,
                    "valid_label_rate": 1.0,
                    "cost_per_1k_docs_usd": 5.0,
                },
                "macro-leader": {
                    "strict_micro_f1": 0.900,
                    "strict_macro_f1": 0.890,
                    "parse_rate": 0.99,
                    "substring_grounding_rate": 0.99,
                    "valid_label_rate": 1.0,
                    "cost_per_1k_docs_usd": 10.0,
                },
            }
        )
