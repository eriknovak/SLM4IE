"""Tests for the OpenRouter client, persistent spend ledger, and dry-run pricing."""

import io
import json
import sys
import urllib.error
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

from openrouter_client import (  # noqa: E402
    ModelSpec,
    OpenRouterClient,
    OpenRouterRequestError,
    SpendCapError,
    SpendGuard,
    load_model_specs,
)

SAMPLE_SPEC = ModelSpec(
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

SAMPLE_MESSAGES = [
    {"role": "system", "content": "Annotate named entities."},
    {"role": "user", "content": "Ljubljana je glavno mesto Slovenije."},
]

SAMPLE_SCHEMA = {
    "type": "object",
    "properties": {"mentions": {"type": "array"}},
    "required": ["mentions"],
}


class _FakeResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_spend_guard_persists_experiment_cap_across_invocations(tmp_path):
    ledger = tmp_path / "spend-ledger.jsonl"
    guard1 = SpendGuard(cap_usd=10.0, experiment_cap_usd=1.0, ledger_path=ledger)
    guard1.check(0.4)
    guard1.record(0.4, metadata={"variant": "claude-haiku-5-5"})
    assert guard1.remaining_usd == pytest.approx(0.6)

    # second invocation restores cumulative $0.40 and blocks exceeding $1.00 experiment cap
    guard2 = SpendGuard(cap_usd=10.0, experiment_cap_usd=1.0, ledger_path=ledger)
    assert guard2.experiment_spent_usd == pytest.approx(0.4)
    with pytest.raises(SpendCapError, match="experiment cap"):
        guard2.check(0.61)


def test_client_raises_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        OpenRouterClient(SAMPLE_SPEC, SpendGuard(cap_usd=5.0))


def test_client_rejects_missing_billing_usage():
    def fake_opener(request, timeout):
        return _FakeResponse({"choices": [{"message": {"content": '{"mentions": []}'}}]})

    client = OpenRouterClient(SAMPLE_SPEC, SpendGuard(cap_usd=5.0), api_key="test-key", opener=fake_opener)
    with pytest.raises(OpenRouterRequestError, match="usage"):
        client.chat(SAMPLE_MESSAGES, SAMPLE_SCHEMA)


def test_client_parses_response_records_cost_and_omits_unsupported_params(tmp_path):
    captured_payload: dict = {}

    def fake_opener(request, timeout):
        captured_payload.update(json.loads(request.data.decode("utf-8")))
        return _FakeResponse(
            {
                "choices": [{"message": {"content": '{"mentions": [{"text": "Ljubljana", "label": "LOC"}]}'}}],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 30,
                    "cost": 0.00042,
                    "prompt_tokens_details": {"cached_tokens": 50},
                },
            }
        )

    ledger = tmp_path / "ledger.jsonl"
    guard = SpendGuard(cap_usd=5.0, experiment_cap_usd=50.0, ledger_path=ledger)
    client = OpenRouterClient(SAMPLE_SPEC, guard, api_key="test-key", opener=fake_opener)
    result = client.chat(SAMPLE_MESSAGES, SAMPLE_SCHEMA)

    assert result.cost_usd == pytest.approx(0.00042)
    assert guard.experiment_spent_usd == pytest.approx(0.00042)
    assert "seed" not in captured_payload
    assert "temperature" not in captured_payload
    assert ledger.exists()


def test_client_blocks_call_before_http_when_cap_would_be_exceeded():
    called = False

    def fake_opener(request, timeout):
        nonlocal called
        called = True
        return _FakeResponse({})

    guard = SpendGuard(cap_usd=0.0001)
    client = OpenRouterClient(SAMPLE_SPEC, guard, api_key="test-key", opener=fake_opener)
    with pytest.raises(SpendCapError):
        client.chat(SAMPLE_MESSAGES, SAMPLE_SCHEMA)
    assert not called


def test_client_raises_on_non_retryable_http_error():
    def fake_opener(request, timeout):
        raise urllib.error.HTTPError(
            url=request.full_url,
            code=400,
            msg="Bad Request",
            hdrs={},
            fp=io.BytesIO(b'{"error": "invalid model"}'),
        )

    client = OpenRouterClient(
        SAMPLE_SPEC, SpendGuard(cap_usd=5.0), api_key="test-key", max_retries=2, opener=fake_opener
    )
    with pytest.raises(OpenRouterRequestError, match="HTTP 400"):
        client.chat(SAMPLE_MESSAGES, SAMPLE_SCHEMA)


def test_config_loads_retries_and_timeout():
    specs, limits = load_model_specs(EXP_DIR / "configs" / "models.yaml")
    assert set(specs.keys()) == {"claude-sonnet-5-5", "gemini-4-carbon", "mistral-large-4", "claude-haiku-5-5"}
    assert limits["experiment_usd"] == pytest.approx(50.0)
    assert specs["claude-haiku-5-5"].max_retries == 3
    assert specs["claude-haiku-5-5"].timeout_seconds == 120
