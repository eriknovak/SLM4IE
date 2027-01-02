"""Tests for the OpenRouter client, spend guard, and dry-run pricing."""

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

# ===============================
# Test Data
# ===============================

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


# ===============================
# SpendGuard tests
# ===============================


def test_spend_guard_tracks_actual_cost_and_blocks_overrun():
    guard = SpendGuard(cap_usd=1.0)
    guard.check(0.4)
    guard.record(0.4)
    assert guard.remaining_usd == pytest.approx(0.6)

    with pytest.raises(SpendCapError):
        guard.check(0.61)


# ===============================
# OpenRouterClient tests
# ===============================


def test_client_raises_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        OpenRouterClient(SAMPLE_SPEC, SpendGuard(cap_usd=5.0))


def test_client_parses_response_records_reported_cost_and_omits_unsupported_params():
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

    guard = SpendGuard(cap_usd=5.0)
    client = OpenRouterClient(SAMPLE_SPEC, guard, api_key="test-key", opener=fake_opener)
    result = client.chat(SAMPLE_MESSAGES, SAMPLE_SCHEMA)

    assert result.text == '{"mentions": [{"text": "Ljubljana", "label": "LOC"}]}'
    assert result.input_tokens == 120
    assert result.output_tokens == 30
    assert result.cache_read_tokens == 50
    assert result.cost_usd == pytest.approx(0.00042)
    assert guard.spent_usd == pytest.approx(0.00042)
    assert "seed" not in captured_payload
    assert "temperature" not in captured_payload
    assert captured_payload["response_format"]["type"] == "json_schema"


def test_client_blocks_call_before_http_when_cap_would_be_exceeded():
    called = False

    def fake_opener(request, timeout):
        nonlocal called
        called = True
        return _FakeResponse({})

    # worst-case cost for 1000 output tokens at $0.5/M is $0.0005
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


def test_dry_run_projection_and_config_loading():
    specs, limits = load_model_specs(EXP_DIR / "configs" / "models.yaml")
    assert set(specs.keys()) == {"claude-sonnet-5-5", "gemini-4-carbon", "mistral-large-4", "claude-haiku-5-5"}
    assert limits["experiment_usd"] == pytest.approx(50.0)

    client = OpenRouterClient(specs["claude-haiku-5-5"], SpendGuard(cap_usd=50.0), api_key="test-key")
    projection = client.project_batch([SAMPLE_MESSAGES] * 10, expected_output_tokens=200)
    assert projection.calls == 10
    assert projection.estimated_output_tokens == 2000
    assert projection.estimated_usd > 0
