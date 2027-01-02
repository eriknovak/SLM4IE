"""OpenRouter chat client with spend guard, bounded retries, and dry-run pricing.

Reads OPENROUTER_API_KEY from the environment, posts structured JSON requests
to OpenRouter's chat completions endpoint, records reported USD cost against a
hard spend cap, and projects dry-run spend from list prices.
"""

import json
import logging
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from slm4ie.evaluation.backends.base import ChatBackend, ChatResult

# ===============================
# Logging
# ===============================

logger = logging.getLogger(__name__)

# ===============================
# Defaults
# ===============================

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
CHAT_COMPLETIONS_URL = f"{OPENROUTER_BASE_URL}/chat/completions"
MODELS_CATALOG_URL = f"{OPENROUTER_BASE_URL}/models"
API_KEY_ENV = "OPENROUTER_API_KEY"
RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
CHARS_PER_TOKEN_ESTIMATE = 4.0
DEFAULT_TIMEOUT_SECONDS = 120
DEFAULT_MAX_RETRIES = 3

# ===============================
# Errors and data models
# ===============================


class SpendCapError(RuntimeError):
    """Raised when a call would exceed the configured USD spend cap."""


class OpenRouterRequestError(RuntimeError):
    """Raised when OpenRouter returns an unrecoverable HTTP or payload error."""


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for one OpenRouter model variant.

    Attributes:
        variant: Lowercase hyphenated variant name declared in variants.yaml.
        display_name: Human-readable product name.
        model: OpenRouter model identifier.
        family: Model provider family.
        usd_per_million_input: List price per million input tokens.
        usd_per_million_output: List price per million output tokens.
        accepts_seed: Whether the model accepts a sampling seed.
        accepts_temperature: Whether the model accepts temperature.
        reasoning_effort: Reasoning effort level sent to OpenRouter.
        max_tokens: Maximum completion tokens per call.
        seed: Sampling seed when supported.
        temperature: Sampling temperature when supported.
    """

    variant: str
    display_name: str
    model: str
    family: str
    usd_per_million_input: float
    usd_per_million_output: float
    accepts_seed: bool = True
    accepts_temperature: bool = True
    reasoning_effort: str = "low"
    max_tokens: int = 4096
    seed: int = 13
    temperature: float = 0.0


@dataclass(frozen=True)
class DryRunProjection:
    """Estimated token counts and USD spend for a planned batch of calls.

    Attributes:
        variant: Model variant name.
        calls: Number of planned API calls.
        estimated_input_tokens: Total projected input tokens.
        estimated_output_tokens: Total projected output tokens.
        estimated_usd: Projected cost in US dollars.
    """

    variant: str
    calls: int
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_usd: float


class SpendGuard:
    """Tracks cumulative USD spend and refuses calls that would exceed the cap.

    Attributes:
        cap_usd (float): Maximum allowed cumulative spend in US dollars.
        spent_usd (float): Cumulative recorded spend in US dollars.
    """

    def __init__(self, cap_usd: float, initial_spent_usd: float = 0.0) -> None:
        """Initialize the spend guard.

        Args:
            cap_usd: Maximum allowed cumulative spend in US dollars.
            initial_spent_usd: Previously recorded spend when resuming a run.

        Raises:
            ValueError: If cap_usd is not positive or initial_spent_usd is negative.
        """
        if cap_usd <= 0:
            raise ValueError(f"cap_usd must be positive, got {cap_usd}")
        if initial_spent_usd < 0:
            raise ValueError(f"initial_spent_usd must be non-negative, got {initial_spent_usd}")

        self.cap_usd = float(cap_usd)
        self.spent_usd = float(initial_spent_usd)

    @property
    def remaining_usd(self) -> float:
        """Return remaining spend allowance in US dollars."""
        return max(0.0, self.cap_usd - self.spent_usd)

    def check(self, projected_call_usd: float) -> None:
        """Ensure adding projected_call_usd stays within cap_usd.

        Args:
            projected_call_usd: Upper-bound cost estimate for the next call.

        Raises:
            SpendCapError: If spent_usd + projected_call_usd exceeds cap_usd.
        """
        if self.spent_usd + projected_call_usd > self.cap_usd:
            raise SpendCapError(
                f"Projected spend ${self.spent_usd + projected_call_usd:.4f} exceeds cap ${self.cap_usd:.2f} "
                f"(spent=${self.spent_usd:.4f}, next=${projected_call_usd:.4f})"
            )

    def record(self, actual_usd: float) -> None:
        """Add actual reported cost of a completed call.

        Args:
            actual_usd: Reported USD cost from OpenRouter.

        Raises:
            ValueError: If actual_usd is negative.
        """
        if actual_usd < 0:
            raise ValueError(f"actual_usd must be non-negative, got {actual_usd}")
        self.spent_usd += float(actual_usd)


# ===============================
# Main client
# ===============================


class OpenRouterClient(ChatBackend):
    """OpenRouter chat backend enforcing spend caps and structured JSON output.

    Attributes:
        spec (ModelSpec): Model configuration and pricing metadata.
        spend_guard (SpendGuard): Hard spend cap tracker shared across calls.
        max_retries (int): Maximum retries for transient HTTP errors.
        timeout_seconds (int): Per-request socket timeout in seconds.
    """

    def __init__(
        self,
        spec: ModelSpec,
        spend_guard: SpendGuard,
        api_key: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        opener: Any | None = None,
    ) -> None:
        """Initialize the OpenRouter client.

        Args:
            spec: Model configuration and pricing metadata.
            spend_guard: SpendGuard enforcing the run's USD cap.
            api_key: Optional API key; reads OPENROUTER_API_KEY from env if omitted.
            max_retries: Maximum retry attempts on transient HTTP errors.
            timeout_seconds: Per-request HTTP timeout in seconds.
            opener: Optional callable replacing urllib.request.urlopen in tests.

        Raises:
            RuntimeError: If no OpenRouter API key is available.
        """
        resolved_key = api_key if api_key is not None else os.environ.get(API_KEY_ENV, "").strip()
        if not resolved_key:
            raise RuntimeError(f"Missing OpenRouter API key: environment variable '{API_KEY_ENV}' is not set")

        super().__init__(model=spec.model, seed=spec.seed, fold_system=False)
        self.spec = spec
        self.spend_guard = spend_guard
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self._api_key = resolved_key
        self._opener = opener if opener is not None else urllib.request.urlopen

    def estimate_call_usd(self, messages: list[dict[str, str]], output_tokens: int | None = None) -> float:
        """Estimate USD cost for a single call from character length and list prices.

        Args:
            messages: Chat messages to send.
            output_tokens: Expected completion tokens; defaults to spec.max_tokens for conservative guarding.

        Returns:
            Estimated cost in US dollars.
        """
        input_chars = sum(len(turn.get("content", "")) for turn in messages)
        est_input_tokens = max(1, int(input_chars / CHARS_PER_TOKEN_ESTIMATE))
        est_output_tokens = self.spec.max_tokens if output_tokens is None else output_tokens
        return (
            est_input_tokens * self.spec.usd_per_million_input + est_output_tokens * self.spec.usd_per_million_output
        ) / 1_000_000.0

    def project_batch(
        self, messages_batch: list[list[dict[str, str]]], expected_output_tokens: int = 400
    ) -> DryRunProjection:
        """Project total token usage and USD spend for a batch of calls without sending requests.

        Args:
            messages_batch: List of message lists, one per planned call.
            expected_output_tokens: Expected average output tokens per call.

        Returns:
            DryRunProjection summarizing calls, tokens, and estimated USD cost.
        """
        total_input_tokens = sum(
            max(1, int(sum(len(turn.get("content", "")) for turn in msgs) / CHARS_PER_TOKEN_ESTIMATE))
            for msgs in messages_batch
        )
        total_output_tokens = len(messages_batch) * expected_output_tokens
        total_usd = (
            total_input_tokens * self.spec.usd_per_million_input
            + total_output_tokens * self.spec.usd_per_million_output
        ) / 1_000_000.0
        return DryRunProjection(
            variant=self.spec.variant,
            calls=len(messages_batch),
            estimated_input_tokens=total_input_tokens,
            estimated_output_tokens=total_output_tokens,
            estimated_usd=total_usd,
        )

    # ===============================
    # Private methods
    # ===============================

    def _complete(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> ChatResult:
        """Send one chat completion request to OpenRouter and record actual cost."""
        # guard against exceeding the spend cap before sending any paid request
        worst_case_usd = self.estimate_call_usd(messages, output_tokens=self.spec.max_tokens)
        self.spend_guard.check(worst_case_usd)

        payload = self._build_payload(messages, schema)
        response_data = self._post_with_retries(payload)

        # extract answer text and token usage
        choices = response_data.get("choices") or []
        if not choices:
            raise OpenRouterRequestError(f"OpenRouter returned no choices for model '{self.spec.model}'")
        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        usage = response_data.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens") or 0)
        output_tokens = int(usage.get("completion_tokens") or 0)
        prompt_details = usage.get("prompt_tokens_details") or {}
        cache_read_tokens = int(prompt_details.get("cached_tokens") or 0)

        # prefer OpenRouter's reported USD cost; fall back to list-price calculation if absent
        reported_cost = usage.get("cost")
        if reported_cost is not None:
            actual_usd = float(reported_cost)
        else:
            actual_usd = (
                input_tokens * self.spec.usd_per_million_input + output_tokens * self.spec.usd_per_million_output
            ) / 1_000_000.0
        self.spend_guard.record(actual_usd)

        return ChatResult(
            text=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            seconds=0.0,
            cache_read_tokens=cache_read_tokens,
            cost_usd=actual_usd,
        )

    def _build_payload(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> dict[str, Any]:
        """Build the OpenRouter chat completion JSON payload."""
        payload: dict[str, Any] = {
            "model": self.spec.model,
            "messages": messages,
            "max_tokens": self.spec.max_tokens,
            "usage": {"include": True},
        }
        if self.spec.accepts_temperature:
            payload["temperature"] = self.spec.temperature
        if self.spec.accepts_seed:
            payload["seed"] = self.spec.seed
        if self.spec.reasoning_effort:
            payload["reasoning"] = {"effort": self.spec.reasoning_effort}
        if schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "ner_response", "strict": True, "schema": schema},
            }
        return payload

    def _post_with_retries(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Post JSON payload with exponential backoff on transient HTTP errors."""
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/eriknovak/SLM4IE",
            "X-Title": "SLM4IE silver-ner-slovenian",
        }

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(CHAT_COMPLETIONS_URL, data=body, headers=headers, method="POST")
            try:
                with self._opener(request, timeout=self.timeout_seconds) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                error_body = exc.read().decode("utf-8", errors="replace")[:500]
                if exc.code not in RETRYABLE_HTTP_CODES or attempt == self.max_retries:
                    raise OpenRouterRequestError(
                        f"OpenRouter HTTP {exc.code} for model '{self.spec.model}': {error_body}"
                    ) from exc
                last_error = exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                if attempt == self.max_retries:
                    raise OpenRouterRequestError(
                        f"OpenRouter request failed for model '{self.spec.model}' after {self.max_retries + 1} attempts: {exc}"
                    ) from exc
                last_error = exc

            backoff = min(30.0, 2.0**attempt)
            logger.warning(
                "retrying openrouter request model=%s attempt=%d backoff=%.1fs", self.spec.model, attempt + 1, backoff
            )
            time.sleep(backoff)

        raise OpenRouterRequestError(f"OpenRouter request failed for model '{self.spec.model}': {last_error}")


# ===============================
# Config and catalog helpers
# ===============================


def load_model_specs(config_path: Path) -> tuple[dict[str, ModelSpec], dict[str, float]]:
    """Load model specs and USD spend limits from configs/models.yaml.

    Args:
        config_path: Path to models.yaml.

    Returns:
        Tuple of (variant_name -> ModelSpec mapping, limits mapping).

    Raises:
        FileNotFoundError: If config_path does not exist.
        KeyError: If required config sections are missing.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Model config not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    sampling = raw["sampling"]
    limits = {key: float(val) for key, val in raw["limits"].items()}

    specs: dict[str, ModelSpec] = {}
    for variant, entry in raw["models"].items():
        specs[variant] = ModelSpec(
            variant=variant,
            display_name=entry["display_name"],
            model=entry["model"],
            family=entry["family"],
            usd_per_million_input=float(entry["usd_per_million_input"]),
            usd_per_million_output=float(entry["usd_per_million_output"]),
            accepts_seed=bool(entry.get("accepts_seed", True)),
            accepts_temperature=bool(entry.get("accepts_temperature", True)),
            reasoning_effort=str(entry.get("reasoning_effort", sampling["reasoning_effort"])),
            max_tokens=int(entry.get("max_tokens", sampling["max_tokens"])),
            seed=int(sampling["seed"]),
            temperature=float(sampling["temperature"]),
        )
    return specs, limits


def fetch_model_catalog(api_key: str | None = None, opener: Any | None = None) -> dict[str, dict[str, Any]]:
    """Fetch OpenRouter's live model catalog keyed by model id.

    Args:
        api_key: Optional API key; reads OPENROUTER_API_KEY from env if omitted.
        opener: Optional callable replacing urllib.request.urlopen in tests.

    Returns:
        Mapping from OpenRouter model id to its catalog metadata dictionary.
    """
    resolved_key = api_key if api_key is not None else os.environ.get(API_KEY_ENV, "").strip()
    headers = {"Authorization": f"Bearer {resolved_key}"} if resolved_key else {}
    request = urllib.request.Request(MODELS_CATALOG_URL, headers=headers, method="GET")
    fetch = opener if opener is not None else urllib.request.urlopen
    with fetch(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return {entry["id"]: entry for entry in payload.get("data", []) if "id" in entry}
