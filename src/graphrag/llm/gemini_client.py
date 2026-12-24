"""The Gemini provider, over its REST API with ``httpx`` (no SDK needed).

The key goes in the ``x-goog-api-key`` header, never in the URL, so it stays out of request logs.
Rate limits and server errors are retried with backoff here, because there is no SDK to do it.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import httpx

from graphrag.config import Settings
from graphrag.llm.base import (
    LLMError,
    LLMOutputError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMRequestError,
    LLMTruncatedError,
    LLMUnavailableError,
)

log = logging.getLogger("graphrag.llm.gemini")

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/"
_REFUSALS = frozenset({"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"})


def gemini_http(settings: Settings) -> httpx.Client:
    return httpx.Client(base_url=GEMINI_URL, timeout=settings.llm_timeout_s)


def post(client: httpx.Client, settings: Settings, path: str, body: dict[str, Any]) -> Any:
    """One call, retried when waiting can help. Raises ``LLMError`` subclasses only."""
    if settings.gemini_api_key is None:
        raise LLMUnavailableError("no Gemini key is configured (GEMINI_API_KEY in .env)")
    headers = {"x-goog-api-key": settings.gemini_api_key.get_secret_value()}
    for attempt in range(settings.llm_max_retries + 1):
        asked = 0.0
        try:
            response = client.post(path, json=body, headers=headers)
        except httpx.HTTPError as exc:
            failure: LLMError = LLMUnavailableError(f"cannot reach Gemini: {type(exc).__name__}")
        else:
            if response.status_code == 200:
                return response.json()
            failure = _error(response)
            asked = _wait_asked(response)
            if not isinstance(failure, (LLMRateLimitError, LLMUnavailableError)):
                raise failure
            if response.status_code in (401, 403, 404):
                raise failure  # waiting will not fix a key or a model name
        if attempt < settings.llm_max_retries:
            wait = asked or min(2 ** (attempt + 1), 60)
            log.warning("%s; retrying in %ss", failure, wait)
            time.sleep(wait)
    raise failure


def _wait_asked(response: httpx.Response) -> float:
    """The ``retryDelay`` a rate-limit reply names, in seconds, or 0."""
    try:
        for detail in response.json()["error"].get("details", []):
            if "retryDelay" in detail:
                return min(float(str(detail["retryDelay"]).rstrip("s")), 90.0)
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    return 0.0


def _error(response: httpx.Response) -> LLMError:
    try:
        message = str(response.json()["error"]["message"])[:200]
    except (ValueError, KeyError, TypeError):
        message = ""
    described = f"Gemini returned {response.status_code}: {message}"
    if response.status_code == 429:
        return LLMRateLimitError(described)
    if response.status_code in (400, 413):
        return LLMRequestError(described)
    return LLMUnavailableError(described)


class GeminiClient:
    """An ``LLMClient`` backed by Gemini. One per model."""

    def __init__(
        self, settings: Settings, *, model: str | None = None, client: httpx.Client | None = None
    ) -> None:
        self._settings = settings
        self._model = model or settings.gemini_model
        self._client = client or gemini_http(settings)

    @property
    def model(self) -> str:
        return self._model

    def generate(self, prompt: str, *, system: str | None = None, max_tokens: int = 4096) -> str:
        return self._create(prompt, system, {"maxOutputTokens": max_tokens})

    def generate_json(
        self,
        prompt: str,
        *,
        schema: dict[str, Any],
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        text = self._create(
            prompt,
            system,
            {
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
            },
        )
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMOutputError(f"the model's reply was not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise LLMOutputError(f"expected a JSON object, got {type(parsed).__name__}")
        return parsed

    def _create(self, prompt: str, system: str | None, config: dict[str, Any]) -> str:
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": config,
        }
        if system is not None:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        reply = post(self._client, self._settings, f"models/{self._model}:generateContent", body)
        candidates = reply.get("candidates")
        if not candidates:
            reason = reply.get("promptFeedback", {}).get("blockReason", "no candidate")
            raise LLMRefusalError(f"{self._model} declined to answer ({reason})")
        finish = candidates[0].get("finishReason")
        if finish in _REFUSALS:
            raise LLMRefusalError(f"{self._model} declined to answer ({finish})")
        if finish == "MAX_TOKENS":
            raise LLMTruncatedError(f"{self._model} hit max_tokens before finishing")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))
