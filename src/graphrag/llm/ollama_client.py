"""The Ollama provider: local models over Ollama's native HTTP API.

Native ``/api/chat``, not the OpenAI-compatible shim (D4). The shim would add a translation layer
and hide Ollama's own options for nothing — ``httpx`` plus one endpoint is the whole client.

Structured output uses Ollama's ``format`` parameter, which takes a JSON Schema and constrains
decoding, so ``generate_json`` gets the same guarantee the Anthropic path does. ``temperature`` is
pinned to 0: extraction should be as reproducible as a local model can manage.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from graphrag.config import Settings
from graphrag.llm.base import (
    LLMOutputError,
    LLMRequestError,
    LLMTruncatedError,
    LLMUnavailableError,
)


class OllamaClient:
    """An ``LLMClient`` backed by a local Ollama server."""

    def __init__(self, settings: Settings, *, model: str | None = None):
        self._base_url = settings.ollama_base_url.rstrip("/")
        self._model = model or settings.ollama_model
        self._timeout = settings.llm_timeout_s

    @property
    def model(self) -> str:
        return self._model

    def generate(self, prompt: str, *, system: str | None = None, max_tokens: int = 4096) -> str:
        return self._chat(prompt, system=system, max_tokens=max_tokens, schema=None)

    def generate_json(
        self,
        prompt: str,
        *,
        schema: dict[str, Any],
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        text = self._chat(prompt, system=system, max_tokens=max_tokens, schema=schema)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMOutputError(f"{self._model} did not return valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise LLMOutputError(f"expected a JSON object, got {type(parsed).__name__}")
        return parsed

    def _chat(
        self, prompt: str, *, system: str | None, max_tokens: int, schema: dict[str, Any] | None
    ) -> str:
        messages: list[dict[str, str]] = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0, "num_predict": max_tokens},
        }
        if schema is not None:
            # Ollama constrains decoding to the schema when `format` is a JSON Schema object.
            payload["format"] = schema

        try:
            response = httpx.post(f"{self._base_url}/api/chat", json=payload, timeout=self._timeout)
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPStatusError as exc:
            raise LLMUnavailableError(
                f"Ollama returned {exc.response.status_code} for model {self._model}"
            ) from exc
        except httpx.ReadTimeout as exc:
            # The server is there but this request is too slow: only this one fails.
            raise LLMRequestError(f"{self._model} timed out after {self._timeout}s") from exc
        except httpx.HTTPError as exc:
            # Covers connect errors and timeouts: no Ollama server, or it never answered.
            raise LLMUnavailableError(f"cannot reach Ollama at {self._base_url}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise LLMUnavailableError(f"Ollama sent a non-JSON response: {exc}") from exc

        if body.get("done_reason") == "length":
            raise LLMTruncatedError(f"{self._model} hit the output limit before finishing")
        content = body.get("message", {}).get("content")
        if not isinstance(content, str):
            raise LLMOutputError(f"Ollama response had no message content: {body!r}")
        return content
