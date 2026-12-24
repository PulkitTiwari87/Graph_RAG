"""The Anthropic provider.

**Never exercised against the real API in this project.** Calling a paid API needs the human's
explicit go-ahead (CLAUDE.md), so this module is written to the documented API shape and covered by
tests that stub the SDK — that is not proof a live call succeeds. Treat it as unverified until
someone runs it with a real key.

The ``anthropic`` SDK is an optional extra and is **not installed** in this venv, so it is imported
lazily inside ``_sdk()`` rather than at module scope. That is the approach ``ingestion/loaders.py``
already takes for ``pypdf``/``python-docx``: importing this module must never fail — only *using* it
without the dependency should.

API shape notes, from the current API reference (do not "modernise" these from memory):
- Structured output goes in ``output_config={"format": ...}``. The older top-level ``output_format``
  is deprecated, and forced ``tool_choice`` is rejected on current models.
- Reasoning depth is ``output_config={"effort": ...}``, not a token budget, and the two models D4
  pairs take **different** shapes: ``budget_tokens`` is rejected with a 400 on Opus 5, while
  ``effort`` is rejected on Haiku 4.5. Both are therefore omitted unless a caller asks for
  ``effort`` — omitting them gives adaptive thinking on Opus 5 and no thinking on Haiku 4.5, which
  is what cheap bulk extraction wants. ``thinking`` is never sent: no single value is valid on both.
- Assistant prefill returns a 400 on current models, so JSON shape is forced with
  ``output_config.format``, never by prefilling an opening brace.
- ``stop_reason`` must be checked before reading content: ``refusal`` and ``max_tokens`` arrive as
  normal HTTP 200 responses, not as exceptions.
- Retries are the SDK's job (``max_retries``). We do not write a retry loop on top, per D4.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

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

log = logging.getLogger("graphrag.llm.anthropic")

#: Models that accept server-side refusal fallbacks (D4). Haiku has none.
_FALLBACK_MODELS = ("claude-fable-5", "claude-opus-5", "claude-sonnet-5-5", "claude-sonnet-5-6")
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
#: Statuses that are about the one request rather than the account, the model or the service.
_REQUEST_STATUSES = (400, 413, 422)


def _sdk() -> Any:
    """Import the SDK on use, not on import. Raises ``LLMUnavailableError`` when it is missing."""
    try:
        import anthropic
    except ImportError as exc:  # the 'anthropic' extra is not installed
        raise LLMUnavailableError(
            "the Anthropic provider needs the 'anthropic' package, which is not installed"
        ) from exc
    return anthropic


class AnthropicClient:
    """An ``LLMClient`` backed by the official Anthropic SDK.

    One client per model. ``effort`` is fixed per client rather than per call, which keeps the
    ``LLMClient`` interface free of a provider-specific knob. It defaults to ``None`` — meaning "do
    not send it" — because it is only valid on some models (see the module docstring); pass
    ``effort="low"`` for extraction on a model that accepts it.
    """

    def __init__(
        self, settings: Settings, *, model: str | None = None, effort: str | None = None
    ):
        if settings.anthropic_api_key is None:
            # Not fatal on its own: the SDK also accepts an `ant auth login` profile and honours
            # ANTHROPIC_BASE_URL. Note it once rather than assuming the caller is broken.
            log.debug("no GRAPHRAG_ANTHROPIC_API_KEY set; the SDK will resolve credentials itself")
        self._settings = settings
        self._model = model or settings.llm_model
        self._effort = effort
        self._client: Any | None = None

    @property
    def model(self) -> str:
        return self._model

    def _sdk_client(self) -> Any:
        """The SDK client, built once per client instance."""
        if self._client is None:
            anthropic = _sdk()
            key = self._settings.anthropic_api_key
            # Pass the key only when we have one; otherwise let the SDK resolve credentials from
            # the environment or a stored profile. Never log it.
            kwargs: dict[str, Any] = {"max_retries": self._settings.llm_max_retries}
            if key is not None:
                kwargs["api_key"] = key.get_secret_value()
            self._client = anthropic.Anthropic(timeout=self._settings.llm_timeout_s, **kwargs)
        return self._client

    def generate(self, prompt: str, *, system: str | None = None, max_tokens: int = 4096) -> str:
        response = self._create(prompt, system=system, max_tokens=max_tokens, output_format=None)
        return "".join(b.text for b in response.content if b.type == "text")

    def generate_json(
        self,
        prompt: str,
        *,
        schema: dict[str, Any],
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        response = self._create(
            prompt,
            system=system,
            max_tokens=max_tokens,
            output_format={"type": "json_schema", "schema": schema},
        )
        text = "".join(b.text for b in response.content if b.type == "text")
        return _as_json_object(text)

    def _create(
        self,
        prompt: str,
        *,
        system: str | None,
        max_tokens: int,
        output_format: dict[str, Any] | None,
    ) -> Any:
        """One request, with SDK exceptions and non-``end_turn`` stop reasons translated."""
        request: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        # Send output_config only when there is something to put in it: an empty one is noise, and
        # an `effort` the model rejects is a 400.
        output_config: dict[str, Any] = {}
        if self._effort is not None:
            output_config["effort"] = self._effort
        if output_format is not None:
            output_config["format"] = output_format
        if output_config:
            request["output_config"] = output_config
        if system is not None:
            request["system"] = system

        try:
            if self._model.startswith(_FALLBACK_MODELS):
                response = self._sdk_client().beta.messages.create(
                    betas=[_FALLBACK_BETA], fallbacks="default", **request
                )
            else:
                response = self._sdk_client().messages.create(**request)
        except Exception as exc:
            # Classified in a helper rather than with `except anthropic.X` clauses: naming those
            # classes here would need the SDK imported before the call is even attempted, which
            # breaks any caller that supplied its own transport. Anything unrecognised propagates.
            translated = _translate_sdk_error(exc, self._model)
            if translated is None:
                raise
            raise translated from exc

        _check_stop_reason(response, self._model)
        return response


def _translate_sdk_error(exc: Exception, model: str) -> LLMError | None:
    """Map an SDK exception onto the ``LLMError`` family. ``None`` means "not one of ours".

    Read from ``sys.modules`` rather than imported: by the time a real request has been attempted
    the SDK is necessarily loaded, and when it is absent there is nothing to classify against, so a
    programming error keeps its own traceback instead of being relabelled as a provider failure.
    """
    anthropic = sys.modules.get("anthropic")
    if anthropic is None:
        return None
    # Most specific first: a RateLimitError is also an APIStatusError.
    if isinstance(exc, anthropic.RateLimitError):
        return LLMRateLimitError(f"{model} is rate limiting")
    # A timeout is a subclass of the connection error, so it is checked first: one slow request
    # must not stop the run, or resuming would stall on the same chunk every time.
    if isinstance(exc, anthropic.APITimeoutError):
        return LLMRequestError(f"{model} timed out")
    if isinstance(exc, anthropic.APIConnectionError):
        return LLMUnavailableError(f"cannot reach the Anthropic API: {exc}")
    if isinstance(exc, anthropic.APIStatusError):
        status = getattr(exc, "status_code", "an error")
        detail = str(exc)[:300]
        # Running out of credit is a 400 too, but it would fail every request.
        if status in _REQUEST_STATUSES and "credit balance" not in detail.lower():
            return LLMRequestError(
                f"Anthropic API rejected the request ({status}) for {model}: {detail}"
            )
        # A bad key, an unknown model or a server fault: every other request would fail too.
        return LLMUnavailableError(f"Anthropic API returned {status} for model {model}")
    return None


def _check_stop_reason(response: Any, model: str) -> None:
    """A refusal or a truncation arrives as a normal 200. Turn both into errors."""
    reason = getattr(response, "stop_reason", None)
    if reason == "refusal":
        # stop_details is populated only for refusals, and may still be absent.
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None) or "unspecified"
        raise LLMRefusalError(f"{model} declined to answer (category: {category})")
    if reason == "schema_enforcement_failed":
        raise LLMOutputError(f"{model} could not produce output matching the schema")
    if reason == "max_tokens":
        raise LLMTruncatedError(
            f"{model} hit max_tokens before finishing; the response is incomplete"
        )


def _as_json_object(text: str) -> dict[str, Any]:
    """Parse the reply as a JSON object, or fail loudly. Never returns a partial result."""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMOutputError(f"the model's reply was not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LLMOutputError(f"expected a JSON object, got {type(parsed).__name__}")
    return parsed
