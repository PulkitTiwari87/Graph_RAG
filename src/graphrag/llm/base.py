"""The provider interface and the only exceptions a provider raises.

Two methods, per TECHNICAL_DECISIONS D4: ``generate()`` for prose and ``generate_json()`` for a
schema-constrained object. No LLM framework sits behind this — the surface is small enough that one
Protocol and two implementations (Anthropic, Ollama) cover it.

Nothing here knows about HTTP status codes or SDK exception types: each provider translates its own
failures into the ``LLMError`` family below, so callers can treat every provider the same way. That
is the split the ingestion layer already uses with ``IngestionError``, and it is what lets the
extractor decide what is retryable without importing a vendor SDK.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


class LLMError(Exception):
    """Base class for every provider failure."""


class LLMUnavailableError(LLMError):
    """The provider cannot be reached at all: SDK not installed, no credentials, connection refused.

    Distinct from the errors below because nothing was generated and nothing was charged — a caller
    seeing this knows the whole run is blocked, not just one chunk.
    """


class LLMRateLimitError(LLMError):
    """The provider is rate limiting. Retryable after a wait; the SDK has already retried."""


class LLMRefusalError(LLMError):
    """The model declined to answer (``stop_reason == "refusal"``). Not retryable as-is."""


class LLMTruncatedError(LLMError):
    """Generation hit ``max_tokens`` before finishing. The output is incomplete and unusable."""


class LLMRequestError(LLMError):
    """The provider rejected this one request (too large, unprocessable). Others may succeed."""


class LLMOutputError(LLMError):
    """The model answered, but the text was not the JSON object the schema asked for."""


@runtime_checkable
class LLMClient(Protocol):
    """What the rest of the system may assume about any LLM provider.

    ``runtime_checkable`` so a test can assert a fake satisfies the interface; that only checks the
    methods exist, which is all such an assertion needs to be worth making.
    """

    @property
    def model(self) -> str:
        """The model actually in use. Recorded with extraction output for provenance."""
        ...

    def generate(self, prompt: str, *, system: str | None = None, max_tokens: int = 4096) -> str:
        """Return the model's text. Raises an ``LLMError`` subclass on any failure."""
        ...

    def generate_json(
        self,
        prompt: str,
        *,
        schema: dict[str, Any],
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        """Return a JSON object conforming to ``schema``.

        Providers that can constrain decoding do so; the rest ask for JSON and parse it. Either way,
        a reply that is not a JSON object is an ``LLMOutputError``, never a half-parsed dict — the
        caller should not have to guess whether the result is trustworthy.
        """
        ...
