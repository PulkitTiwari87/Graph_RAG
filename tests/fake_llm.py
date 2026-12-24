"""A deterministic ``LLMClient`` for tests. **Never imported by production code** (D4).

Scripted, not clever: you hand it the replies it should give, in order, and it records what it was
asked. That is enough to test the extractor's per-chunk isolation - queue a failure in the middle of
the queue and assert the run continued.
"""

from __future__ import annotations

import json
from typing import Any

from graphrag.llm.base import LLMError, LLMOutputError


class FakeLLM:
    """Returns queued replies in order. A queued ``LLMError`` is raised instead of returned.

    ``replies`` may hold ``str`` (returned as-is by ``generate``), ``dict`` (serialised, so the same
    entry works for both methods) or an ``LLMError`` instance to raise at that position.
    """

    def __init__(self, replies: list[Any] | None = None, *, model: str = "fake-model"):
        self._replies = list(replies or [])
        self._model = model
        self.prompts: list[dict[str, Any]] = []
        """Every call, in order: ``prompt``, ``system``, ``schema``, ``max_tokens``."""

    @property
    def model(self) -> str:
        return self._model

    def generate(self, prompt: str, *, system: str | None = None, max_tokens: int = 4096) -> str:
        reply = self._next(prompt, system=system, schema=None, max_tokens=max_tokens)
        return reply if isinstance(reply, str) else json.dumps(reply)

    def generate_json(
        self,
        prompt: str,
        *,
        schema: dict[str, Any],
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        reply = self._next(prompt, system=system, schema=schema, max_tokens=max_tokens)
        if not isinstance(reply, str):
            return reply
        try:
            parsed = json.loads(reply)
        except json.JSONDecodeError as exc:
            raise LLMOutputError(f"not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise LLMOutputError("not a JSON object")
        return parsed

    def _next(
        self, prompt: str, *, system: str | None, schema: dict[str, Any] | None, max_tokens: int
    ) -> Any:
        self.prompts.append(
            {"prompt": prompt, "system": system, "schema": schema, "max_tokens": max_tokens}
        )
        if not self._replies:
            raise AssertionError(
                f"FakeLLM ran out of replies on call {len(self.prompts)}; queue another one"
            )
        reply = self._replies.pop(0)
        if isinstance(reply, LLMError):
            raise reply
        return reply
