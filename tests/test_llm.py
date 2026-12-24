"""The provider layer: the interface, the fake, and both real clients.

The Anthropic client is tested against a stub standing in for the SDK, because the SDK is not
installed and calling the real API is not permitted. These tests prove the request shape and the
error translation, **not** that a live call works - that stays unverified.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import httpx
import pytest
from tests.fake_llm import FakeLLM

from graphrag.config import Settings
from graphrag.llm.anthropic_client import AnthropicClient
from graphrag.llm.base import (
    LLMClient,
    LLMOutputError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMRequestError,
    LLMTruncatedError,
    LLMUnavailableError,
)
from graphrag.llm.ollama_client import OllamaClient

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}


# --- the interface ---------------------------------------------------------------------------


def test_every_provider_satisfies_the_protocol(settings: Settings) -> None:
    """Including the fake: a test double that drifts from the interface tests nothing.

    ``isinstance``, not ``issubclass``: a runtime-checkable Protocol with a non-method member (here
    the ``model`` property) rejects ``issubclass`` outright.
    """
    for client in (FakeLLM(), AnthropicClient(settings), OllamaClient(settings)):
        assert isinstance(client, LLMClient), type(client).__name__


def test_the_fake_records_calls_and_raises_queued_errors() -> None:
    fake = FakeLLM(["first", LLMRateLimitError("slow down"), {"ok": True}])

    assert fake.generate("one", system="sys") == "first"
    with pytest.raises(LLMRateLimitError):
        fake.generate("two")
    assert fake.generate_json("three", schema=SCHEMA) == {"ok": True}

    assert [call["prompt"] for call in fake.prompts] == ["one", "two", "three"]
    assert fake.prompts[0]["system"] == "sys"
    assert fake.prompts[2]["schema"] == SCHEMA


# --- the Anthropic client (SDK stubbed; never a real call) --------------------------------------


class _StubResponse:
    def __init__(
        self, text: str = "", *, stop_reason: str = "end_turn", category: str | None = None
    ):
        self.content = [type("Block", (), {"type": "text", "text": text})()]
        self.stop_reason = stop_reason
        self.stop_details = (
            type("Details", (), {"category": category})() if stop_reason == "refusal" else None
        )


class _StubMessages:
    """Captures the request and returns a scripted response, or raises a scripted exception."""

    def __init__(self, response: Any = None, error: Exception | None = None):
        self.response = response
        self.error = error
        self.request: dict[str, Any] = {}

    def create(self, **request: Any) -> Any:
        self.request = request
        if self.error is not None:
            raise self.error
        return self.response


def _anthropic_client(
    settings: Settings, messages: _StubMessages, **kwargs: Any
) -> AnthropicClient:
    """An AnthropicClient whose SDK resource is the stub, so no SDK and no network are needed."""
    client = AnthropicClient(settings, **kwargs)
    beta = type("Beta", (), {"messages": messages})()
    client._client = type("Stub", (), {"messages": messages, "beta": beta})()
    return client


def test_anthropic_sends_the_documented_request_shape(settings: Settings) -> None:
    messages = _StubMessages(_StubResponse("hello"))
    client = _anthropic_client(settings, messages, model="claude-opus-5", effort="low")

    assert client.generate("say hi", system="be brief", max_tokens=64) == "hello"

    request = messages.request
    assert request["model"] == "claude-opus-5"
    assert request["max_tokens"] == 64
    assert request["system"] == "be brief"
    assert request["messages"] == [{"role": "user", "content": "say hi"}]
    assert request["output_config"] == {"effort": "low"}
    # budget_tokens is a 400 on Opus 5; thinking has no value valid on both paired models.
    assert "thinking" not in request
    assert "output_format" not in request  # the deprecated top-level spelling


def test_anthropic_omits_output_config_when_there_is_nothing_to_put_in_it(
    settings: Settings,
) -> None:
    """`effort` is rejected on Haiku 4.5, so an unset effort must not be sent as anything."""
    messages = _StubMessages(_StubResponse("hi"))
    client = _anthropic_client(settings, messages, model="claude-haiku-4-5")

    client.generate("say hi")
    assert "output_config" not in messages.request


def test_anthropic_json_uses_output_config_format(settings: Settings) -> None:
    messages = _StubMessages(_StubResponse(json.dumps({"ok": True})))
    client = _anthropic_client(settings, messages)

    assert client.generate_json("extract", schema=SCHEMA) == {"ok": True}
    assert messages.request["output_config"]["format"] == {"type": "json_schema", "schema": SCHEMA}


@pytest.mark.parametrize("text", ["not json at all", "[1, 2, 3]"])
def test_anthropic_rejects_a_reply_that_is_not_a_json_object(
    settings: Settings, text: str
) -> None:
    client = _anthropic_client(settings, _StubMessages(_StubResponse(text)))
    with pytest.raises(LLMOutputError):
        client.generate_json("extract", schema=SCHEMA)


def test_anthropic_refusal_is_an_error_not_a_200(settings: Settings) -> None:
    """A refusal arrives as HTTP 200, so reading content without checking would return ''."""
    response = _StubResponse("", stop_reason="refusal", category="cyber")
    client = _anthropic_client(settings, _StubMessages(response))

    with pytest.raises(LLMRefusalError, match="cyber"):
        client.generate("something refused")


def test_anthropic_truncation_is_an_error(settings: Settings) -> None:
    response = _StubResponse("half an ans", stop_reason="max_tokens")
    client = _anthropic_client(settings, _StubMessages(response))

    with pytest.raises(LLMTruncatedError):
        client.generate("something long", max_tokens=4)


def test_anthropic_missing_sdk_is_unavailable_not_an_import_error(settings: Settings) -> None:
    """The SDK is genuinely absent here, so this exercises the real lazy-import path."""
    with pytest.raises(LLMUnavailableError, match="not installed"):
        AnthropicClient(settings).generate("anything")


# --- the Ollama client (transport stubbed; no server needed) ------------------------------------


def _ollama_transport(monkeypatch: pytest.MonkeyPatch, handler: Any) -> list[dict[str, Any]]:
    """Replace httpx.post so no local Ollama server is required. Returns the captured payloads."""
    sent: list[dict[str, Any]] = []

    def fake_post(url: str, *, json: dict[str, Any], timeout: float) -> httpx.Response:
        sent.append({"url": url, "json": json})
        response = handler(url, json)
        # raise_for_status() needs the originating request, which a hand-built Response lacks.
        response.request = httpx.Request("POST", url)
        return response

    monkeypatch.setattr(httpx, "post", fake_post)
    return sent


def test_ollama_posts_to_the_native_chat_endpoint(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = _ollama_transport(
        monkeypatch,
        lambda url, payload: httpx.Response(200, json={"message": {"content": "pong"}}),
    )
    client = OllamaClient(settings, model="llama3")

    assert client.generate("ping", system="be brief") == "pong"

    payload = sent[0]["json"]
    assert sent[0]["url"].endswith("/api/chat")  # native API, not the OpenAI shim
    assert payload["model"] == "llama3"
    assert payload["stream"] is False
    assert payload["options"]["temperature"] == 0  # extraction should be reproducible
    assert payload["messages"][0] == {"role": "system", "content": "be brief"}


def test_ollama_passes_the_schema_as_format(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = _ollama_transport(
        monkeypatch,
        lambda url, payload: httpx.Response(200, json={"message": {"content": '{"ok": true}'}}),
    )
    client = OllamaClient(settings)

    assert client.generate_json("extract", schema=SCHEMA) == {"ok": True}
    assert sent[0]["json"]["format"] == SCHEMA


def test_ollama_connection_failure_is_unavailable(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(url: str, payload: dict[str, Any]) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    _ollama_transport(monkeypatch, refuse)
    with pytest.raises(LLMUnavailableError, match="cannot reach Ollama"):
        OllamaClient(settings).generate("ping")


def test_ollama_http_error_is_unavailable(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ollama_transport(monkeypatch, lambda url, payload: httpx.Response(500, json={"error": "boom"}))
    with pytest.raises(LLMUnavailableError, match="500"):
        OllamaClient(settings).generate("ping")


def test_ollama_reply_without_content_is_an_output_error(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ollama_transport(monkeypatch, lambda url, payload: httpx.Response(200, json={"done": True}))
    with pytest.raises(LLMOutputError):
        OllamaClient(settings).generate("ping")


def test_anthropic_opus_opts_into_refusal_fallbacks_and_haiku_does_not(
    settings: Settings,
) -> None:
    for model, expected in (("claude-opus-5-6", "default"), ("claude-haiku-5-5", None)):
        messages = _StubMessages(_StubResponse("hi"))
        _anthropic_client(settings, messages, model=model).generate("hi")
        assert messages.request.get("fallbacks") == expected


def test_anthropic_schema_failure_is_an_output_error(settings: Settings) -> None:
    response = _StubResponse("{}", stop_reason="schema_enforcement_failed")
    with pytest.raises(LLMOutputError):
        _anthropic_client(settings, _StubMessages(response)).generate_json("x", schema=SCHEMA)


def test_ollama_length_stop_is_truncation(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = {"message": {"content": "half"}, "done_reason": "length"}
    _ollama_transport(monkeypatch, lambda url, payload: httpx.Response(200, json=body))
    with pytest.raises(LLMTruncatedError):
        OllamaClient(settings, model="m").generate("ping")


@pytest.mark.parametrize(
    ("status", "expected"), [(400, LLMRequestError), (401, LLMUnavailableError)]
)
def test_anthropic_status_errors_separate_one_request_from_an_outage(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, status: int, expected: type[Exception]
) -> None:
    class APIStatusError(Exception):
        status_code = status

    class Other(Exception):
        pass

    class Timeout(Exception):
        pass

    sdk = type("Sdk", (), {"RateLimitError": Other, "APIConnectionError": Other,
                           "APIStatusError": APIStatusError,
                           "APITimeoutError": Timeout})
    monkeypatch.setitem(sys.modules, "anthropic", sdk)
    client = _anthropic_client(settings, _StubMessages(error=APIStatusError()))
    with pytest.raises(expected):
        client.generate("x")


def test_ollama_read_timeout_fails_one_request_not_the_run(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def slow(url: str, payload: dict[str, Any]) -> httpx.Response:
        raise httpx.ReadTimeout("too slow")

    _ollama_transport(monkeypatch, slow)
    with pytest.raises(LLMRequestError, match="timed out"):
        OllamaClient(settings, model="m").generate("ping")


@pytest.mark.parametrize("kind", ["timeout", "credit"])
def test_anthropic_timeout_is_one_request_and_no_credit_is_an_outage(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    class Never(Exception):
        pass

    class Connection(Exception):
        pass

    class Timeout(Connection):
        pass

    class Status(Exception):
        status_code = 400

    sdk = type("Sdk", (), {"RateLimitError": Never, "APIConnectionError": Connection,
                           "APIStatusError": Status, "APITimeoutError": Timeout})
    monkeypatch.setitem(sys.modules, "anthropic", sdk)
    error, expected = {
        "timeout": (Timeout(), LLMRequestError),
        "credit": (Status("Your credit balance is too low"), LLMUnavailableError),
    }[kind]
    with pytest.raises(expected):
        _anthropic_client(settings, _StubMessages(error=error)).generate("x")
