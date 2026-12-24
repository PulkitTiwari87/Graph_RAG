"""The Gemini client and embedder, against a stand-in server."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from graphrag.config import Settings
from graphrag.embeddings import EmbeddingError, GeminiEmbedder
from graphrag.eval.runner import live_report, relabel
from graphrag.llm.base import (
    LLMError,
    LLMOutputError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMRequestError,
    LLMTruncatedError,
    LLMUnavailableError,
)
from graphrag.llm.factory import build_extraction_client
from graphrag.llm.gemini_client import GEMINI_URL, GeminiClient

KEY = "test-key-never-real"


def _settings(settings: Settings) -> Settings:
    return settings.model_copy(
        update={"llm_provider": "gemini", "gemini_api_key": _secret(KEY), "llm_max_retries": 2}
    )


def _secret(value: str):
    from pydantic import SecretStr

    return SecretStr(value)


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(base_url=GEMINI_URL, transport=httpx.MockTransport(handler))


def _reply(text: str, finish: str = "STOP") -> httpx.Response:
    return httpx.Response(
        200, json={"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": finish}]}
    )


def test_the_key_travels_in_a_header_and_the_schema_in_the_request(settings: Settings) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _reply('{"ok": true}')

    client = GeminiClient(_settings(settings), model="gemini-x", client=_client(handler))

    assert client.generate_json("q", schema={"type": "object"}, system="s") == {"ok": True}
    assert seen[0].headers["x-goog-api-key"] == KEY
    assert KEY not in str(seen[0].url)
    body = json.loads(seen[0].content)
    assert body["generationConfig"]["responseJsonSchema"] == {"type": "object"}
    assert body["systemInstruction"]["parts"][0]["text"] == "s"


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(429, json={"error": {"message": "slow down"}}), LLMRateLimitError),
        (httpx.Response(400, json={"error": {"message": "too long"}}), LLMRequestError),
        (httpx.Response(403, json={"error": {"message": "bad key"}}), LLMUnavailableError),
        (_reply('{"a":', finish="MAX_TOKENS"), LLMTruncatedError),
        (_reply("", finish="SAFETY"), LLMRefusalError),
        (httpx.Response(200, json={"promptFeedback": {"blockReason": "X"}}), LLMRefusalError),
        (_reply("not json"), LLMOutputError),
    ],
)
def test_failures_become_our_errors_and_never_carry_the_key(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, response: httpx.Response, error: type
) -> None:
    monkeypatch.setattr("graphrag.llm.gemini_client.time.sleep", lambda _: None)
    client = GeminiClient(_settings(settings), model="m", client=_client(lambda _: response))

    with pytest.raises(error) as caught:
        client.generate_json("q", schema={"type": "object"})

    assert isinstance(caught.value, LLMError) and KEY not in str(caught.value)


def test_a_rate_limit_is_retried_before_giving_up(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("graphrag.llm.gemini_client.time.sleep", lambda _: None)
    replies = [httpx.Response(429), httpx.Response(503), _reply("hello")]
    client = GeminiClient(
        _settings(settings), model="m", client=_client(lambda _: replies.pop(0))
    )

    assert client.generate("q") == "hello"
    assert replies == []


def test_a_rate_limit_waits_as_long_as_the_server_asks(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float] = []
    monkeypatch.setattr("graphrag.llm.gemini_client.time.sleep", waits.append)
    limited = httpx.Response(429, json={"error": {"details": [{"retryDelay": "37s"}]}})
    replies = [limited, _reply("hello")]
    client = GeminiClient(_settings(settings), model="m", client=_client(lambda _: replies.pop(0)))

    assert client.generate("q") == "hello"
    assert waits == [37.0]


def test_the_same_question_is_embedded_once(settings: Settings) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json={"embeddings": [{"values": [1.0, 0.0]}]})

    embedder = GeminiEmbedder(_settings(settings), client=_client(handler))

    first, again = embedder.embed(["who?"]), embedder.embed(["who?"])

    assert len(calls) == 1 and np.allclose(first, again)


def test_embeddings_are_sent_in_batches_and_normalised(settings: Settings) -> None:
    sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        batch = json.loads(request.content)["requests"]
        sizes.append(len(batch))
        return httpx.Response(200, json={"embeddings": [{"values": [3.0, 4.0]}] * len(batch)})

    embedder = GeminiEmbedder(_settings(settings), client=_client(handler))

    vectors = embedder.embed([f"text {i}" for i in range(150)])

    assert sizes == [100, 50] and vectors.shape == (150, 2)
    assert np.allclose(vectors[0], [0.6, 0.8])
    assert embedder.model.startswith("gemini-embedding")


def test_a_question_during_an_embedding_outage_is_a_503_not_a_500(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Down:
        model = "down"

        def embed(self, texts: list[str]) -> np.ndarray:
            raise EmbeddingError("Gemini returned 429: quota")

    monkeypatch.setattr("graphrag.api.routes_knowledge._embedder", lambda _: Down())

    reply = client.post(
        "/api/graphrag/query",
        json={"question": "who?", "strategy": "vector", "answer": False},
    )

    assert reply.status_code == 503
    assert "429" in reply.text


def test_the_live_report_names_its_strategies_and_shows_no_timings() -> None:
    measured = {
        "recall@3": 1.0,
        "recall@5": 1.0,
        "mrr": 1.0,
        "ndcg@5": 1.0,
        "unanswerable_returned_nothing": 0.0,
        "by_type": {"factual": 1.0},
        "median_ms": 459.7,
    }
    results = relabel(
        {
            "model": "m",
            "embedder": "e",
            "date": "2026-12-25",
            "extraction": {"entities": {"precision": 1.0, "recall": 1.0, "f1": 1.0}},
            "systems": {"Word matching only": measured, "Hybrid (words + graph)": measured},
            "answers": {
                "answerable": 30,
                "answered": 28,
                "unanswerable": 5,
                "citation_precision": 0.96,
                "unanswerable_declined": 1.0,
                "failed": 0,
            },
        }
    )

    text = live_report(results)

    assert "Embedding search only" in text and "Hybrid (embeddings + graph)" in text
    assert "words" not in text and "Median" not in text and "459.7" not in text
    assert "5 of 5" in text


def test_without_a_key_nothing_is_attempted_and_the_key_is_never_shown(
    settings: Settings,
) -> None:
    keyless = settings.model_copy(update={"llm_provider": "gemini"})
    with pytest.raises(LLMUnavailableError):
        build_extraction_client(keyless)

    ready = _settings(settings)
    assert build_extraction_client(ready).model == ready.gemini_model
    assert ready.public_summary()["gemini_key_configured"] is True
    assert KEY not in json.dumps(ready.public_summary()) and KEY not in repr(ready)
