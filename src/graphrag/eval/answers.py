"""Are the model's answers right? (M7/M9)

Indexes the sample documents with the configured models, then asks every question through
``POST /api/graphrag/query``, as the web app does. Each reply is saved as it arrives, so a run
stopped by a usage limit carries on where it left off.

The keyword check here is only a first pass: an answer is judged by reading it against the
documents. This has not been run against a provider. The comparison that has been run is the
provider-free one in ``review.py``.

    python -m graphrag.eval.answers     # uses .env: sends the sample documents; may be billed
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI

from graphrag.api import routes_knowledge
from graphrag.api.app import create_app
from graphrag.config import Settings
from graphrag.graph import index_documents
from graphrag.llm.base import LLMClient
from graphrag.storage.db import connect, migrate

log = logging.getLogger("graphrag.eval")
HERE = Path(__file__).parent


def load() -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """The sample documents, the questions, and the expected answer to each question."""
    corpus, questions, key = (
        json.loads((HERE / name).read_text(encoding="utf-8"))
        for name in ("corpus.json", "questions.json", "answer_key.json")
    )
    return corpus, questions, key


def first_pass(item: dict[str, Any], facts: list[str], reply: dict[str, Any]) -> str:
    """What a program can tell: did it decline, and are the expected words there?"""
    if reply["insufficient_evidence"]:
        return "declined"
    if not item["docs"]:
        return "answered without support"
    found = all(re.search(fact, reply["answer"], re.I) for fact in facts)
    return "has the facts" if found else "missing a fact"


class _Recorder:
    """Passes calls on to the real model and keeps what it replied to each answer request. The
    API replaces a reply with no checkable claim by "not enough", which would hide why."""

    def __init__(self, client: LLMClient, replies: list[dict[str, Any]]) -> None:
        self._client = client
        self._replies = replies

    @property
    def model(self) -> str:
        return self._client.model

    def generate(self, prompt: str, *, system: str | None = None, max_tokens: int = 4096) -> str:
        return self._client.generate(prompt, system=system, max_tokens=max_tokens)

    def generate_json(
        self,
        prompt: str,
        *,
        schema: dict[str, Any],
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        reply = self._client.generate_json(
            prompt, schema=schema, system=system, max_tokens=max_tokens
        )
        if "claims" in schema.get("properties", {}):
            self._replies.append(reply)
        return reply


@contextmanager
def _recorded() -> Iterator[list[dict[str, Any]]]:
    replies: list[dict[str, Any]] = []
    real = routes_knowledge._client

    def wrapped(settings: Settings) -> LLMClient | None:
        client = real(settings)
        return None if client is None else _Recorder(client, replies)

    routes_knowledge._client = wrapped
    try:
        yield replies
    finally:
        routes_knowledge._client = real


def build(settings: Settings) -> None:
    """Index the sample documents once. A marker file says it finished completely."""
    done = settings.data_dir / "indexed"
    if done.exists():
        return
    corpus, _, _ = load()
    conn = connect(settings.db_path)
    try:
        migrate(conn)
        index_documents(conn, settings, {name: doc["text"] for name, doc in corpus.items()})
        unread = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE id NOT IN (SELECT chunk_id FROM entity_mentions)"
        ).fetchone()[0]
    finally:
        conn.close()
    if unread:
        raise RuntimeError(f"{unread} chunks were not extracted; run again")
    done.write_text("ok\n", encoding="utf-8")


async def post(app: FastAPI, body: dict[str, Any]) -> httpx.Response:
    """One question to the query endpoint, in this process."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://eval") as client:
        return await client.post("/api/graphrag/query", json=body, timeout=None)


def _ask(app: FastAPI, question: str, wait: float) -> tuple[dict[str, Any], int]:
    """The reply, and how many times the provider was too busy to give one."""
    for failures in range(6):
        reply = asyncio.run(post(app, {"question": question}))
        if reply.status_code == 200:
            return reply.json(), failures
        if reply.status_code not in (502, 503):
            reply.raise_for_status()
        log.warning("no answer yet (%s); waiting %ss", reply.status_code, wait)
        time.sleep(wait)
    raise RuntimeError(f"gave up, run again later: {reply.text[:300]}")


def _record(
    item: dict[str, Any], facts: list[str], body: dict[str, Any], raw: dict[str, Any] | None
) -> dict[str, Any]:
    by_id = {source["id"]: source["source_name"] for source in body["sources"]}
    return {
        "question": item["q"],
        "type": item["type"],
        "expected_documents": item["docs"],
        "first_pass": first_pass(item, facts, body),
        "answer": body["answer"],
        "claims": [
            {
                "text": claim["text"],
                "kind": claim["kind"],
                "sources": sorted({by_id[i] for i in claim["evidence_ids"]}),
            }
            for claim in body["claims"]
        ],
        "dropped_claims": body["dropped_claims"],
        "retrieved_documents": sorted(set(by_id.values())),
        "retrievers": body["retrieval_strategy"],
        "relationships": body["relationships"],
        "model_reply": raw,
    }


def run(
    settings: Settings, out: Path, *, pause: float = 4.0, wait: float = 60.0
) -> list[dict[str, Any]]:
    """Ask every question not yet in ``out``, saving after each one."""
    _, questions, key = load()
    build(settings)
    records: list[dict[str, Any]] = (
        json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    )
    asked = {record["question"] for record in records}
    app = create_app(settings)
    with _recorded() as replies:
        for item in questions:
            if item["q"] in asked:
                continue
            replies.clear()
            body, failures = _ask(app, item["q"], wait)
            record = _record(item, key[item["q"]]["facts"], body, replies[-1] if replies else None)
            records.append({**record, "provider_failures": failures})
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
            time.sleep(pause)
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the sample questions and save the answers")
    parser.add_argument("--out", type=Path, default=Path("docs/eval/answers-live.json"))
    parser.add_argument("--data", type=Path, default=Path("data/answer-check"))
    args = parser.parse_args(argv)
    settings = Settings().model_copy(
        update={"data_dir": args.data, "llm_max_retries": 10, "log_level": "WARNING"}
    )
    records = run(settings, args.out)
    for verdict in sorted({r["first_pass"] for r in records}):
        print(f"{verdict}: {sum(r['first_pass'] == verdict for r in records)}")
    print(f"{len(records)} replies in {args.out}. Now read them; the counts are only a first pass.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
