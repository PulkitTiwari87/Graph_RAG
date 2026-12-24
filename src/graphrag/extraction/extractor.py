"""Runs extraction over one document's chunks.

A failure that concerns one chunk (bad output, refusal, truncation, rejected request) is recorded
against that chunk and the run goes on. A failure that would hit every chunk (the provider is
unreachable or rate limiting) stops the run; the chunks already stored stay, so running again
resumes where it stopped.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass

from graphrag.domain.models import Chunk
from graphrag.extraction.prompts import PROMPT_VERSION, SYSTEM, user_prompt
from graphrag.extraction.rules import RuleExtractor
from graphrag.extraction.schema import EXTRACTION_SCHEMA, Extraction, parse_extraction
from graphrag.llm.base import (
    LLMClient,
    LLMOutputError,
    LLMRefusalError,
    LLMRequestError,
    LLMTruncatedError,
)
from graphrag.storage.documents import DocumentRepo
from graphrag.storage.extractions import ExtractionRepo

log = logging.getLogger("graphrag.extraction")

#: Generous because thinking counts against it on models that think.
MAX_TOKENS = 16000
_CHUNK_ERRORS = (LLMOutputError, LLMRefusalError, LLMRequestError, LLMTruncatedError)


@dataclass
class ExtractionSummary:
    total: int = 0
    attempted: int = 0
    failed: int = 0
    stopped: bool = False
    """True when ``should_stop`` ended the run early."""


def extract_text(client: LLMClient, text: str, *, chunk_id: str) -> Extraction:
    if isinstance(client, RuleExtractor):
        return client.extract(text)
    reply = client.generate_json(
        user_prompt(text), schema=EXTRACTION_SCHEMA, system=SYSTEM, max_tokens=MAX_TOKENS
    )
    return parse_extraction(reply, chunk_id=chunk_id)


def extract_document(
    conn: sqlite3.Connection,
    client: LLMClient,
    document_id: str,
    *,
    on_progress: Callable[[float], None] = lambda _: None,
    should_stop: Callable[[], bool] = lambda: False,
) -> ExtractionSummary:
    """Extract every live chunk not already done with this model and prompt version.

    The model is called outside any transaction; each chunk's result is committed on its own.
    """
    repo = ExtractionRepo(conn)
    chunks = [
        c for c in DocumentRepo(conn).chunks_for_document(document_id) if not c.superseded
    ]
    done = repo.done_chunk_ids(document_id, model=client.model, prompt_version=PROMPT_VERSION)
    summary = ExtractionSummary(total=len(chunks))
    for position, chunk in enumerate(chunks, start=1):
        if should_stop():
            summary.stopped = True
            break
        if chunk.id not in done:
            _extract_chunk(conn, client, repo, chunk, summary)
        on_progress(position / len(chunks))
    return summary


def _extract_chunk(
    conn: sqlite3.Connection,
    client: LLMClient,
    repo: ExtractionRepo,
    chunk: Chunk,
    summary: ExtractionSummary,
) -> None:
    content_hash = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
    # The same text already extracted (an unchanged chunk of a re-ingested document) is copied.
    result = repo.find_by_content(
        content_hash, model=client.model, prompt_version=PROMPT_VERSION
    )
    error: str | None = None
    if result is None:
        summary.attempted += 1
        try:
            result = extract_text(client, chunk.text, chunk_id=chunk.id)
        except _CHUNK_ERRORS as exc:
            error = f"{type(exc).__name__}: {exc}"
            summary.failed += 1
            log.warning("chunk %s: extraction failed: %s", chunk.id, type(exc).__name__)
    repo.save(
        chunk.id,
        content_hash=content_hash,
        model=client.model,
        prompt_version=PROMPT_VERSION,
        result=result,
        error=error,
    )
    conn.commit()
