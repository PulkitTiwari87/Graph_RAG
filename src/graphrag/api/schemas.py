"""Response shapes for the documents API.

Separate from ``domain.models`` on purpose: these are the public contract, so a domain field can be
added or renamed without that leaking into the JSON by accident. ``chunk_count`` is the one piece of
information the API adds, because a caller listing documents should not have to fetch each one.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from graphrag.domain.models import Chunk, Document, DocumentStatus, Job, JobStatus


class DocumentOut(BaseModel):
    id: str
    source_name: str
    content_hash: str
    version: int
    status: DocumentStatus
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    chunk_count: int

    @classmethod
    def of(cls, document: Document, chunk_count: int) -> DocumentOut:
        return cls(**document.model_dump(), chunk_count=chunk_count)


class ChunkOut(BaseModel):
    id: str
    ordinal: int
    text: str
    char_start: int
    char_end: int
    superseded: bool

    @classmethod
    def of(cls, chunk: Chunk) -> ChunkOut:
        return cls(
            id=chunk.id,
            ordinal=chunk.ordinal,
            text=chunk.text,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            superseded=chunk.superseded,
        )


class JobOut(BaseModel):
    id: str
    kind: str
    status: JobStatus
    progress: float
    document_id: str | None
    error: str | None
    created_at: datetime
    finished_at: datetime | None

    @classmethod
    def of(cls, job: Job) -> JobOut:
        return cls(**job.model_dump())


class IngestOut(BaseModel):
    """What ``POST /documents/upload`` and ``POST /documents/ingest`` return."""

    document: DocumentOut
    job: JobOut
    created_new_version: bool


class DocumentListOut(BaseModel):
    documents: list[DocumentOut]
    total: int
    """Documents matching the filter, not the length of this page."""


class DocumentDetailOut(BaseModel):
    document: DocumentOut
    chunks: list[ChunkOut]
    job: JobOut | None
    """The most recent job referencing this document, if any."""


class IngestRequest(BaseModel):
    """Body of ``POST /documents/ingest``: a path relative to ``settings.data_dir``."""

    source_path: str = Field(min_length=1)
