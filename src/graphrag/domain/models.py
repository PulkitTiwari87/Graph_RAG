"""The M1 domain entities: a document, its chunks, and the job that produced them.

These are plain data carriers with no persistence or transport knowledge. ``storage/`` maps them to
SQLite rows and ``api/schemas.py`` maps them to JSON, so neither concern leaks in here.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

DocumentStatus = Literal["active", "superseded", "failed"]
JobStatus = Literal["queued", "running", "done", "failed"]
JobKind = Literal["ingest", "extract"]


class Document(BaseModel):
    """One version of one source. A new version supersedes the previous active one."""

    id: str
    source_name: str
    content_hash: str
    """sha256 hex digest of the raw file bytes, before cleaning."""
    version: int
    """1, 2, ... counted per ``source_name``."""
    status: DocumentStatus
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class Chunk(BaseModel):
    """A slice of one document's cleaned text, with offsets back into that cleaned text."""

    id: str
    document_id: str
    document_version: int
    """Denormalised copy of the owning document's version, so chunk rows read on their own."""
    ordinal: int
    text: str
    char_start: int
    char_end: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    superseded: bool = False


class Job(BaseModel):
    """Unit of work. ``ingest`` runs in-request; ``extract`` is queued for the worker."""

    id: str
    kind: JobKind
    status: JobStatus
    progress: float = 0.0
    """0.0 to 1.0. Ingest jumps to 1.0; extraction advances chunk by chunk."""
    document_id: str | None = None
    error: str | None = None
    created_at: datetime
    finished_at: datetime | None = None
