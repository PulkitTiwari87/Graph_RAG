"""The four documents endpoints.

Handlers stay thin: validate the request, call ``run_ingest`` or a repo, shape the response. All the
versioning and failure logic lives in ``ingestion.pipeline``; the only thing decided here is which
HTTP status an ``IngestionError`` becomes (see ``INGESTION_STATUS``).
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile

from graphrag.api.schemas import (
    ChunkOut,
    DocumentDetailOut,
    DocumentListOut,
    DocumentOut,
    IngestOut,
    IngestRequest,
    JobOut,
)
from graphrag.config import Settings
from graphrag.domain.models import DocumentStatus
from graphrag.graph import refresh_index
from graphrag.ingestion.errors import (
    EmptyDocumentError,
    FileTooLargeError,
    IngestionError,
    MalformedDocumentError,
    UnsupportedFileTypeError,
)
from graphrag.ingestion.pipeline import IngestResult, check_size, check_supported, run_ingest
from graphrag.storage.db import connect
from graphrag.storage.documents import DocumentRepo
from graphrag.storage.jobs import JobRepo

INGESTION_STATUS: dict[type[IngestionError], tuple[int, str]] = {
    UnsupportedFileTypeError: (415, "unsupported_file_type"),
    FileTooLargeError: (413, "file_too_large"),
    MalformedDocumentError: (422, "malformed_document"),
    EmptyDocumentError: (422, "empty_document"),
}


def get_settings_from_app(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


@contextmanager
def request_connection(settings: Settings) -> Iterator[sqlite3.Connection]:
    """One short-lived connection per request.

    Opened inside the handler, not in a FastAPI dependency, on purpose: a sync dependency runs in a
    worker thread, and a SQLite connection may only be used by the thread that created it. Every
    handler below is sync, so this keeps creation and use in one thread - and blocking SQLite and
    file IO belong in the threadpool anyway, not on the event loop.
    """
    conn = connect(settings.db_path)
    try:
        yield conn
    finally:
        conn.close()


SettingsDep = Annotated[Settings, Depends(get_settings_from_app)]


def _ingest(
    conn: sqlite3.Connection, settings: Settings, source_name: str, raw_bytes: bytes
) -> IngestOut:
    """Ingest, then bring vectors (and, when a version was retired, the graph) up to date."""
    result = run_ingest(conn, settings, source_name=source_name, raw_bytes=raw_bytes)
    if result.created_new_version:
        try:
            refresh_index(conn, settings, rebuild=result.document.version > 1)
        except Exception:  # the document is stored; indexing runs again after the next change
            conn.rollback()
            log.exception("document %s: indexing failed", result.document.id)
    return _ingest_out(conn, result)


def _ingest_out(conn: sqlite3.Connection, result: IngestResult) -> IngestOut:
    chunk_count = DocumentRepo(conn).chunk_count(result.document.id)
    return IngestOut(
        document=DocumentOut.of(result.document, chunk_count),
        job=JobOut.of(result.job),
        created_new_version=result.created_new_version,
    )


log = logging.getLogger("graphrag.api")

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload")
def upload_document(settings: SettingsDep, file: Annotated[UploadFile, File()]) -> IngestOut:
    """Accept a multipart upload, store the raw bytes, and ingest them."""
    name = Path(file.filename or "").name
    if not name:
        raise HTTPException(status_code=422, detail="the uploaded file needs a filename")
    # Extension and size are plain client-input errors: reject before any row is written.
    check_supported(name)
    # One byte past the limit is enough to reject it without reading the rest into memory.
    raw_bytes = file.file.read(settings.max_upload_mb * 1024 * 1024 + 1)
    check_size(len(raw_bytes), settings)

    uploads = settings.data_dir / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    # Overwritten on re-upload: the database rows, not this file, are the durable record.
    stored = uploads / name
    stored.write_bytes(raw_bytes)
    # A source is named by its path under the data dir. resolve() gives an existing file its
    # on-disk case, so on Windows Report.txt and report.txt stay one source.
    source_name = f"uploads/{stored.resolve().name}"

    with request_connection(settings) as conn:
        return _ingest(conn, settings, source_name, raw_bytes)


@router.post("/ingest")
def ingest_document(settings: SettingsDep, body: IngestRequest) -> IngestOut:
    """Ingest a file already sitting inside ``data_dir`` - no re-upload needed."""
    data_dir = settings.data_dir.resolve()
    if Path(body.source_path).is_absolute():
        raise HTTPException(status_code=400, detail="source_path must be relative to the data dir")
    candidate = (data_dir / body.source_path).resolve()
    if not candidate.is_relative_to(data_dir):
        raise HTTPException(status_code=400, detail="source_path must stay inside the data dir")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"no file at {body.source_path}")

    check_supported(candidate.name)
    raw_bytes = candidate.read_bytes()
    check_size(len(raw_bytes), settings)
    source_name = candidate.relative_to(data_dir).as_posix()
    with request_connection(settings) as conn:
        return _ingest(conn, settings, source_name, raw_bytes)


@router.get("")
def list_documents(
    settings: SettingsDep,
    status: Annotated[Literal["active", "superseded", "failed", "all"], Query()] = "active",
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListOut:
    """Documents, newest first. ``status=all`` includes every version of every source."""
    wanted: DocumentStatus | None = None if status == "all" else status
    with request_connection(settings) as conn:
        repo = DocumentRepo(conn)
        documents, total = repo.list(status=wanted, limit=limit, offset=offset)
        return DocumentListOut(
            documents=[DocumentOut.of(d, repo.chunk_count(d.id)) for d in documents], total=total
        )


@router.get("/{document_id}")
def get_document(settings: SettingsDep, document_id: str) -> DocumentDetailOut:
    """One document with its full ordered chunk list and the job that produced it."""
    with request_connection(settings) as conn:
        repo = DocumentRepo(conn)
        document = repo.get(document_id)
        if document is None:
            raise HTTPException(status_code=404, detail=f"no document {document_id}")
        chunks = repo.chunks_for_document(document_id)
        job = JobRepo(conn).latest_for_document(document_id)
        return DocumentDetailOut(
            document=DocumentOut.of(document, len(chunks)),
            chunks=[ChunkOut.of(c) for c in chunks],
            job=JobOut.of(job) if job else None,
        )
