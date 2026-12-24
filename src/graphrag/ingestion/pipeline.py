"""The ingest orchestrator: hash, version, load, clean, chunk, persist.

M1 runs this synchronously inside the request that creates the job (docs/M1-design.md, section
6). The ``jobs`` row still exists and transitions ``running -> done|failed``, so moving execution to
a real background consumer later touches neither this schema nor these endpoints.

Failure contract: a file that parses badly or cleans to nothing is *recorded* - a ``documents`` row
with status ``failed`` and a ``jobs`` row with status ``failed`` and the reason - and then the
``IngestionError`` is re-raised so the API can answer with the project's one error shape. Both the
rows and the 4xx are required ("a clear 4xx **and** a failed job, not a crash"), and re-raising is
the only way to get both without inventing a second error shape.
"""

from __future__ import annotations

import hashlib
import sqlite3
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from graphrag.config import Settings
from graphrag.domain.models import Chunk, Document, Job
from graphrag.ingestion.chunking import chunk_text
from graphrag.ingestion.cleaning import clean_text
from graphrag.ingestion.errors import (
    EmptyDocumentError,
    FileTooLargeError,
    IngestionError,
    MalformedDocumentError,
    UnsupportedFileTypeError,
)
from graphrag.ingestion.loaders import LOADERS, load_file
from graphrag.storage.documents import DocumentRepo
from graphrag.storage.jobs import JobRepo

#: The failures that are about the content itself. Only these are stored as a ``failed`` document,
#: and an identical re-submission re-raises the same class, so it gets the same status and code.
RECORDED_ERRORS: dict[str, type[IngestionError]] = {
    cls.__name__: cls for cls in (MalformedDocumentError, EmptyDocumentError)
}


class IngestResult(BaseModel):
    """What one ingest call produced."""

    document: Document
    job: Job
    created_new_version: bool
    """False when the content hash matched the latest version and nothing was written."""


def check_supported(source_name: str) -> None:
    """Raise ``UnsupportedFileTypeError`` unless a loader handles this name's suffix."""
    if Path(source_name).suffix.lower() not in LOADERS:
        known = ", ".join(sorted(LOADERS))
        raise UnsupportedFileTypeError(
            f"cannot load {Path(source_name).suffix or source_name!r}; supported: {known}"
        )


def check_size(size_bytes: int, settings: Settings) -> None:
    """Raise ``FileTooLargeError`` when the payload is over ``settings.max_upload_mb``."""
    limit = settings.max_upload_mb * 1024 * 1024
    if size_bytes > limit:
        raise FileTooLargeError(
            f"{size_bytes} bytes exceeds the {settings.max_upload_mb} MB upload limit"
        )


def _load_and_clean(source_name: str, raw_bytes: bytes) -> tuple[str, dict[str, Any]]:
    """Loaders read files, so the bytes go to a scratch file with the right suffix first."""
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / Path(source_name).name
        path.write_bytes(raw_bytes)
        loaded = load_file(path)
    cleaned = clean_text(loaded.text)
    if not cleaned:
        raise EmptyDocumentError(f"{source_name} has no text content after cleaning")
    return cleaned, loaded.metadata


def run_ingest(
    conn: sqlite3.Connection, settings: Settings, *, source_name: str, raw_bytes: bytes
) -> IngestResult:
    """Ingest one file's bytes under ``source_name``, versioned against what is already stored.

    The ``running`` job is committed on its own and parsing happens outside any transaction,
    because an open write transaction blocks every other writer. The result is then written in one
    short ``BEGIN IMMEDIATE`` transaction.
    """
    # Pure input validation: nothing is written for these, so callers can trust that a rejected
    # extension or an oversized payload leaves no document or job behind.
    check_supported(source_name)
    check_size(len(raw_bytes), settings)

    jobs = JobRepo(conn)
    # document_id starts NULL: foreign keys are on and the document does not exist yet.
    job = Job(
        id=str(uuid.uuid4()), kind="ingest", status="running", created_at=datetime.now(UTC)
    )
    jobs.insert(job)
    conn.commit()
    try:
        return _ingest(conn, settings, job, source_name, raw_bytes)
    except IngestionError:
        raise  # already recorded, job and all
    except Exception as exc:
        # The job row is committed by now, so mark it failed rather than leave it ``running``.
        conn.rollback()
        jobs.finish(
            job.id,
            status="failed",
            document_id=None,
            progress=0.0,
            finished_at=datetime.now(UTC),
            error=f"unexpected error ({type(exc).__name__})",
        )
        conn.commit()
        raise


def _ingest(
    conn: sqlite3.Connection,
    settings: Settings,
    job: Job,
    source_name: str,
    raw_bytes: bytes,
) -> IngestResult:
    """Everything after the job exists. Commits on every way out that records an outcome."""
    documents, jobs = DocumentRepo(conn), JobRepo(conn)
    content_hash = hashlib.sha256(raw_bytes).hexdigest()

    previous = documents.latest_for_source(source_name)
    if previous is not None and previous.content_hash == content_hash:
        return _unchanged(conn, job, previous)

    failure: IngestionError | None = None
    try:
        cleaned, loader_metadata = _load_and_clean(source_name, raw_bytes)
        spans = chunk_text(cleaned, settings.chunk_size, settings.chunk_overlap)
    except IngestionError as exc:
        failure = exc

    if failure is not None and type(failure).__name__ not in RECORDED_ERRORS:
        # Not the content's fault (a reader that is not installed). A stored document would replay
        # this after the cause is gone, so only the job records it.
        jobs.finish(
            job.id,
            status="failed",
            document_id=None,
            progress=0.0,
            finished_at=datetime.now(UTC),
            error=str(failure),
        )
        conn.commit()
        failure.job_id = job.id
        raise failure

    # Another ingest of this source may have landed while we were parsing, so the latest version
    # is read again under the write lock, and the version number comes from this read.
    conn.execute("BEGIN IMMEDIATE")
    previous = documents.latest_for_source(source_name)
    if previous is not None and previous.content_hash == content_hash:
        return _unchanged(conn, job, previous)
    version = previous.version + 1 if previous is not None else 1
    document_id = str(uuid.uuid4())

    if failure is not None:
        documents.insert(
            Document(
                id=document_id,
                source_name=source_name,
                content_hash=content_hash,
                version=version,
                status="failed",
                metadata={
                    "bytes": len(raw_bytes),
                    "error": str(failure),
                    "error_type": type(failure).__name__,
                },
                created_at=job.created_at,
            )
        )
        jobs.finish(
            job.id,
            status="failed",
            document_id=document_id,
            progress=0.0,
            finished_at=datetime.now(UTC),
            error=str(failure),
        )
        conn.commit()
        # Hand the caller the rows that were written, so a 4xx can point at them.
        failure.document_id = document_id
        failure.job_id = job.id
        # The previous active version is deliberately left alone: a bad re-upload must not retire
        # content that is still good. Superseding happens only on the success path below.
        raise failure

    document = Document(
        id=document_id,
        source_name=source_name,
        content_hash=content_hash,
        version=version,
        status="active",
        metadata={**loader_metadata, "bytes": len(raw_bytes), "characters": len(cleaned)},
        created_at=job.created_at,
    )
    # One transaction: the new version, its chunks and the retirement of the old version all land
    # together, so there is never a moment with two active versions of the same source.
    # The version being retired is the source's *active* one, which is not always the previous
    # version: after good -> bad -> good the previous version is the failed one, and the live
    # content is still two versions back.
    retiring = documents.active_for_source(source_name)
    if retiring is not None:
        documents.supersede(retiring.id)
    documents.insert(document)
    documents.insert_chunks(
        [
            Chunk(
                id=str(uuid.uuid4()),
                document_id=document_id,
                document_version=version,
                ordinal=ordinal,
                text=span.text,
                char_start=span.char_start,
                char_end=span.char_end,
            )
            for ordinal, span in enumerate(spans)
        ]
    )
    jobs.finish(
        job.id,
        status="done",
        document_id=document_id,
        progress=1.0,
        finished_at=datetime.now(UTC),
    )
    conn.commit()
    return IngestResult(document=document, job=_reload(jobs, job.id), created_new_version=True)


def _unchanged(conn: sqlite3.Connection, job: Job, previous: Document) -> IngestResult:
    """Identical content: no new row, no chunk changes, no version churn."""
    jobs = JobRepo(conn)
    if previous.status == "failed":
        # The same bytes failed before and would fail again. Skipping the version churn is right,
        # but the attempt is still a failure: answer exactly as the first one did rather than
        # handing back a 200 for content that was never ingested.
        message = str(previous.metadata.get("error", "this content failed to ingest before"))
        jobs.finish(
            job.id,
            status="failed",
            document_id=previous.id,
            progress=0.0,
            finished_at=datetime.now(UTC),
            error=message,
        )
        conn.commit()
        error_class = RECORDED_ERRORS.get(
            str(previous.metadata.get("error_type", "")), MalformedDocumentError
        )
        failure = error_class(message)
        failure.document_id = previous.id
        failure.job_id = job.id
        raise failure
    jobs.finish(
        job.id,
        status="done",
        document_id=previous.id,
        progress=1.0,
        finished_at=datetime.now(UTC),
    )
    conn.commit()
    return IngestResult(document=previous, job=_reload(jobs, job.id), created_new_version=False)


def _reload(jobs: JobRepo, job_id: str) -> Job:
    job = jobs.get(job_id)
    if job is None:  # pragma: no cover - the row was just written in this transaction
        raise RuntimeError(f"job {job_id} vanished after commit")
    return job
