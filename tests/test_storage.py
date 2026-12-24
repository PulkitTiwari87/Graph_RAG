"""Storage behaviour: migrations, pragmas, versioning writes, paging and job transitions."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from graphrag.config import Settings
from graphrag.domain.models import Chunk, Document, Job
from graphrag.storage.db import connect, migrate
from graphrag.storage.documents import DocumentRepo
from graphrag.storage.jobs import JobRepo


def _document(source: str = "a.txt", version: int = 1, status: str = "active") -> Document:
    return Document(
        id=f"doc-{source}-{version}",
        source_name=source,
        content_hash=f"hash-{version}",
        version=version,
        status=status,  # type: ignore[arg-type]
        metadata={"source_name": source},
        created_at=datetime.now(UTC),
    )


def _chunk(document: Document, ordinal: int) -> Chunk:
    return Chunk(
        id=f"{document.id}-c{ordinal}",
        document_id=document.id,
        document_version=document.version,
        ordinal=ordinal,
        text=f"chunk {ordinal}",
        char_start=ordinal * 10,
        char_end=ordinal * 10 + 7,
    )


def test_connect_creates_folder_and_sets_pragmas(tmp_path: Path) -> None:
    conn = connect(tmp_path / "nested" / "graphrag.sqlite3")
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        conn.close()


def test_migrate_is_idempotent(settings: Settings) -> None:
    conn = connect(settings.db_path)
    try:
        migrate(conn)
        migrate(conn)
        versions = [r["version"] for r in conn.execute("SELECT version FROM schema_migrations")]
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        assert versions == [1, 2, 3, 4]
        assert {"documents", "chunks", "jobs", "schema_migrations"} <= tables
    finally:
        conn.close()


def test_foreign_keys_reject_an_orphan_chunk(conn: sqlite3.Connection) -> None:
    repo = DocumentRepo(conn)
    orphan = _chunk(_document(), 0)
    with pytest.raises(sqlite3.IntegrityError):
        repo.insert_chunks([orphan])


def test_document_round_trip_keeps_metadata_and_timestamp(conn: sqlite3.Connection) -> None:
    repo = DocumentRepo(conn)
    doc = _document()
    repo.insert(doc)
    conn.commit()

    loaded = repo.get(doc.id)
    assert loaded is not None
    assert loaded.metadata == {"source_name": "a.txt"}
    assert loaded.created_at == doc.created_at
    assert loaded.status == "active"


def test_latest_for_source_returns_the_highest_version(conn: sqlite3.Connection) -> None:
    repo = DocumentRepo(conn)
    repo.insert(_document(version=1, status="superseded"))
    repo.insert(_document(version=2))
    repo.insert(_document(source="b.txt", version=1))
    conn.commit()

    latest = repo.latest_for_source("a.txt")
    assert latest is not None and latest.version == 2
    assert repo.latest_for_source("missing.txt") is None


def test_supersede_retires_the_document_and_its_chunks(conn: sqlite3.Connection) -> None:
    repo = DocumentRepo(conn)
    doc = _document()
    repo.insert(doc)
    repo.insert_chunks([_chunk(doc, 0), _chunk(doc, 1)])
    conn.commit()

    repo.supersede(doc.id)
    conn.commit()

    retired = repo.get(doc.id)
    assert retired is not None and retired.status == "superseded"
    assert all(c.superseded for c in repo.chunks_for_document(doc.id))


def test_list_total_counts_the_filter_not_the_page(conn: sqlite3.Connection) -> None:
    repo = DocumentRepo(conn)
    for version in range(1, 6):
        repo.insert(_document(version=version, status="active"))
    repo.insert(_document(source="z.txt", version=1, status="failed"))
    conn.commit()

    page, total = repo.list(status="active", limit=2, offset=0)
    assert len(page) == 2
    assert total == 5

    everything, total_all = repo.list(status=None, limit=50, offset=0)
    assert len(everything) == 6
    assert total_all == 6


def test_chunks_come_back_in_ordinal_order(conn: sqlite3.Connection) -> None:
    repo = DocumentRepo(conn)
    doc = _document()
    repo.insert(doc)
    repo.insert_chunks([_chunk(doc, 2), _chunk(doc, 0), _chunk(doc, 1)])
    conn.commit()

    assert [c.ordinal for c in repo.chunks_for_document(doc.id)] == [0, 1, 2]
    assert repo.chunk_count(doc.id) == 3


def test_insert_chunks_accepts_an_empty_list(conn: sqlite3.Connection) -> None:
    repo = DocumentRepo(conn)
    repo.insert_chunks([])
    assert repo.chunk_count("nobody") == 0


def test_job_finishes_with_a_document_and_timestamp(conn: sqlite3.Connection) -> None:
    documents, jobs = DocumentRepo(conn), JobRepo(conn)
    doc = _document()
    created = datetime.now(UTC)
    jobs.insert(Job(id="job-1", kind="ingest", status="running", created_at=created))
    documents.insert(doc)
    conn.commit()

    finished = datetime.now(UTC)
    jobs.finish(
        "job-1", status="done", document_id=doc.id, progress=1.0, finished_at=finished
    )
    conn.commit()

    job = jobs.get("job-1")
    assert job is not None
    assert (job.status, job.progress, job.document_id) == ("done", 1.0, doc.id)
    assert job.finished_at == finished
    assert job.error is None
    assert jobs.latest_for_document(doc.id) == job


def test_failed_job_keeps_its_error(conn: sqlite3.Connection) -> None:
    jobs = JobRepo(conn)
    jobs.insert(Job(id="job-2", kind="ingest", status="running", created_at=datetime.now(UTC)))
    jobs.finish(
        "job-2",
        status="failed",
        document_id=None,
        progress=0.0,
        finished_at=datetime.now(UTC),
        error="boom",
    )
    conn.commit()

    job = jobs.get("job-2")
    assert job is not None and job.status == "failed" and job.error == "boom"
    assert jobs.get("missing") is None
