"""The minor M1 review items (docs/HANDOVER.md section 2: C1-3 to C1-7, C2-2, C2-4, C2-5)."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from graphrag.domain.models import Chunk, Document, Job
from graphrag.ingestion.chunking import chunk_text
from graphrag.ingestion.errors import IngestionError
from graphrag.ingestion.loaders import load_file
from graphrag.storage import db
from graphrag.storage.documents import DocumentRepo
from graphrag.storage.jobs import JobRepo

NEW_YEAR = datetime(2026, 1, 1, tzinfo=UTC)


def _document(source: str = "a.txt", created_at: datetime = NEW_YEAR) -> Document:
    return Document(
        id=f"doc-{source}",
        source_name=source,
        content_hash="hash",
        version=1,
        status="active",
        created_at=created_at,
    )


def _job(job_id: str, *, document_id: str | None = None, created_at: datetime = NEW_YEAR) -> Job:
    return Job(
        id=job_id,
        kind="ingest",
        status="done",
        document_id=document_id,
        created_at=created_at,
    )


# --- C1-3: the schema's own guarantees -------------------------------------------------------


@pytest.mark.parametrize(
    "insert",
    [
        "INSERT INTO documents (id, source_name, content_hash, version, status, created_at)"
        " VALUES ('d', 'a', 'h', 1, 'bogus', 'now')",
        "INSERT INTO jobs (id, kind, status, created_at) VALUES ('j', 'ingest', 'bogus', 'now')",
    ],
)
def test_the_schema_refuses_an_unknown_status(conn: sqlite3.Connection, insert: str) -> None:
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        conn.execute(insert)


def test_deleting_a_document_removes_its_chunks_and_unlinks_its_jobs(
    conn: sqlite3.Connection,
) -> None:
    documents, jobs = DocumentRepo(conn), JobRepo(conn)
    document = _document()
    documents.insert(document)
    documents.insert_chunks(
        [
            Chunk(
                id="c0",
                document_id=document.id,
                document_version=1,
                ordinal=0,
                text="x",
                char_start=0,
                char_end=1,
            )
        ]
    )
    jobs.insert(_job("j1", document_id=document.id))

    conn.execute("DELETE FROM documents WHERE id = ?", (document.id,))

    assert documents.chunk_count(document.id) == 0
    job = jobs.get("j1")
    assert job is not None and job.document_id is None


# --- C1-4, C1-5: migrations ------------------------------------------------------------------


def test_migrations_run_in_version_order_however_they_are_declared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        db,
        "MIGRATIONS",
        (
            (2, "CREATE INDEX IF NOT EXISTS i ON t(x);"),
            (1, "CREATE TABLE IF NOT EXISTS t (x);"),
        ),
    )
    conn = db.connect(tmp_path / "order.sqlite3")
    try:
        db.migrate(conn)
        applied = [row["version"] for row in conn.execute("SELECT version FROM schema_migrations")]
    finally:
        conn.close()

    assert applied == [1, 2]


def test_every_migration_can_be_applied_twice(conn: sqlite3.Connection) -> None:
    """A crash between a migration and the row recording it re-runs it at the next start."""
    for _, sql in db.MIGRATIONS:
        conn.executescript(sql)


# --- C1-6, C1-7: timestamps ------------------------------------------------------------------


def test_document_timestamps_are_stored_in_utc_so_text_order_is_time_order(
    conn: sqlite3.Connection,
) -> None:
    documents = DocumentRepo(conn)
    older = datetime(2026, 1, 1, 10, tzinfo=timezone(timedelta(hours=5)))  # 05:00 UTC
    newer = datetime(2026, 1, 1, 6, tzinfo=UTC)
    documents.insert(_document("older.txt", older))
    documents.insert(_document("newer.txt", newer))

    listed, _ = documents.list(status=None, limit=10, offset=0)

    assert [d.source_name for d in listed] == ["newer.txt", "older.txt"]
    assert listed[1].created_at == older


def test_job_timestamps_are_stored_in_utc_and_naive_means_utc(conn: sqlite3.Connection) -> None:
    jobs = JobRepo(conn)
    jobs.insert(_job("j1", created_at=datetime(2026, 1, 1, 6)))
    jobs.finish(
        "j1",
        status="done",
        document_id=None,
        progress=1.0,
        finished_at=datetime(2026, 1, 1, 12, tzinfo=timezone(timedelta(hours=5))),
    )

    job = jobs.get("j1")

    assert job is not None and job.finished_at is not None
    assert job.created_at == datetime(2026, 1, 1, 6, tzinfo=UTC)
    assert job.finished_at.utcoffset() == timedelta(0)


def test_two_jobs_at_the_same_instant_resolve_to_the_one_written_last(
    conn: sqlite3.Connection,
) -> None:
    documents, jobs = DocumentRepo(conn), JobRepo(conn)
    document = _document()
    documents.insert(document)
    for job_id in ("z-first", "a-second"):
        jobs.insert(_job(job_id, document_id=document.id))

    latest = jobs.latest_for_document(document.id)

    assert latest is not None and latest.id == "a-second"


# --- C2-2, C2-5: loaders ---------------------------------------------------------------------


def test_a_missing_file_raises_an_ingestion_error(tmp_path: Path) -> None:
    with pytest.raises(IngestionError, match="gone.txt"):
        load_file(tmp_path / "gone.txt")


def test_csv_values_beyond_the_header_are_dropped_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "people.csv"
    path.write_text("name,city\nAda,London,EXTRA\nGrace,New York,\n", encoding="utf-8")

    loaded = load_file(path)

    assert "EXTRA" not in loaded.text
    assert "people.csv: 1 row(s)" in caplog.text  # the trailing comma lost nothing


def test_csv_row_count_leaves_out_rows_with_no_values(tmp_path: Path) -> None:
    path = tmp_path / "people.csv"
    path.write_text("name,city\nAda,London\n,\n", encoding="utf-8")

    assert load_file(path).metadata["rows"] == 1


# --- before M3 and M4 ------------------------------------------------------------------------


def test_superseding_a_failed_version_leaves_its_record_alone(conn: sqlite3.Connection) -> None:
    documents = DocumentRepo(conn)
    failed = _document().model_copy(update={"status": "failed"})
    documents.insert(failed)

    documents.supersede(failed.id)

    kept = documents.get(failed.id)
    assert kept is not None and kept.status == "failed"


def test_single_sentence_chunks_do_not_overlap() -> None:
    text = " ".join(f"This sentence is long enough to fill a chunk, number {i}." for i in range(3))

    chunks = chunk_text(text, 100, 95)

    assert len(chunks) == 3
    assert all(a.char_end <= b.char_start for a, b in zip(chunks, chunks[1:], strict=False))


# --- C2-4: chunking without overlap ----------------------------------------------------------


def test_without_overlap_only_whitespace_is_left_uncovered() -> None:
    text = " ".join(f"Sentence number {i} is here." for i in range(150))
    covered: set[int] = set()
    for chunk in chunk_text(text, 280, 0):
        covered.update(range(chunk.char_start, chunk.char_end))

    missed = set(range(len(text))) - covered

    assert missed and all(text[i].isspace() for i in missed)
