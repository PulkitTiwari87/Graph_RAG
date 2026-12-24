"""Pipeline behaviour: hashing, versioning, superseding, and the recorded-failure path."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from graphrag.config import Settings
from graphrag.ingestion.errors import (
    EmptyDocumentError,
    FileTooLargeError,
    MalformedDocumentError,
    UnsupportedFileTypeError,
)
from graphrag.ingestion.pipeline import run_ingest
from graphrag.storage.documents import DocumentRepo


def _counts(conn: sqlite3.Connection) -> tuple[int, int]:
    documents = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    jobs = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    return documents, jobs


def test_first_ingest_creates_version_one_with_chunks(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    result = run_ingest(
        conn, settings, source_name="a.txt", raw_bytes=b"First sentence. Second sentence."
    )
    assert result.created_new_version is True
    assert (result.document.version, result.document.status) == (1, "active")
    assert result.job.status == "done"
    assert result.job.progress == 1.0
    assert result.job.document_id == result.document.id
    assert result.job.finished_at is not None
    assert DocumentRepo(conn).chunk_count(result.document.id) >= 1


def test_identical_reingest_is_a_no_op(conn: sqlite3.Connection, settings: Settings) -> None:
    body = b"Exactly the same bytes every time."
    first = run_ingest(conn, settings, source_name="a.txt", raw_bytes=body)
    chunks_before = DocumentRepo(conn).chunks_for_document(first.document.id)

    second = run_ingest(conn, settings, source_name="a.txt", raw_bytes=body)

    assert second.created_new_version is False
    assert second.document.id == first.document.id
    assert second.document.version == 1
    assert second.job.id != first.job.id  # the attempt is still recorded
    assert second.job.status == "done"
    documents, jobs = _counts(conn)
    assert documents == 1
    assert jobs == 2
    assert DocumentRepo(conn).chunks_for_document(first.document.id) == chunks_before


def test_changed_content_creates_version_two_and_supersedes_the_old_one(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    repo = DocumentRepo(conn)
    first = run_ingest(conn, settings, source_name="a.txt", raw_bytes=b"Original text here.")
    second = run_ingest(conn, settings, source_name="a.txt", raw_bytes=b"Replacement text here.")

    assert second.created_new_version is True
    assert second.document.version == 2
    assert second.document.status == "active"

    old = repo.get(first.document.id)
    assert old is not None and old.status == "superseded"
    assert all(c.superseded for c in repo.chunks_for_document(first.document.id))
    assert not any(c.superseded for c in repo.chunks_for_document(second.document.id))

    active, total = repo.list(status="active", limit=50, offset=0)
    assert [d.id for d in active] == [second.document.id]
    assert total == 1


def test_a_third_version_supersedes_only_the_second(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    run_ingest(conn, settings, source_name="a.txt", raw_bytes=b"One.")
    run_ingest(conn, settings, source_name="a.txt", raw_bytes=b"Two.")
    third = run_ingest(conn, settings, source_name="a.txt", raw_bytes=b"Three.")

    assert third.document.version == 3
    statuses = [
        row["status"] for row in conn.execute("SELECT status FROM documents ORDER BY version")
    ]
    assert statuses == ["superseded", "superseded", "active"]


def test_different_sources_version_independently(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    run_ingest(conn, settings, source_name="a.txt", raw_bytes=b"Content for a.")
    b_first = run_ingest(conn, settings, source_name="b.txt", raw_bytes=b"Content for b.")
    assert b_first.document.version == 1


def test_malformed_file_records_a_failed_document_and_job_then_raises(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    with pytest.raises(MalformedDocumentError):
        run_ingest(conn, settings, source_name="bad.json", raw_bytes=b'{"broken": ,}')

    repo = DocumentRepo(conn)
    failed, total = repo.list(status="failed", limit=50, offset=0)
    assert total == 1
    assert failed[0].source_name == "bad.json"
    assert failed[0].version == 1
    assert repo.chunk_count(failed[0].id) == 0

    job = conn.execute("SELECT status, error, document_id FROM jobs").fetchone()
    assert job["status"] == "failed"
    assert job["document_id"] == failed[0].id
    assert "not valid JSON" in job["error"]


def test_empty_file_records_a_failed_document_and_job_then_raises(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    with pytest.raises(EmptyDocumentError):
        run_ingest(conn, settings, source_name="blank.txt", raw_bytes=b"   \n\n\t  ")

    failed, total = DocumentRepo(conn).list(status="failed", limit=50, offset=0)
    assert total == 1
    assert "no text content" in failed[0].metadata["error"]


def test_a_failed_new_version_leaves_the_good_one_active(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    """A bad re-upload must not retire content that is still good."""
    good = run_ingest(conn, settings, source_name="a.json", raw_bytes=b'{"ok": true}')
    with pytest.raises(MalformedDocumentError):
        run_ingest(conn, settings, source_name="a.json", raw_bytes=b"{not json")

    repo = DocumentRepo(conn)
    still_there = repo.get(good.document.id)
    assert still_there is not None and still_there.status == "active"
    assert not any(c.superseded for c in repo.chunks_for_document(good.document.id))


def test_a_good_version_after_a_failed_one_still_retires_the_old_active(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    """good -> bad -> good: the failed version sits between, but only one version stays active."""
    first = run_ingest(conn, settings, source_name="a.json", raw_bytes=b'{"ok": 1}')
    with pytest.raises(MalformedDocumentError):
        run_ingest(conn, settings, source_name="a.json", raw_bytes=b"{not json")
    third = run_ingest(conn, settings, source_name="a.json", raw_bytes=b'{"ok": 2}')

    repo = DocumentRepo(conn)
    assert third.document.version == 3
    old = repo.get(first.document.id)
    assert old is not None and old.status == "superseded"
    assert all(c.superseded for c in repo.chunks_for_document(first.document.id))

    active, total = repo.list(status="active", limit=50, offset=0)
    assert [d.id for d in active] == [third.document.id]
    assert total == 1


def test_resubmitting_the_same_malformed_file_does_not_churn_versions(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    body = b'{"broken": ,}'
    with pytest.raises(MalformedDocumentError) as first:
        run_ingest(conn, settings, source_name="bad.json", raw_bytes=body)
    # Identical bytes are not reprocessed, but the answer is still the failure it was: replaying the
    # recorded error beats a 200 that would claim the document ingested.
    with pytest.raises(MalformedDocumentError) as second:
        run_ingest(conn, settings, source_name="bad.json", raw_bytes=body)

    assert second.value.document_id == first.value.document_id
    assert str(second.value) == str(first.value)

    stored = DocumentRepo(conn).latest_for_source("bad.json")
    assert stored is not None
    assert (stored.id, stored.version, stored.status) == (first.value.document_id, 1, "failed")
    # The point of this test: no version churn. One document row, one job per attempt.
    assert _counts(conn) == (1, 2)


def test_unsupported_extension_writes_nothing(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    with pytest.raises(UnsupportedFileTypeError):
        run_ingest(conn, settings, source_name="archive.zip", raw_bytes=b"PK\x03\x04")
    assert _counts(conn) == (0, 0)


def test_oversized_payload_writes_nothing(conn: sqlite3.Connection, tmp_path: Path) -> None:
    small = Settings(data_dir=tmp_path / "data", max_upload_mb=1, _env_file=None)
    with pytest.raises(FileTooLargeError, match="1 MB"):
        run_ingest(conn, small, source_name="big.txt", raw_bytes=b"x" * (1024 * 1024 + 1))
    assert _counts(conn) == (0, 0)


def test_chunk_offsets_survive_the_round_trip(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    body = " ".join(f"Sentence number {i} of the document." for i in range(400)).encode()
    result = run_ingest(conn, settings, source_name="long.txt", raw_bytes=body)
    chunks = DocumentRepo(conn).chunks_for_document(result.document.id)
    cleaned = body.decode()

    assert len(chunks) > 1
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert all(cleaned[c.char_start : c.char_end] == c.text for c in chunks)
    assert all(c.document_version == 1 for c in chunks)


def test_metadata_records_the_loader_and_sizes(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    body = b"name,city\nAda,London\n"
    result = run_ingest(conn, settings, source_name="people.csv", raw_bytes=body)
    assert result.document.metadata["loader"] == "csv"
    assert result.document.metadata["bytes"] == len(body)
    assert result.document.metadata["characters"] > 0
