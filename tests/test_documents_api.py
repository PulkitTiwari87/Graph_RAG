"""The four documents endpoints, end to end through the real app.

Covers the M1 validation list: every format ingests, re-ingest is a no-op, a changed file makes
version 2, bad input gives a clear 4xx plus a failed job, the upload limit holds, errors use the
standard shape, and a 5 MB text file ingests inside 10 s.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from tests.sample_documents import write_docx, write_pdf

from graphrag.api.app import create_app
from graphrag.config import Settings
from graphrag.storage.db import connect


def _upload(client: TestClient, name: str, payload: bytes):
    return client.post("/api/documents/upload", files={"file": (name, payload)})


def _rows(settings: Settings, table: str) -> int:
    conn: sqlite3.Connection = connect(settings.db_path)
    try:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    finally:
        conn.close()


# --- mounting -----------------------------------------------------------------------------


def test_documents_are_served_under_the_api_prefix(client: TestClient) -> None:
    """Everything the API serves lives under /api, next to /api/health (D1)."""
    assert client.get("/api/documents").status_code == 200
    assert client.get("/documents").status_code == 404


# --- upload -------------------------------------------------------------------------------


def test_upload_returns_the_document_and_a_finished_job(client: TestClient) -> None:
    response = _upload(client, "note.txt", b"First sentence. Second sentence.")
    assert response.status_code == 200
    body = response.json()

    assert body["document"]["source_name"] == "uploads/note.txt"
    assert body["document"]["version"] == 1
    assert body["document"]["status"] == "active"
    assert body["document"]["chunk_count"] >= 1
    assert len(body["document"]["content_hash"]) == 64
    assert body["job"]["status"] == "done"
    assert body["job"]["progress"] == 1.0
    assert body["job"]["document_id"] == body["document"]["id"]
    assert body["created_new_version"] is True


@pytest.mark.parametrize(
    ("name", "payload"),
    [
        ("plain.txt", b"A plain text file. With two sentences."),
        ("notes.md", b"# Heading\n\nSome markdown prose here."),
        ("people.csv", b"name,city\nAda,London\nGrace,New York\n"),
        ("data.json", b'{"name": "Ada", "tags": ["maths"]}'),
    ],
)
def test_each_text_format_ingests(client: TestClient, name: str, payload: bytes) -> None:
    response = _upload(client, name, payload)
    assert response.status_code == 200, response.text
    assert response.json()["document"]["chunk_count"] >= 1


def test_docx_ingests(client: TestClient, tmp_path: Path) -> None:
    path = write_docx(tmp_path / "doc.docx", ["First paragraph.", "Second paragraph."])
    response = _upload(client, "doc.docx", path.read_bytes())
    assert response.status_code == 200, response.text
    assert response.json()["document"]["chunk_count"] >= 1


def test_pdf_ingests(client: TestClient, tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "doc.pdf", ["Hello from a PDF.", "Second line here."])
    response = _upload(client, "doc.pdf", path.read_bytes())
    assert response.status_code == 200, response.text
    assert response.json()["document"]["chunk_count"] >= 1


def test_upload_stores_the_raw_bytes(client: TestClient, settings: Settings) -> None:
    _upload(client, "note.txt", b"Durable enough.")
    assert (settings.data_dir / "uploads" / "note.txt").read_bytes() == b"Durable enough."


def test_upload_sanitises_a_traversal_filename(client: TestClient, settings: Settings) -> None:
    response = _upload(client, "../../escape.txt", b"Should stay put.")
    assert response.status_code == 200
    assert response.json()["document"]["source_name"] == "uploads/escape.txt"
    assert (settings.data_dir / "uploads" / "escape.txt").is_file()


def test_identical_reupload_is_a_no_op(client: TestClient, settings: Settings) -> None:
    payload = b"Exactly the same bytes."
    first = _upload(client, "note.txt", payload).json()
    second = _upload(client, "note.txt", payload).json()

    assert second["created_new_version"] is False
    assert second["document"]["id"] == first["document"]["id"]
    assert second["document"]["version"] == 1
    assert _rows(settings, "documents") == 1
    assert _rows(settings, "jobs") == 2


def test_changed_file_creates_version_two_and_supersedes(client: TestClient) -> None:
    first = _upload(client, "note.txt", b"Original wording here.").json()
    second = _upload(client, "note.txt", b"Replacement wording here.").json()

    assert second["document"]["version"] == 2
    assert second["document"]["status"] == "active"

    old = client.get(f"/api/documents/{first['document']['id']}").json()
    assert old["document"]["status"] == "superseded"
    assert old["chunks"] and all(c["superseded"] for c in old["chunks"])

    listed = client.get("/api/documents").json()
    assert [d["id"] for d in listed["documents"]] == [second["document"]["id"]]
    assert listed["total"] == 1


# --- rejected input ------------------------------------------------------------------------


def test_unsupported_extension_is_415_with_nothing_written(
    client: TestClient, settings: Settings
) -> None:
    response = _upload(client, "archive.zip", b"PK\x03\x04")
    error = response.json()["error"]

    assert response.status_code == 415
    assert error["code"] == "unsupported_file_type"
    assert error["request_id"] == response.headers["x-request-id"]
    assert _rows(settings, "documents") == 0
    assert _rows(settings, "jobs") == 0


def test_oversized_upload_is_413_with_nothing_written(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", max_upload_mb=1, _env_file=None)
    with TestClient(create_app(settings)) as client:
        response = _upload(client, "big.txt", b"x" * (1024 * 1024 + 10))
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "file_too_large"
    assert _rows(settings, "documents") == 0
    assert _rows(settings, "jobs") == 0


def test_malformed_file_is_422_and_records_a_failed_document_and_job(
    client: TestClient, settings: Settings
) -> None:
    response = _upload(client, "broken.json", b'{"broken": ,}')
    error = response.json()["error"]

    assert response.status_code == 422
    assert error["code"] == "malformed_document"
    assert "not valid JSON" in error["message"]
    # The rows that were written are named, so the caller can read the failure back.
    document_id = error["details"]["document_id"]
    assert error["details"]["job_id"]

    detail = client.get(f"/api/documents/{document_id}").json()
    assert detail["document"]["status"] == "failed"
    assert detail["chunks"] == []
    assert detail["job"]["status"] == "failed"
    assert "not valid JSON" in detail["job"]["error"]
    assert _rows(settings, "documents") == 1


def test_empty_file_is_422_and_records_a_failed_document(client: TestClient) -> None:
    response = _upload(client, "blank.txt", b"   \n\n\t  ")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_document"

    document_id = response.json()["error"]["details"]["document_id"]
    assert client.get(f"/api/documents/{document_id}").json()["document"]["status"] == "failed"


def test_a_scanned_pdf_with_no_text_is_reported_not_crashed(
    client: TestClient, tmp_path: Path
) -> None:
    path = write_pdf(tmp_path / "scan.pdf", [])
    response = _upload(client, "scan.pdf", path.read_bytes())
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_document"


def test_upload_without_a_file_uses_the_standard_validation_shape(client: TestClient) -> None:
    response = client.post("/api/documents/upload")
    error = response.json()["error"]
    assert response.status_code == 422
    assert error["code"] == "validation_error"
    assert error["details"][0]["where"].endswith("file")


# --- ingest from the data dir ----------------------------------------------------------------


def test_ingest_reads_a_file_already_in_the_data_dir(
    client: TestClient, settings: Settings
) -> None:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    (settings.data_dir / "dropped.txt").write_text("Dropped in by hand.", encoding="utf-8")

    response = client.post("/api/documents/ingest", json={"source_path": "dropped.txt"})
    assert response.status_code == 200, response.text
    assert response.json()["document"]["source_name"] == "dropped.txt"


def test_ingest_accepts_a_nested_relative_path(client: TestClient, settings: Settings) -> None:
    nested = settings.data_dir / "corpus" / "deep"
    nested.mkdir(parents=True, exist_ok=True)
    (nested / "a.txt").write_text("Nested content.", encoding="utf-8")

    response = client.post("/api/documents/ingest", json={"source_path": "corpus/deep/a.txt"})
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("source_path", ["../outside.txt", "corpus/../../outside.txt"])
def test_ingest_rejects_a_path_outside_the_data_dir(
    client: TestClient, settings: Settings, source_path: str
) -> None:
    settings.data_dir.parent.mkdir(parents=True, exist_ok=True)
    (settings.data_dir.parent / "outside.txt").write_text("secret", encoding="utf-8")

    response = client.post("/api/documents/ingest", json={"source_path": source_path})
    assert response.status_code == 400
    assert "data dir" in response.json()["error"]["message"]


def test_ingest_rejects_an_absolute_path(client: TestClient, tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    response = client.post("/api/documents/ingest", json={"source_path": str(outside)})
    assert response.status_code == 400


def test_ingest_missing_file_is_404(client: TestClient) -> None:
    response = client.post("/api/documents/ingest", json={"source_path": "nope.txt"})
    assert response.status_code == 404
    assert response.json()["error"]["request_id"] == response.headers["x-request-id"]


def test_ingest_requires_a_source_path(client: TestClient) -> None:
    response = client.post("/api/documents/ingest", json={})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


# --- listing and detail ------------------------------------------------------------------


def test_list_defaults_to_active_and_paginates(client: TestClient) -> None:
    for index in range(5):
        _upload(client, f"doc{index}.txt", f"Document number {index} here.".encode())
    _upload(client, "doc0.txt", b"Document number 0 has been revised.")

    active = client.get("/api/documents").json()
    assert active["total"] == 5
    assert all(d["status"] == "active" for d in active["documents"])

    everything = client.get("/api/documents", params={"status": "all"}).json()
    assert everything["total"] == 6

    page = client.get("/api/documents", params={"limit": 2, "offset": 0}).json()
    assert len(page["documents"]) == 2
    assert page["total"] == 5  # the filter total, not the page length

    superseded = client.get("/api/documents", params={"status": "superseded"}).json()
    assert superseded["total"] == 1


@pytest.mark.parametrize(
    ("params", "where"),
    [({"limit": 0}, "limit"), ({"limit": 201}, "limit"), ({"offset": -1}, "offset")],
)
def test_list_rejects_out_of_range_paging(client: TestClient, params: dict, where: str) -> None:
    response = client.get("/api/documents", params=params)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert any(where in detail["where"] for detail in response.json()["error"]["details"])


def test_list_rejects_an_unknown_status(client: TestClient) -> None:
    response = client.get("/api/documents", params={"status": "nonsense"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_detail_returns_ordered_chunks_with_offsets_and_the_job(client: TestClient) -> None:
    text = " ".join(f"Sentence {i} of this document." for i in range(60))
    created = _upload(client, "long.txt", text.encode()).json()

    detail = client.get(f"/api/documents/{created['document']['id']}").json()
    chunks = detail["chunks"]

    assert detail["document"]["id"] == created["document"]["id"]
    assert detail["job"]["id"] == created["job"]["id"]
    assert len(chunks) > 1
    assert [c["ordinal"] for c in chunks] == list(range(len(chunks)))
    assert all(text[c["char_start"] : c["char_end"]] == c["text"] for c in chunks)
    assert detail["document"]["chunk_count"] == len(chunks)


def test_detail_of_an_unknown_document_is_404(client: TestClient) -> None:
    response = client.get("/api/documents/does-not-exist")
    error = response.json()["error"]
    assert response.status_code == 404
    assert error["code"] == "http_error"
    assert error["request_id"] == response.headers["x-request-id"]


def test_metadata_survives_to_the_api(client: TestClient) -> None:
    payload = json.dumps({"name": "Ada"}).encode()
    document = _upload(client, "data.json", payload).json()["document"]
    assert document["metadata"]["loader"] == "json"
    assert document["metadata"]["bytes"] == len(payload)


# --- throughput ------------------------------------------------------------------------------


def test_five_megabyte_text_file_ingests_under_ten_seconds(client: TestClient) -> None:
    sentence = "This sentence is here to pad the document to a realistic size. "
    payload = (sentence * (5 * 1024 * 1024 // len(sentence) + 1))[: 5 * 1024 * 1024].encode()
    assert len(payload) == 5 * 1024 * 1024

    started = time.perf_counter()
    response = client.post("/api/documents/upload", files={"file": ("big.txt", payload)})
    elapsed = time.perf_counter() - started

    assert response.status_code == 200, response.text
    assert response.json()["document"]["chunk_count"] > 1000
    assert elapsed < 10, f"5 MB ingest took {elapsed:.2f}s"
