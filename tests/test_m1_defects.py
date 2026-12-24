"""Four defects found in M1 on 2026-12-24 (IMPLEMENTATION_PLAN.md, M1.1)."""

from __future__ import annotations

import sqlite3
import sys
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from tests.sample_documents import write_docx, write_pdf

import graphrag
from graphrag.api.app import create_app
from graphrag.config import Settings
from graphrag.ingestion import pipeline
from graphrag.storage.db import connect, migrate


def _drop(settings: Settings, relative: str, text: str) -> None:
    path = settings.data_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _ingest(client: TestClient, source_path: str) -> dict:
    response = client.post("/api/documents/ingest", json={"source_path": source_path})
    assert response.status_code == 200, response.text
    return response.json()


def _upload(client: TestClient, name: str, payload: bytes):
    return client.post("/api/documents/upload", files={"file": (name, payload)})


def _listed(client: TestClient, status: str = "active") -> list[dict]:
    return client.get("/api/documents", params={"status": status}).json()["documents"]


def _active_names(client: TestClient) -> list[str]:
    return sorted(d["source_name"] for d in _listed(client))


# --- 1. two files with the same name are one document -------------------------------------


def test_same_file_name_in_two_folders_stays_two_documents(
    client: TestClient, settings: Settings
) -> None:
    for folder, text in (("a", "Alpha team notes."), ("b", "Beta team notes.")):
        _drop(settings, f"{folder}/report.txt", text)
        _ingest(client, f"{folder}/report.txt")

    assert _active_names(client) == ["a/report.txt", "b/report.txt"]


def test_an_upload_does_not_retire_a_same_named_file_in_the_data_dir(
    client: TestClient, settings: Settings
) -> None:
    _drop(settings, "report.txt", "Notes dropped into the data dir.")
    _ingest(client, "report.txt")
    assert _upload(client, "report.txt", b"Different notes, uploaded.").status_code == 200

    assert _active_names(client) == ["report.txt", "uploads/report.txt"]


def test_reingesting_an_uploaded_file_is_the_same_source(client: TestClient) -> None:
    first = _upload(client, "report.txt", b"Uploaded once.").json()
    again = _ingest(client, "uploads/report.txt")

    assert again["created_new_version"] is False
    assert again["document"]["id"] == first["document"]["id"]
    assert again["document"]["source_name"] == "uploads/report.txt"


@pytest.mark.skipif(sys.platform != "win32", reason="on Windows the two names are one file")
def test_upload_names_differing_only_in_case_are_one_source(client: TestClient) -> None:
    _upload(client, "Report.txt", b"First wording.")
    _upload(client, "report.txt", b"Second wording.")

    assert _active_names(client) == ["uploads/Report.txt"]


# --- 2. an upload during a slow ingest fails ------------------------------------------------


def test_an_upload_succeeds_while_another_ingest_is_still_parsing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    parsing, release = threading.Event(), threading.Event()
    real_clean = pipeline.clean_text

    def held_clean(text: str) -> str:
        if text.startswith("SLOW"):
            parsing.set()
            release.wait(timeout=30)
        return real_clean(text)

    monkeypatch.setattr(pipeline, "clean_text", held_clean)
    slow_status: list[int] = []
    slow = threading.Thread(
        target=lambda: slow_status.append(
            _upload(client, "slow.txt", b"SLOW document.").status_code
        )
    )
    slow.start()
    try:
        assert parsing.wait(timeout=10), "the slow ingest never started parsing"
        quick = _upload(client, "quick.txt", b"Quick document.")
    finally:
        release.set()
        slow.join(timeout=30)

    assert quick.status_code == 200, quick.text
    assert slow_status == [200]


def _upload_together(client: TestClient, monkeypatch: pytest.MonkeyPatch, payloads: list[bytes]):
    """Upload both under one name, holding each until both have read "no previous version"."""
    both_parsing = threading.Barrier(len(payloads))
    real_clean = pipeline.clean_text

    def meet_then_clean(text: str) -> str:
        both_parsing.wait(timeout=10)
        return real_clean(text)

    monkeypatch.setattr(pipeline, "clean_text", meet_then_clean)
    with ThreadPoolExecutor(len(payloads)) as pool:
        return list(pool.map(lambda payload: _upload(client, "same.txt", payload), payloads))


def test_two_concurrent_versions_of_one_source_become_one_then_two(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    responses = _upload_together(client, monkeypatch, [b"First wording.", b"Second wording."])

    assert [r.status_code for r in responses] == [200, 200]
    rows = _listed(client, "all")
    assert sorted((d["version"], d["status"]) for d in rows) == [(1, "superseded"), (2, "active")]


def test_two_concurrent_copies_of_one_file_make_one_version(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    responses = _upload_together(client, monkeypatch, [b"Same words.", b"Same words."])

    assert [r.status_code for r in responses] == [200, 200]
    assert sorted(r.json()["created_new_version"] for r in responses) == [False, True]
    assert len(_listed(client, "all")) == 1


def test_two_concurrent_copies_of_a_bad_file_record_one_failure(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    responses = _upload_together(client, monkeypatch, [b"   \n\n ", b"   \n\n "])

    assert [r.status_code for r in responses] == [422, 422]
    assert len({r.json()["error"]["details"]["document_id"] for r in responses}) == 1
    assert [d["status"] for d in _listed(client, "all")] == ["failed"]


def test_an_unexpected_error_while_parsing_leaves_the_job_failed(
    conn: sqlite3.Connection, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(text: str) -> str:
        raise RuntimeError("boom")

    monkeypatch.setattr(pipeline, "clean_text", explode)
    with pytest.raises(RuntimeError):
        pipeline.run_ingest(conn, settings, source_name="x.txt", raw_bytes=b"Some text.")

    other = connect(settings.db_path)  # what anyone else can see, not this connection's own view
    try:
        jobs = [tuple(row) for row in other.execute("SELECT status, error FROM jobs")]
    finally:
        other.close()
    assert jobs == [("failed", "unexpected error (RuntimeError)")]


def test_startup_fails_ingest_jobs_a_crash_left_running(settings: Settings) -> None:
    before = connect(settings.db_path)
    migrate(before)
    before.executemany(
        "INSERT INTO jobs (id, kind, status, created_at)"
        " VALUES (?, ?, ?, '2026-01-01T00:00:00+00:00')",
        [
            ("stuck", "ingest", "running"),
            ("finished", "ingest", "done"),
            ("other", "rebuild", "running"),
        ],
    )
    before.commit()
    before.close()

    create_app(settings)

    after = connect(settings.db_path)
    try:
        jobs = {row["id"]: row for row in after.execute("SELECT * FROM jobs")}
    finally:
        after.close()
    assert {job_id: row["status"] for job_id, row in jobs.items()} == {
        "stuck": "failed",
        "finished": "done",
        "other": "running",
    }
    assert jobs["stuck"]["error"] and jobs["stuck"]["finished_at"]


def test_the_database_refuses_a_second_copy_of_a_version(conn: sqlite3.Connection) -> None:
    insert = (
        "INSERT INTO documents (id, source_name, content_hash, version, status, created_at)"
        " VALUES (?, 'a.txt', 'h', 1, 'active', '2026-01-01T00:00:00+00:00')"
    )
    conn.execute(insert, ("one",))
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(insert, ("two",))


# --- 3. the app needs python-multipart, which only an extra installs ------------------------


def test_python_multipart_is_a_core_dependency() -> None:
    pyproject = Path(graphrag.__file__).parents[2] / "pyproject.toml"
    core = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["dependencies"]

    assert any(dependency.startswith("python-multipart") for dependency in core), core


# --- 4. a blank key counts as a configured key ----------------------------------------------


def test_a_blank_api_key_in_an_env_file_counts_as_unset(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("ANTHROPIC_API_KEY=\n", encoding="utf-8")

    settings = Settings(_env_file=env_file, data_dir=tmp_path / "data")

    assert settings.anthropic_api_key is None
    assert settings.public_summary()["anthropic_key_configured"] is False


# --- found in review of fix 3: the app now starts without the docx and pdf readers ----------


@pytest.mark.parametrize(
    ("write", "name", "reader"),
    [(write_docx, "a.docx", "docx"), (write_pdf, "a.pdf", "pypdf")],
)
def test_a_missing_reader_is_not_remembered_against_the_file(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write, name, reader
) -> None:
    payload = write(tmp_path / name, ["A real paragraph."]).read_bytes()

    with monkeypatch.context() as without_reader:
        without_reader.setitem(sys.modules, reader, None)  # makes "import <reader>" fail
        refused = [_upload(client, name, payload) for _ in range(2)]

    assert [r.status_code for r in refused] == [415, 415]
    assert _listed(client, "all") == []
    assert _upload(client, name, payload).status_code == 200
