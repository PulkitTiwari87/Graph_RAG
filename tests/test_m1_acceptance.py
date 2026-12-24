"""QA acceptance cover for the M1 validation list, written by the validator rather than the author.

These are the checks that were missing once the rest of the suite was in place, so each one here
fails for a different reason than any existing test:

* good -> bad -> good is covered in ``test_pipeline`` at the ``run_ingest`` level; the symptom that
  made it matter was user-visible (``GET /api/documents?status=active`` listing one source twice),
  so it is asserted here through the API and against the ``documents`` rows.
* the no-op re-ingest is covered by row *counts*; identical chunk *ids* prove the chunks were left
  alone rather than deleted and rewritten with the same count.
"""

from __future__ import annotations

import sqlite3

from fastapi.testclient import TestClient

from graphrag.config import Settings
from graphrag.storage.db import connect


def _upload(client: TestClient, name: str, payload: bytes):
    return client.post("/api/documents/upload", files={"file": (name, payload)})


def _active_rows(settings: Settings, source_name: str) -> list[tuple[str, int]]:
    """(id, version) of every row still marked active for one source."""
    conn: sqlite3.Connection = connect(settings.db_path)
    try:
        return [
            (row["id"], row["version"])
            for row in conn.execute(
                "SELECT id, version FROM documents WHERE source_name = ? AND status = 'active'"
                " ORDER BY version",
                (source_name,),
            )
        ]
    finally:
        conn.close()


def _chunk_ids(settings: Settings, document_id: str) -> list[str]:
    conn: sqlite3.Connection = connect(settings.db_path)
    try:
        return [
            row["id"]
            for row in conn.execute(
                "SELECT id FROM chunks WHERE document_id = ? ORDER BY ordinal", (document_id,)
            )
        ]
    finally:
        conn.close()


# --- good -> bad -> good ----------------------------------------------------------------------


def test_a_good_version_after_a_failed_one_leaves_exactly_one_active_row(
    client: TestClient, settings: Settings
) -> None:
    """The regression behind the duplicate listing: retiring the previous version must not depend
    on that version being ``active``. After good -> bad -> good the ``failed`` row sits between, so
    a retire that only looks at the active row would leave v1 and v3 both active."""
    first = _upload(client, "report.json", b'{"wording": "first"}').json()

    assert _upload(client, "report.json", b"{ not valid json at all").status_code == 422
    third = _upload(client, "report.json", b'{"wording": "third"}')

    assert third.status_code == 200, third.text
    assert third.json()["document"]["version"] == 3

    active = _active_rows(settings, "uploads/report.json")
    assert active == [(third.json()["document"]["id"], 3)], f"expected only v3 active, got {active}"

    old = client.get(f"/api/documents/{first['document']['id']}").json()
    assert old["document"]["status"] == "superseded"


def test_the_active_listing_shows_a_source_once_after_a_failed_version(
    client: TestClient,
) -> None:
    """The user-visible symptom, asserted where a user would see it."""
    _upload(client, "notes.json", b'{"notes": "original"}')
    _upload(client, "notes.json", b"{ broken")
    _upload(client, "notes.json", b'{"notes": "replacement"}')

    listing = client.get("/api/documents", params={"status": "active"}).json()
    names = [document["source_name"] for document in listing["documents"]]

    listed = names.count("uploads/notes.json")
    assert listed == 1, f"source listed {listed} times"
    assert listing["total"] == 1


def test_a_failed_version_is_not_reported_as_superseded(
    client: TestClient, settings: Settings
) -> None:
    """A failed row must keep saying ``failed``; retiring the old version must not flip it."""
    _upload(client, "doc.json", b'{"wording": "good"}')
    failed_id = _upload(client, "doc.json", b"{ broken").json()["error"]["details"]["document_id"]
    _upload(client, "doc.json", b'{"wording": "newer"}')

    assert client.get(f"/api/documents/{failed_id}").json()["document"]["status"] == "failed"
    assert [version for _, version in _active_rows(settings, "uploads/doc.json")] == [3]


# --- no-op re-ingest --------------------------------------------------------------------------


def test_identical_reingest_leaves_the_original_chunk_rows_untouched(
    client: TestClient, settings: Settings
) -> None:
    """Equal row counts would also hold if the chunks were deleted and rewritten; equal ids prove
    the no-op branch returned before touching them."""
    payload = b"One sentence. Another sentence. A third sentence to make several chunks plausible."
    document_id = _upload(client, "stable.txt", payload).json()["document"]["id"]
    before = _chunk_ids(settings, document_id)

    assert _upload(client, "stable.txt", payload).json()["created_new_version"] is False

    assert before, "expected at least one chunk to compare"
    assert _chunk_ids(settings, document_id) == before
