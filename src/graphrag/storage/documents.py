"""Document and chunk persistence.

Raw SQL on purpose (per TECHNICAL_DECISIONS: no ORM). The repo never commits: the caller owns the
transaction so that a document row and its chunks land together or not at all.
"""

from __future__ import annotations

import builtins
import json
import sqlite3
from datetime import datetime

from graphrag.domain.models import Chunk, Document, DocumentStatus
from graphrag.storage.db import utc_text

_DOC_COLUMNS = "id, source_name, content_hash, version, status, metadata_json, created_at"
_CHUNK_COLUMNS = (
    "id, document_id, document_version, ordinal, text, char_start, char_end, "
    "metadata_json, superseded"
)


def _to_document(row: sqlite3.Row) -> Document:
    return Document(
        id=row["id"],
        source_name=row["source_name"],
        content_hash=row["content_hash"],
        version=row["version"],
        status=row["status"],
        metadata=json.loads(row["metadata_json"]),
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def _to_chunk(row: sqlite3.Row) -> Chunk:
    return Chunk(
        id=row["id"],
        document_id=row["document_id"],
        document_version=row["document_version"],
        ordinal=row["ordinal"],
        text=row["text"],
        char_start=row["char_start"],
        char_end=row["char_end"],
        metadata=json.loads(row["metadata_json"]),
        superseded=bool(row["superseded"]),
    )


class DocumentRepo:
    """Reads and writes ``documents`` and ``chunks``."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    # --- documents -----------------------------------------------------------------------
    def insert(self, document: Document) -> None:
        self._conn.execute(
            f"INSERT INTO documents ({_DOC_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                document.id,
                document.source_name,
                document.content_hash,
                document.version,
                document.status,
                json.dumps(document.metadata),
                utc_text(document.created_at),
            ),
        )

    def get(self, document_id: str) -> Document | None:
        row = self._conn.execute(
            f"SELECT {_DOC_COLUMNS} FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        return _to_document(row) if row else None

    def latest_for_source(self, source_name: str) -> Document | None:
        """The highest version for this source, whatever its status."""
        row = self._conn.execute(
            f"SELECT {_DOC_COLUMNS} FROM documents WHERE source_name = ?"
            " ORDER BY version DESC LIMIT 1",
            (source_name,),
        ).fetchone()
        return _to_document(row) if row else None

    def active_for_source(self, source_name: str) -> Document | None:
        """The active version of this source, which is not always the highest-numbered one: a
        failed ingest leaves a newer ``failed`` row sitting above a still-active older version."""
        row = self._conn.execute(
            f"SELECT {_DOC_COLUMNS} FROM documents WHERE source_name = ? AND status = 'active'"
            " ORDER BY version DESC LIMIT 1",
            (source_name,),
        ).fetchone()
        return _to_document(row) if row else None

    def list(
        self, *, status: DocumentStatus | None, limit: int, offset: int
    ) -> tuple[list[Document], int]:
        """One page of documents plus the total matching the filter (not the page length)."""
        where, params = ("WHERE status = ?", (status,)) if status else ("", ())
        total = self._conn.execute(
            f"SELECT COUNT(*) AS n FROM documents {where}", params
        ).fetchone()["n"]
        rows = self._conn.execute(
            f"SELECT {_DOC_COLUMNS} FROM documents {where}"
            " ORDER BY created_at DESC, source_name ASC, version DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()
        return [_to_document(r) for r in rows], int(total)

    def supersede(self, document_id: str) -> None:
        """Retire an *active* version and its chunks. A failed version keeps its record."""
        retired = self._conn.execute(
            "UPDATE documents SET status = 'superseded' WHERE id = ? AND status = 'active'",
            (document_id,),
        )
        if retired.rowcount:
            self._conn.execute(
                "UPDATE chunks SET superseded = 1 WHERE document_id = ?", (document_id,)
            )

    # --- chunks --------------------------------------------------------------------------
    def insert_chunks(self, chunks: builtins.list[Chunk]) -> None:
        """One executemany: a 5 MB document is thousands of rows, per-row inserts are far slower."""
        if not chunks:
            return
        self._conn.executemany(
            f"INSERT INTO chunks ({_CHUNK_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    c.id,
                    c.document_id,
                    c.document_version,
                    c.ordinal,
                    c.text,
                    c.char_start,
                    c.char_end,
                    json.dumps(c.metadata),
                    int(c.superseded),
                )
                for c in chunks
            ],
        )

    def chunks_for_document(self, document_id: str) -> builtins.list[Chunk]:
        rows = self._conn.execute(
            f"SELECT {_CHUNK_COLUMNS} FROM chunks WHERE document_id = ? ORDER BY ordinal",
            (document_id,),
        ).fetchall()
        return [_to_chunk(r) for r in rows]

    def chunk_count(self, document_id: str) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM chunks WHERE document_id = ?", (document_id,)
        ).fetchone()
        return int(row["n"])
