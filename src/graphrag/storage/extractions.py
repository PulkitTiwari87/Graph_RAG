"""Per-chunk extraction state and candidates. The caller owns the transaction."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

from graphrag.extraction.schema import EntityCandidate, Extraction, RelationshipCandidate

_ENTITY_COLUMNS = "name, type, description, confidence"
_RELATION_COLUMNS = "source, target, type, description, supporting_text, confidence"


class ExtractionRepo:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def done_chunk_ids(self, document_id: str, *, model: str, prompt_version: str) -> set[str]:
        rows = self._conn.execute(
            "SELECT e.chunk_id FROM chunk_extractions e JOIN chunks c ON c.id = e.chunk_id"
            " WHERE c.document_id = ? AND e.status = 'done' AND e.model = ?"
            " AND e.prompt_version = ?",
            (document_id, model, prompt_version),
        )
        return {row["chunk_id"] for row in rows}

    def get(self, chunk_id: str) -> Extraction:
        entities = self._conn.execute(
            f"SELECT {_ENTITY_COLUMNS} FROM entity_candidates WHERE chunk_id = ? ORDER BY rowid",
            (chunk_id,),
        )
        relationships = self._conn.execute(
            f"SELECT {_RELATION_COLUMNS} FROM relationship_candidates"
            " WHERE chunk_id = ? ORDER BY rowid",
            (chunk_id,),
        )
        return Extraction(
            entities=[EntityCandidate(**dict(r)) for r in entities],
            relationships=[RelationshipCandidate(**dict(r)) for r in relationships],
        )

    def find_by_content(
        self, content_hash: str, *, model: str, prompt_version: str
    ) -> Extraction | None:
        row = self._conn.execute(
            "SELECT chunk_id FROM chunk_extractions WHERE content_hash = ? AND status = 'done'"
            " AND model = ? AND prompt_version = ? LIMIT 1",
            (content_hash, model, prompt_version),
        ).fetchone()
        return self.get(row["chunk_id"]) if row else None

    def save(
        self,
        chunk_id: str,
        *,
        content_hash: str,
        model: str,
        prompt_version: str,
        result: Extraction | None,
        error: str | None = None,
    ) -> None:
        """Replace whatever this chunk had. ``result=None`` records a failure."""
        # Candidates go with their state row (ON DELETE CASCADE).
        self._conn.execute("DELETE FROM chunk_extractions WHERE chunk_id = ?", (chunk_id,))
        self._conn.execute(
            "INSERT INTO chunk_extractions"
            " (chunk_id, content_hash, status, error, model, prompt_version, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                chunk_id,
                content_hash,
                "failed" if result is None else "done",
                error,
                model,
                prompt_version,
                datetime.now(UTC).isoformat(),
            ),
        )
        if result is None:
            return
        self._conn.executemany(
            f"INSERT INTO entity_candidates (chunk_id, {_ENTITY_COLUMNS}) VALUES (?, ?, ?, ?, ?)",
            [(chunk_id, e.name, e.type, e.description, e.confidence) for e in result.entities],
        )
        self._conn.executemany(
            f"INSERT INTO relationship_candidates (chunk_id, {_RELATION_COLUMNS})"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (chunk_id, r.source, r.target, r.type, r.description, r.supporting_text,
                 r.confidence)
                for r in result.relationships
            ],
        )
