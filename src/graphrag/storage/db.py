"""SQLite connection helper and the migration runner.

One connection per request or job call (open, use, close) is enough at M1's scale, so there is no
pooling here. ``migrate()`` runs once at application startup, never per request.

Transaction note: SQLite's ``executescript`` issues an implicit COMMIT before it runs, so a
migration's DDL cannot share a transaction with the ``schema_migrations`` row recording it. The row
is written and committed immediately afterwards instead. Every statement in a migration is written
``IF NOT EXISTS``, so a crash between the two leaves the next startup free to re-apply it safely.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

MIGRATION_0001 = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    version INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active','superseded','failed')),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source_name, version DESC);
CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    document_version INTEGER NOT NULL,
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    superseded INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id, superseded);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued','running','done','failed')),
    progress REAL NOT NULL DEFAULT 0.0,
    document_id TEXT REFERENCES documents(id) ON DELETE SET NULL,
    error TEXT,
    created_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
"""

# One row per version of a source. Ingest reads the latest version under a write lock; this is the
# backstop should a later writer forget to.
MIGRATION_0002 = """
CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_source_version ON documents(source_name, version);
"""

# Extraction: one state row per chunk, so a chunk with no entities is not mistaken for an
# unprocessed one, and the candidates the model reported for it.
MIGRATION_0003 = """
CREATE TABLE IF NOT EXISTS chunk_extractions (
    chunk_id TEXT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('done','failed')),
    error TEXT,
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_extractions_content ON chunk_extractions(content_hash);

CREATE TABLE IF NOT EXISTS entity_candidates (
    chunk_id TEXT NOT NULL REFERENCES chunk_extractions(chunk_id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    type TEXT NOT NULL,
    description TEXT NOT NULL,
    confidence REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_entity_candidates_chunk ON entity_candidates(chunk_id);

CREATE TABLE IF NOT EXISTS relationship_candidates (
    chunk_id TEXT NOT NULL REFERENCES chunk_extractions(chunk_id) ON DELETE CASCADE,
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    type TEXT NOT NULL,
    description TEXT NOT NULL,
    supporting_text TEXT NOT NULL,
    confidence REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_relationship_candidates_chunk ON relationship_candidates(chunk_id);
"""

# The knowledge graph (rebuilt from the candidates of active chunks), what a person decided about
# merges, community summaries (kept across rebuilds) and query traces.
MIGRATION_0004 = """
CREATE TABLE IF NOT EXISTS entities (
    id TEXT PRIMARY KEY,
    canonical_name TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    type TEXT NOT NULL,
    description TEXT NOT NULL,
    confidence REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(normalized_name);

CREATE TABLE IF NOT EXISTS entity_aliases (
    entity_id TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    alias TEXT NOT NULL,
    normalized_alias TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_aliases_entity ON entity_aliases(entity_id);
CREATE INDEX IF NOT EXISTS idx_aliases_name ON entity_aliases(normalized_alias);

CREATE TABLE IF NOT EXISTS entity_mentions (
    entity_id TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    document_id TEXT NOT NULL,
    surface TEXT NOT NULL,
    confidence REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mentions_entity ON entity_mentions(entity_id);
CREATE INDEX IF NOT EXISTS idx_mentions_chunk ON entity_mentions(chunk_id);

CREATE TABLE IF NOT EXISTS relationships (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    target_id TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    type TEXT NOT NULL,
    description TEXT NOT NULL,
    weight REAL NOT NULL,
    confidence REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_relationships_source ON relationships(source_id);
CREATE INDEX IF NOT EXISTS idx_relationships_target ON relationships(target_id);

CREATE TABLE IF NOT EXISTS relationship_evidence (
    relationship_id TEXT NOT NULL REFERENCES relationships(id) ON DELETE CASCADE,
    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    document_id TEXT NOT NULL,
    supporting_text TEXT NOT NULL,
    confidence REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_evidence_relationship ON relationship_evidence(relationship_id);
CREATE INDEX IF NOT EXISTS idx_evidence_chunk ON relationship_evidence(chunk_id);

CREATE TABLE IF NOT EXISTS merge_log (
    kept_name TEXT NOT NULL,
    merged_name TEXT NOT NULL,
    reason TEXT NOT NULL,
    score REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS merge_overrides (
    name_a TEXT NOT NULL,
    name_b TEXT NOT NULL,
    merge INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (name_a, name_b)
);

CREATE TABLE IF NOT EXISTS communities (
    id TEXT PRIMARY KEY,
    level INTEGER NOT NULL,
    parent_id TEXT,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    size INTEGER NOT NULL,
    summary_status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS community_members (
    community_id TEXT NOT NULL REFERENCES communities(id) ON DELETE CASCADE,
    entity_id TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_members_community ON community_members(community_id);
CREATE INDEX IF NOT EXISTS idx_members_entity ON community_members(entity_id);

CREATE TABLE IF NOT EXISTS community_summaries (
    community_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    summary TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS query_traces (
    id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    strategy TEXT NOT NULL,
    plan_json TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    answer_json TEXT,
    timings_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

# Every statement in a migration must be safe to run twice (IF NOT EXISTS): a crash between applying
# one and recording it re-runs it at the next start. ALTER TABLE ADD COLUMN has no such form, so the
# first migration that needs it must also change how migrate() records versions.
MIGRATIONS: tuple[tuple[int, str], ...] = (
    (1, MIGRATION_0001),
    (2, MIGRATION_0002),
    (3, MIGRATION_0003),
    (4, MIGRATION_0004),
)


def utc_text(value: datetime) -> str:
    """A timestamp as stored: ISO 8601 in UTC, so text order is time order. Naive means UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC).isoformat()
    return value.astimezone(UTC).isoformat()


def connect(db_path: Path) -> sqlite3.Connection:
    """Open the database, creating its folder if needed. Caller closes it."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    # WAL lets a reader run while a writer commits; foreign keys are off by default in SQLite.
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def migrate(conn: sqlite3.Connection) -> None:
    """Apply every migration not yet recorded, in version order. Safe to call repeatedly."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        " version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
    )
    conn.commit()
    applied = {row["version"] for row in conn.execute("SELECT version FROM schema_migrations")}
    for version, sql in sorted(MIGRATIONS):
        if version in applied:
            continue
        conn.executescript(sql)
        conn.execute(
            "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (version, datetime.now(UTC).isoformat()),
        )
        conn.commit()
