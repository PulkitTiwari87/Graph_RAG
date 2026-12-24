# M1 design: domain model, SQLite store, ingestion, documents API

Status: **Design** (for backend-lead to implement). Parent docs: `GRAPHRAG_ARCHITECTURE.md` §3-4-5-8,
`TECHNICAL_DECISIONS.md` D1/D10, `IMPLEMENTATION_PLAN.md` M1. This note only adds what M1 needs; it
does not restate or re-decide anything already settled there.

## 1. New package layout for M1

```text
src/graphrag/
  domain/models.py            Document, Chunk, Job (Pydantic)
  storage/
    db.py                     connect(), migrate(), MIGRATIONS
    documents.py              DocumentRepo (sqlite3, raw SQL)
    jobs.py                   JobRepo
  ingestion/
    errors.py                 IngestionError and subclasses
    loaders.py                 Loader protocol + load_file() dispatch (txt/md/csv/json/docx/pdf)
    cleaning.py                 clean_text()
    chunking.py                  chunk_text() sentence-aware splitter
    pipeline.py                   run_ingest() orchestrator (hash, version, load, clean, chunk, persist)
  api/
    routes_documents.py        the 4 endpoints
    schemas.py                  DocumentOut, JobOut, DocumentListOut
```

`storage/` is new versus the architecture sketch: `graph/store.py` (M3) is for entities/relationships,
`ingestion/` is transform logic, not persistence. Document/chunk/job persistence needs its own home;
`storage/` is the smallest coherent place for it and is where the M1 migration lives.

## 2. Domain model (`domain/models.py`)

```python
DocumentStatus = Literal["active", "superseded", "failed"]
JobStatus = Literal["queued", "running", "done", "failed"]
JobKind = Literal["ingest"]  # plain str column in DB; enum grows later without a migration

class Document(BaseModel):
    id: str                      # str(uuid4())
    source_name: str
    content_hash: str            # sha256 hex of the raw file bytes
    version: int                 # 1, 2, ... per source_name
    status: DocumentStatus
    metadata: dict[str, Any] = {}
    created_at: datetime

class Chunk(BaseModel):
    id: str
    document_id: str             # FK -> the specific version's Document.id
    document_version: int        # denormalised, matches architecture table
    ordinal: int
    text: str
    char_start: int
    char_end: int
    metadata: dict[str, Any] = {}
    superseded: bool = False

class Job(BaseModel):
    id: str
    kind: JobKind
    status: JobStatus
    progress: float = 0.0        # 0.0 or 1.0 in M1; no per-chunk progress yet (YAGNI)
    document_id: str | None = None
    error: str | None = None
    created_at: datetime
    finished_at: datetime | None = None
```

## 3. SQLite schema (migration 0001)

One connection helper, WAL + foreign keys, tracked in `schema_migrations`.

```sql
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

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
```

`storage/db.py` contract:
- `connect(db_path: Path) -> sqlite3.Connection`: creates parent dir, opens with
  `row_factory = sqlite3.Row`, sets `PRAGMA journal_mode=WAL` and `PRAGMA foreign_keys=ON`.
- `migrate(conn) -> None`: ensures `schema_migrations`, applies any `(version, sql)` in `MIGRATIONS`
  not yet recorded, in order, each in its own transaction.
- Call `migrate()` once at app startup (and in the test fixture) — never on every request.
- One connection per request/job call (open, use, close) is fine at M1's scale; no pooling needed.

## 4. Ingestion pipeline contract

### Loaders (`ingestion/loaders.py`)
```python
class LoadedDocument(BaseModel):
    text: str
    metadata: dict[str, Any] = {}

class Loader(Protocol):
    def load(self, path: Path) -> LoadedDocument: ...

def load_file(path: Path) -> LoadedDocument:
    """Dispatch by suffix. Raises UnsupportedFileTypeError for an unknown suffix."""
```
Dispatch table: `.txt`/`.text`, `.md`/`.markdown` -> read UTF-8 as-is (no markdown parsing in M1).
`.csv` -> stdlib `csv`, one line per row (`"col: val | col: val"`), header-driven.
`.json` -> stdlib `json.loads` then `json.dumps(..., indent=2)` (preserves structure for later
extraction); `JSONDecodeError` -> `MalformedDocumentError`.
`.docx` -> `python-docx`, paragraphs joined by `"\n\n"`.
`.pdf` -> `pypdf`, pages' `extract_text() or ""` joined by `"\n\n"`.
docx/pdf exceptions and `ImportError` (extra not installed) are caught and re-raised as
`MalformedDocumentError` / `UnsupportedFileTypeError` — callers never see library-specific exceptions.
A PDF with no extractable text (scanned, no OCR in M1) ends up empty and is handled by the pipeline's
empty-content check below, not specially here.

### Cleaning (`ingestion/cleaning.py`)
`clean_text(text: str) -> str`: normalise line endings, strip control chars (keep `\n`/`\t`), strip
trailing spaces and tabs from lines, collapse runs of 3+ newlines (2+ blank lines) to one blank line,
strip leading/trailing whitespace. No language-specific logic.

### Chunker (`ingestion/chunking.py`)
```python
class ChunkSpan(BaseModel):
    text: str
    char_start: int
    char_end: int

def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[ChunkSpan]:
```
Rules: split into sentences with offsets first (regex on `.!?` followed by whitespace/EOF; a lone
abbreviation false-split is acceptable at M1). **A bare run of newlines also ends a sentence**: CSV
rows, JSON and markdown carry no terminal punctuation, so without that rule they collapse into one
enormous "sentence" and get hard-split with no overlap — the newline boundary is what keeps the
packing and overlap rules below meaningful for six of the seven supported formats. Greedily pack whole sentences into a chunk until adding
the next sentence would exceed `chunk_size`; close the chunk. Start the next chunk by walking backward
from the close point and re-including trailing sentences until their combined length is >= `chunk_overlap`
(never splitting a sentence to build the overlap). A single sentence longer than `chunk_size` is hard-split
at the character boundary (its own chunk(s), no overlap inside it) — this is the only case a chunk splits
inside a sentence. `char_start`/`char_end` are offsets into the *cleaned* text. Empty text -> `[]`.

### Errors (`ingestion/errors.py`)
`IngestionError` (base), `UnsupportedFileTypeError`, `FileTooLargeError`, `MalformedDocumentError`,
`EmptyDocumentError`. These are the only exceptions `pipeline.py` raises; the API layer maps them to
HTTP, business logic never raises `HTTPException` itself (keeps transport separate from domain, per
CLAUDE.md §14).

### Pipeline (`ingestion/pipeline.py`)
```python
def run_ingest(conn, settings, *, source_name: str, raw_bytes: bytes) -> IngestResult:
    """IngestResult: document: Document, job: Job, created_new_version: bool"""
```
Transactions: the `running` job row is committed on its own; loading, cleaning and chunking run
outside any transaction (an open write transaction blocks every other writer); the outcome is written
in one short `BEGIN IMMEDIATE` transaction that reads the latest version again, so step 3 is
checked before parsing and once more under the write lock. An unexpected error marks the job
`failed`, and startup marks `ingest` jobs a crash left `running` as `failed` (assumes one API process
per database). Migration 0002 adds a unique index on (`source_name`, `version`).

`source_name` is the file's path relative to `data_dir`, with `/` separators: `notes.txt`,
`team-a/report.txt`, `uploads/report.txt`.

Steps:
1. `content_hash = sha256(raw_bytes).hexdigest()`.
2. Create a `jobs` row (`status="running"`, `kind="ingest"`) — M1 runs the job synchronously inside
   the request (see §6); no real background worker yet.
3. Look up the most recent `documents` row for `source_name` (any status, `ORDER BY version DESC
   LIMIT 1`).
   - If it exists and its `content_hash` matches: **the content is not reprocessed**, and no new
     document row, version or chunk change is written either way. What is *returned* depends on how
     that stored version ended:
     - `active` or `superseded`: mark the job `done`, `document_id` = that row's id, return the
       existing document unchanged.
     - `failed`: the same bytes failed before and would fail again, so the recorded failure is
       **replayed** — mark the new job `failed` with the stored `error`, then re-raise it as the
       class recorded in `metadata["error_type"]` (`RECORDED_ERRORS` in `pipeline.py`), pointing at
       the existing `document_id`. The caller gets the same 4xx the first attempt got; a `done` here
       would claim a document ingested when it never did. Re-submitting an identical malformed file
       therefore still causes no version churn, which is what the no-op was for.
   - Otherwise: `version = (previous.version + 1) if previous else 1`. If a previous *active* version
     exists, `UPDATE documents SET status='superseded'` for it and `UPDATE chunks SET superseded=1`
     for its chunks.
4. `load_file()` -> `clean_text()`. `UnsupportedFileTypeError`/`FileTooLargeError` propagate *before*
   any row is written (pure request validation, see §5). A loader that is not installed (`.docx`/`.pdf`
without the `docs` extra) is found later: only the job is marked `failed`, with no `documents` row,
because a stored failure would be replayed after the reader is installed. `MalformedDocumentError` from the loader, or
   empty cleaned text (`EmptyDocumentError`), is caught here: insert the `documents` row with
   `status="failed"`, mark the job `failed` with `error=str(exc)`, commit, and return — this is the
   "failed job, not a crash" path.
5. On success: `chunk_text()`, insert the `documents` row (`status="active"`) and all `chunks` rows in
   the same transaction, mark the job `done`, `progress=1.0`, `finished_at=now`.

## 5. API (`api/routes_documents.py`, `api/schemas.py`)

Reuses the app's existing error shape and exception-handler pattern in `api/app.py`. One new
handler maps `IngestionError` subclasses to a `code`:

| Exception | HTTP | code |
| --- | --- | --- |
| `UnsupportedFileTypeError` | 415 | `unsupported_file_type` |
| `FileTooLargeError` | 413 | `file_too_large` |
| `MalformedDocumentError` | 422 | `malformed_document` |
| `EmptyDocumentError` | 422 | `empty_document` |

Request-level checks (extension against the dispatch table, size against `settings.max_upload_mb`,
filename present) happen *before* `run_ingest` and reject with no job/document row created — these are
plain client-input errors. Anything caught *inside* the pipeline (post-dispatch) still produces a
`documents`/`jobs` row (status `failed`) as well as the 4xx, per IMPLEMENTATION_PLAN's validation line.

### `POST /documents/upload`
Multipart, field `file`. Validate size and extension synchronously (413/415, no rows written).
Sanitize filename to `Path(filename).name` (422 if empty). Save raw bytes to
`data_dir/uploads/<sanitized_name>` (overwritten on re-upload — the DB rows, not this file, are the
durable record). Call `run_ingest` with `source_name` `uploads/<name>`. Response `200`:
```json
{"document": DocumentOut, "job": JobOut}
```
A pipeline-level failure (step 4 above) still returns the mapped 4xx with the same body shape (document
status `"failed"`, job status `"failed"` with `error`), not a 500.

### `POST /documents/ingest`
JSON body `{"source_path": "relative/path/inside/data_dir"}`. Resolve against `settings.data_dir` and
reject (400) if the resolved path is not `is_relative_to(data_dir)` or contains no file (404). Same
pipeline call and response shape as upload. This is the path for files dropped directly into the data
dir, or re-running ingest without re-uploading.

### `GET /documents`
Query params: `status` (`active` default; `all` to include every version), `limit` (default 50, max
200), `offset`. Response:
```json
{"documents": [DocumentOut, ...], "total": N}
```

### `GET /documents/{id}`
404 (standard error shape) if no row. Response:
```json
{"document": DocumentOut, "chunks": [ChunkOut, ...], "job": JobOut | null}
```
`job` is the most recent job referencing this document id; `chunks` is the full ordered list (no
pagination at M1 scale — later milestones can add it if corpora grow).

`DocumentOut`: `id, source_name, content_hash, version, status, metadata, created_at, chunk_count`.
`ChunkOut`: `id, ordinal, text, char_start, char_end, superseded`. `JobOut`: `id, kind, status,
progress, document_id, error, created_at, finished_at`.

## 6. "Simple in-process worker" decision

M1 runs the ingest job **synchronously inside the request** that creates it (upload or ingest call).
The `jobs` row still exists and transitions `running -> done|failed` so the schema, the job-history
story, and the API contract (`job` in every response) are already correct for when a later milestone
moves execution to a real background consumer (a thread or process pulling `status='queued'` rows) —
that change would not touch this schema or these endpoints. Rejected for M1: FastAPI `BackgroundTasks`
(doesn't guarantee the job finishes before the response is sent in production, which breaks "upload
returns the document id"); a thread pool (unneeded complexity before anything is actually async).

## 7. Test strategy (maps directly to IMPLEMENTATION_PLAN's M1 Validate list)

Unit: `chunking` (offsets contiguous/correct, overlap length, long-sentence hard split, empty text);
`cleaning`; `loaders` (one happy-path test per format: txt, md, csv, json, docx, pdf; one malformed
test per format that can be malformed: bad json, corrupt docx/pdf); `pipeline` (no-op on identical
re-ingest, version 2 + supersede on changed content, failed job on malformed/empty content, no row
written on unsupported extension).
Integration (FastAPI `TestClient`): all 4 endpoints happy path; upload rejects oversize (413) and
unsupported extension (415) with no document/job created; malformed accepted-extension file yields
422 + a `failed` document/job; `GET /documents` and `/{id}` shapes and 404; a generated ~5 MB `.txt`
ingest timed under 10 s in the test itself (`time.perf_counter`, assert `< 10`).

## 8. Dependencies

The `.[docs]` extra (`pypdf`, `python-docx`), plus `python-multipart` as a core dependency because
the app cannot start without it. No other new dependency; stdlib `sqlite3`, `csv`, `json`, `re`,
`hashlib` cover everything else.
