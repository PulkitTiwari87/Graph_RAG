# GraphRAG handover

Written 2026-12-23 by the reviewer (Lens), for someone picking this up cold.
Outstanding items below come from the reviewer's findings ledger, unsoftened.

## Gate, as of writing

```
cd "D:/Claude Code/GraphRAG" && .venv/Scripts/python.exe -m pytest -q 2>&1 | tail -15
cd "D:/Claude Code/GraphRAG" && .venv/Scripts/python.exe -m ruff check .
```

**127 passed, ruff clean.** Both run by the reviewer, not quoted from an implementer.

## 1. Done

**M0 — skeleton.** Typed config from env/`.env` with secrets hidden, logging with request ids,
FastAPI factory, `/api/health`, one uniform error shape.

**M1 — domain model, SQLite store, ingestion.** All of it is on disk and tested:

- `domain/models.py` — `Document`, `Chunk`, `Job` (Pydantic).
- `storage/` — schema in a `schema_migrations`-tracked migration; `connect()` sets
  `journal_mode=WAL` and `foreign_keys=ON` **per connection** (the FK pragma is per-connection, not
  persistent — that is why it lives in `connect()`); `migrate()` runs once at app startup, wrapped so
  an unreachable database still lets `/api/health` report degraded instead of killing the factory.
  `DocumentRepo`/`JobRepo` are raw parameterised SQL and never commit — the caller owns the
  transaction, so a document row and its chunks land together or not at all.
- `ingestion/` — loaders for `.txt`, `.text`, `.md`, `.markdown`, `.csv`, `.json`, `.docx`, `.pdf`
  (the last two need the `.[docs]` extra; without it they raise `UnsupportedFileTypeError` rather
  than crashing); `clean_text()`; a sentence-aware chunker with character offsets and overlap;
  `run_ingest()` doing content-hash versioning.
- Versioning: identical bytes are never reprocessed. A changed file creates version 2 and supersedes
  the previous active version and its chunks. A malformed or empty file is *recorded* (a `failed`
  document row and a `failed` job carrying the reason) and the `IngestionError` is re-raised, so the
  caller gets a 4xx **and** the rows exist — never a crash, and never a 200 implying success.
- API: `POST /api/documents/upload`, `POST /api/documents/ingest`, `GET /api/documents`,
  `GET /api/documents/{id}`. Everything sits under `/api` per `GRAPHRAG_ARCHITECTURE.md` §8.
- Jobs table with a synchronous in-process worker: the job runs inside the request but still
  transitions `running -> done|failed`, so moving execution to a real background consumer later
  changes neither the schema nor the endpoints.

All 8 of M1's validation criteria in `IMPLEMENTATION_PLAN.md` were verified by Probe, which did not
write the code. One caveat on that — see D2 below.

## 2. Not done, or consciously accepted

Eleven items are open. None blocks an M1 criterion.

**Update 2026-12-24:** C1-3 to C1-7, C2-2, C2-5 and C2-6 below are fixed; C2-4 is documented and pinned by
a test (behaviour unchanged); D2 passed 10 full-suite runs. The `supersede()` guard and the overlap note
are still open.

**Carried as an M3 prerequisite**

`DocumentRepo.supersede()` has **no status guard of its own** — called directly on a `failed`
document it flips it to `superseded` and destroys the failure record (verified by hand). It is safe
*today* only because its single caller selects through `active_for_source()`
(`storage/documents.py`, `WHERE status='active'`). **M3's incremental updates will call supersede
from new places**, so narrow the SQL to `WHERE id = ? AND status = 'active'` before that work
starts, or re-prove the guard at every new call site.

**Must be documented before M4**

The chunker's "overlap is always >= `chunk_overlap`" invariant is **false for a chunk holding a
single sentence**: at `chunk_size=100`/`chunk_overlap=95` the measured overlap is `-1`, i.e. a
1-character gap. The *code is correct* — honouring the overlap there would require splitting a
sentence or making no forward progress — but `test_overlap_reaches_the_requested_length` passes only
because its parameters avoid the case. Document the degradation and pin it with a test, so M4
retrieval does not meet it as a surprise on dense single-sentence documents.

**Open minor items**

| id | where | item |
| --- | --- | --- |
| C1-3 | `storage/db.py` | The schema's CHECK constraints, `ON DELETE CASCADE` and `ON DELETE SET NULL` are unproven by the suite. CASCADE was verified by hand; SET NULL never. Nothing would catch their loss. |
| C1-4 | `storage/db.py` | `migrate()` trusts `MIGRATIONS` to be *declared* in version order. Use `sorted(MIGRATIONS)` — one line. |
| C1-5 | `storage/db.py` | Crash-safety of apply-DDL-then-record depends on every migration statement being `IF NOT EXISTS`. That invariant lives only in the module docstring; the first `ALTER TABLE ADD COLUMN` breaks it silently. State it next to `MIGRATIONS`. |
| C1-6 | `documents.py`, `jobs.py` | `created_at` is stored as `isoformat()` text and sorted lexically. Correct while every writer passes `datetime.now(UTC)`, wrong the moment a naive or non-UTC datetime is stored — and the model accepts both. Normalise on write. |
| C1-7 | `jobs.py` | `latest_for_document` has no deterministic tiebreak; two jobs in the same microsecond return an arbitrary row. Add `, id DESC`. |
| C2-2 | `ingestion/loaders.py` | `load_file()` on a missing path raises `FileNotFoundError`, not an `IngestionError`, contradicting `errors.py`'s stated contract. Unreachable today (the ingest endpoint 404s first), but the contract is wrong. |
| C2-4 | `ingestion/chunking.py` | With `chunk_overlap=0` the document is **not** fully covered — inter-sentence whitespace between chunks belongs to no chunk (verified). The coverage test uses overlap=50 so never exercises it. Latent: the production default is 150. |
| C2-5 | `ingestion/loaders.py` | CSV fields beyond the header are silently dropped (`Ada,London,EXTRA_DATA` under header `name,city` loses `EXTRA_DATA`). Matches the design's "header-driven", but silent data loss in ingestion deserves a logged warning. `metadata["rows"]` also counts rows that produced no line. |
| C2-6 | loaders / cleaning | Two undocumented deviations remain: the `.text` suffix is not in the design's dispatch table, and `docs/M1-design.md` §4 still says "collapse 3+ blank lines to 1" where the code collapses 3+ *newlines* (= 2+ blank lines). Both affect offsets. |
| D2 | `tests/test_documents_api.py` | The 5 MB / 10 s criterion **is** asserted (`assert elapsed < 10`). But the reviewer watched that test fail on three consecutive full-suite runs and then pass; the tree was being edited at the time, so the cause is unattributed. One green run is thin evidence for a timing criterion — **re-run it several times before trusting it**, and expect it to be the first thing to break in CI. |

**Already fixed during M1**, recorded so nobody re-reports them: the startup migration gap; the
UTF-8 BOM (now `utf-8-sig` — a BOM'd CSV, which is what Excel exports by default, was storing its
first column as `'\ufeffname'`); the missing `/api` prefix on the documents router.

## 3. Environment facts that will otherwise cost you an hour

- Python 3.12, `src/` layout, package `graphrag`. Always use the project venv:
  `.venv/Scripts/python.exe`.
- **The venv has no `pip`** (`No module named pip`). To check whether a package is installed, list
  `.venv/Lib/site-packages`; `pip show` will not work.
- `httpx2 2.18.1` **is** genuinely installed alongside `httpx 0.29.0`. The `httpx2>=2` line in
  `pyproject.toml`'s dev extra was queried as a possible typo and that concern was **withdrawn** —
  it is not a defect, do not "fix" it.
- Installed extras: `.[docs]` (`pypdf`, `python-docx`). `python-multipart` is now a core dependency.

## 4. Next step — M2: LLM layer and extraction

**Update 2026-12-24:** M2 is now built (`docs/M2-design.md`). Still open: a real-model baseline, token
and cost capture, and review by someone other than the author. The text below is the brief as it was.

Per `IMPLEMENTATION_PLAN.md`: an `LLMClient` Protocol, an Anthropic client, an Ollama client, the
extraction schema, versioned prompts, and an extractor that isolates per-chunk failures. The test
fake belongs in `tests/` and **never** on the production path.

Read this before planning M2's acceptance:

- **No paid API call and no `torch`/`sentence-transformers` install are permitted.** Write the
  Anthropic client; do not call it.
- So M2's criterion *"entity and relation P/R/F1 computed on the gold mini-corpus and recorded as the
  baseline"* will be **UNVERIFIED, not failed**, unless a local Ollama is available. Record it that
  way. Do not substitute a fake provider's output for a real measurement and call the criterion met —
  a fake proves the plumbing, not the extraction quality.
- **M4 embeddings hit the same wall** (`sentence-transformers` pulls multi-GB torch), so plan for
  either Ollama embeddings or an explicitly unverified criterion there too.
- Keep a running list of what stays unverified because of these limits; it belongs in every
  milestone report.

## 5. House rules that are not optional

- **No git writes, ever** — no `commit`, `add`, `reset`, `restore`, `checkout`, `clean`, `stash`.
  The owner commits personally. There are **zero commits in this repo**, so a wrong git write is
  unrecoverable.
- No new dependency without a concrete reason. No secrets in code or logs.
- **Never weaken a test to make it pass.** A milestone is done only when its criteria pass *and* are
  verified by someone who did not write the code.
- Report honestly: say what failed, what was skipped, what is unverified. Never call something done
  because it compiles.
