# Implementation plan

Design: `GRAPHRAG_ARCHITECTURE.md`. Choices: `TECHNICAL_DECISIONS.md`.
Every milestone ends with: tests passing (`.venv/Scripts/python.exe -m pytest`), lint clean (`-m ruff check .`),
this file's status line updated, and a short report to the human. **The team stops after each milestone and waits for
the human to say go**, unless the human has said otherwise.

## How the work is organised (Hivedesk)

| Role | Does |
| --- | --- |
| Orion (orchestrator) | Reads this plan, dispatches the current milestone, tracks tasks, reports to the human |
| Tech Lead | Detailed design of the milestone (interfaces, schema changes) before code; keeps modules coherent |
| Backend Lead | Implements; tests alongside the code |
| Code Reviewer | Reviews every change against the milestone's criteria and the rules in `CLAUDE.md` |
| QA Tester | Writes and runs the milestone's validation (edge cases, integration, API), reports pass/fail per criterion |
| Frontend Lead (M8 only) | The Cytoscape page |

Cross-cutting rules: tests alongside code; no mock in production code; no secret in code; no new dependency without a reason;
no paid API call or heavy install without the human's OK; each agent writes a short lesson in its `lessons/` folder when a
milestone finishes (so later sessions start faster).

## Milestones

| # | Milestone | Status |
| --- | --- | --- |
| M0 | Project skeleton | **Done** (21 tests) |
| M1 | Domain model, SQLite store, ingestion | **Done** (127 tests) — 8/8 criteria verified independently; 3 items accepted, not fixed. Defects found 2026-12-24: see M1.1 below |
| M2 | LLM layer and entity/relation extraction | **Built, baseline unverified** (2026-12-24): tested with a fake model only, not independently reviewed. See `docs/M2-design.md` |
| M3 | Entity resolution and the knowledge graph | Planned |
| M4 | Embeddings and vector retrieval | Planned (needs OK for torch) |
| M5 | Graph retrieval: entity, relationship, BFS, PPR | Planned |
| M6 | Communities and global retrieval | Planned |
| M7 | Hybrid fusion, router, answer generation, query API | Planned |
| M8 | Graph visualisation | Planned |
| M9 | Evaluation and benchmarks | Planned |
| M10 | Production hardening, Docker, docs | Planned |

### M0: skeleton (done)
Config (typed, env/.env, secrets hidden), logging with request ids, FastAPI factory, `/api/health`, uniform error shape.
Validation met: 21 tests; ruff clean; secret never appears in repr/health; NetworkX Leiden behaviour measured.

### M1: domain model, SQLite store, ingestion
- **Depends on:** M0.
- **Build:** `domain/models.py`; SQLite schema + migrations table + connection helper (WAL, foreign keys on); loaders for TXT, MD, DOCX
  (`.[docs]`), PDF (`.[docs]`), CSV, JSON, plain text; cleaning; sentence-aware chunker with offsets; document versioning by content hash;
  `POST /documents/upload`, `POST /documents/ingest`, `GET /documents`, `GET /documents/{id}`; jobs table with a simple in-process worker.
- **Output:** documents and chunks persisted with metadata and versions.
- **Validate:** each format ingests; identical re-ingest is a no-op; changed file creates version 2 and supersedes old chunks; empty and
  malformed files give a clear 4xx and a failed job, not a crash; a 5 MB text file ingests under 10 s; chunk overlap and offsets verified by test;
  upload limit enforced; API validation errors use the standard shape.
- **Status: Done.** 127 tests pass, ruff clean. All 8 validation criteria above were verified by Probe, which did not write
  the code. The endpoints are mounted under `/api` (`/api/documents...`), per GRAPHRAG_ARCHITECTURE.md §8 — the bare paths
  above are shorthand relative to that prefix.
- **Accepted, not fixed** (known and deliberate, carried forward rather than hidden):
  1. The chunker's "overlap is always >= `chunk_overlap`" invariant does not hold for single-sentence chunks — a 1-character
     gap was measured at `chunk_size=100`/`chunk_overlap=95`. The code is correct; the test only passes because its
     parameters avoid the case. Needs documenting before M4 retrieval meets it.
  2. `DocumentRepo.supersede()` has no status guard of its own. Safe today because its only caller selects with
     `active_for_source()`, but M3's incremental updates will call it from new places — treat as an M3 prerequisite.
  3. Ten minor items remain open in the reviewer's findings ledger — item 1 above is one of them.
     Plus one validation caveat: the 5 MB / 10 s criterion is asserted, but the test was seen to fail
     three consecutive runs before passing, so it should be re-run several times rather than trusted once.

### M2: LLM layer and extraction
- **Depends on:** M1. **Needs human OK:** the first call to a paid API (agree a budget; use a 3-document sample).
- **Build:** `LLMClient` Protocol; Anthropic client (structured output, refusal and `max_tokens` handling, typed exceptions); Ollama client;
  extraction schema, prompts (versioned), extractor with per-chunk isolation of failures; test fake in `tests/`.
- **Output:** per-chunk entity and relationship candidates stored with confidence and supporting text.
- **Validate:** on the gold mini-corpus (written here, first 3 documents) entity and relation P/R/F1 are computed and recorded as the
  baseline; malformed LLM output is dropped with a logged reason; an LLM outage fails the job cleanly and resumable; prompts contain no secrets.

### M3: entity resolution and the graph
- **Depends on:** M2.
- **Build:** normalisation, blocking, scoring, merge and reversible merge log; `GraphStore` Protocol and SQLite implementation; relationship
  normalisation; incremental update on re-ingest (evidence removal, orphan pruning); NetworkX projection; `GET /graph`, `/graph/entities`,
  `/graph/relationships` with provenance.
- **Output:** a persistent graph where every node and edge traces to chunks.
- **Validate:** dedup accuracy on the gold alias set; two different entities with the same name stay separate; merge then undo restores state;
  provenance query returns document + chunk + text for any edge; re-ingesting a changed document removes stale facts; a disconnected graph works.

### M4: embeddings and vector retrieval
- **Depends on:** M1 (chunks) and M3 (entities). **Needs human OK:** installing `sentence-transformers` (torch), or choose Ollama embeddings.
- **Build:** `Embedder` Protocol and implementations; `VectorStore` Protocol, numpy store, Qdrant adapter; embedding worker (batching, retries,
  content-hash cache, model mismatch guard); vector retriever.
- **Validate:** Recall@K, MRR, NDCG on the gold questions for chunk retrieval; embedding failure leaves items retryable; changing the model does not mix
  vectors; vector retrieval works with the graph tables empty (independence); batch throughput and latency recorded.

### M5: graph retrieval
- **Depends on:** M3, M4.
- **Build:** entity matching, relationship retrieval, 1-hop, BFS multi-hop with weights/decay/fan-out cap, Personalized PageRank; each callable alone.
- **Validate:** multi-hop gold questions retrieve the connected evidence chain; depth and fan-out caps hold on a hub node; no-match question returns empty,
  not noise; PPR is deterministic.

### M6: communities and global retrieval
- **Depends on:** M3, M4.
- **Build:** Leiden (`metric="modularity"`, seed), hierarchy, lazy summaries with caching, community embeddings, community retriever, `GET /graph/communities`.
- **Validate:** same seed gives the same communities; every community is connected; global gold questions retrieve a relevant community; tiny graphs skip
  communities gracefully; summary generation failure does not break retrieval.

### M7: hybrid retrieval, router, answers, query API
- **Depends on:** M4, M5, M6.
- **Build:** weighted RRF and weighted-score fusion; rules + LLM router; context builder; answerer with the cited-JSON contract; citation verifier;
  `POST /graphrag/query`, `GET /graphrag/retrieval/{id}`.
- **Validate:** simple questions use vector only (no traversal calls, asserted in tests); every returned citation resolves to a real chunk; an unanswerable
  question yields `insufficient_evidence`; inferred claims are labelled; LLM failure returns a clear 502/503 with the retrieval still available.

### M8: visualisation
- **Depends on:** M3 (M6 for community colouring). **Needs human OK** only if the Cytoscape file should be vendored.
- **Build:** the static page with search, expand, filters, provenance panel, zoom/pan.
- **Validate:** loads a 500-node graph smoothly; selecting a node shows provenance; filters work; verified in a real browser with a screenshot.

### M9: evaluation
- **Depends on:** M7.
- **Build:** the full gold corpus and questions; metrics (see architecture section 10); runners for vector RAG, graph-only, hybrid; markdown report with
  tables; `python -m graphrag.eval run`.
- **Validate:** the run is reproducible from a clean checkout (documented seeds and models); report compares the three systems on identical settings; latency and
  memory columns present. **Needs human OK** for the paid-LLM portion (state the cost first).

### M10: production readiness
- **Depends on:** M7 and M9 (so optimisation follows measurement).
- **Build:** the bottleneck fixes the benchmark justifies, rate limiting, caching, indexes, Dockerfile and compose, final docs, security pass (secrets, upload handling, path traversal).
- **Validate:** Docker image builds and passes `/api/health`; full suite green; no secret in the repo history; docs match the code.

## Status 2026-12-25 (supersedes the table above and the task list below)

**Later the same day:** Gemini was run on the 12 sample documents (`docs/eval/report-live.md`). That measures
extraction and retrieval. Answers were then checked once with Claude, blind, without a provider
(`docs/eval/review/report.md`). Answers from Gemini, or any model called through its API, are still unchecked,
and the other unverified items below stand.

M3 to M10 are built. None has been reviewed by anyone but the author, and nothing that needs a model
has run, so these criteria are **unverified**: M2 extraction accuracy, M4 semantic retrieval, M7 answer
quality and routing by model, M9 answer metrics. The Docker image builds and passes its health check
(M10); uploads of text, Word and PDF, search and a restart were tried in it with no provider. The Qdrant
adapter (M4) is built and was run in embedded mode, not against a server. A 500-node graph was checked in
the browser on four books (M8). **M5's multi-hop goal was not met:** on the sample
corpus PageRank and traversal retrieve fewer connected evidence chains than word matching.
Measured results: `docs/eval/report.md`.

## Task list (reviewed 2026-12-24)

Everything still to do, in order. The milestone definitions above stay the source for scope and validation.

### Where things stand (checked 2026-12-24)
*Superseded in part the same day: `extraction` and `eval` now exist and 191 tests pass. See the M2 status below.*
- 142 tests pass (M1's 127 plus 15 provider tests).
- **Lint fails:** 5 line-length errors (`llm/base.py:9`, `llm/ollama_client.py:3`, `llm/anthropic_client.py:162`,
  `tests/test_llm.py:67` and `:90`).
- `mypy` (configured strict, not a milestone gate): 6 errors, four of them from `DocumentRepo.list` shadowing `list`.
- Packages that exist: `domain`, `storage`, `ingestion`, `llm`, `api`. Missing: `extraction`, `resolution`, `graph`,
  `embeddings`, `vector`, `retrieval`, `generation`, `eval`, `web`.
- Not installed: `anthropic`, `sentence-transformers`, `torch`, `qdrant-client`, `rapidfuzz`, `scipy`. Ollama did not
  answer at `127.0.0.1:11434`. No LLM has been called.
- No git commits.
- Not checked: `build-log/`, any `lessons/` folders, and the Hivedesk task board (Hivedesk was not running).

### Decisions needed from the human

| # | Decision | Recommendation |
| --- | --- | --- |
| 1 | Make a first commit (agents make no git writes: `docs/HANDOVER.md` §5) | Yes, after step 1 |
| 2 | Claude models for extraction and answers | Run the M2 sample on `claude-opus-5-6` and `claude-haiku-5-5`, then pick extraction from the measured F1. Answers: `claude-opus-5-6` |
| 3 | Permit paid calls (`docs/HANDOVER.md` §4 forbids them today), with a cap | Yes, $2 for the M2 sample. Needs a Claude credential you set up, and installing `anthropic` |
| 4 | Embedding route (today: no `torch`) | Allow `sentence-transformers` (multi-GB). Ollama is not available as things stand |
| 5 | Change the order: embedder and chunk retrieval before M3 | Yes. M3 scores merges with embedding similarity (D6), but the embedder arrives in M4, which depends on M3 |
| 6 | Who builds | Step 1 and M1.1 in one Claude Code session; milestones with Hivedesk, after checking its board for half-done M2 work |

Without 3, M2's baseline criterion is **unverified** (not failed). Without 4, so is M4's.

**Rough cost**, from assumed token counts (not measured) at list prices per million input/output tokens:

| Run | Assumed tokens in / out | Opus 5.6 ($4/$20) | Sonnet 5.6 ($2/$10) | Haiku 5.5 ($0.10/$0.50) |
| --- | --- | --- | --- | --- |
| M2 sample, about 10 calls | 15k / 20k | $0.46 | $0.23 | $0.01 |
| One full M9 run on one model | 780k / 260k | $8.32 | $4.16 | $0.21 |

The M9 row assumes about 40 extraction, 90 answer and 90 judge calls. **Not included:** M3 adjudication, M6
summaries, and router and answer development in M7. Re-estimate from the real `usage` figures after the first run.
Opus 5.6 needs 30-day data retention.

### Order
Step 1 → M1.1 → M2 → M4a (embedder, chunk vectors) → M3 → M4b (entity vectors, Qdrant) → M5 → M6 → M7 → M8 → M9 → M10.
(M4a before M3 assumes decision 5. If refused, M3 scores merges on strings and aliases only until M4.)

### Step 1: clean baseline
1. Fix the 5 lint errors.
2. Rename or re-annotate around `DocumentRepo.list` so `mypy` is usable.
3. Correct stale status lines: `README.md` ("Nothing else is built yet") and `GRAPHRAG_ARCHITECTURE.md` ("only the skeleton").
4. Human: check `build-log/` holds nothing private, then commit.

Exit: tests and lint clean, one commit.

### M1.1: defects found in M1, before extraction is wired in
Write the failing test first for each. 1 to 4 were reproduced on 2026-12-24.

**Status 2026-12-24:** 1 to 6 done, not yet reviewed by anyone but the author. 167 tests pass
(`tests/test_m1_defects.py`, `tests/test_m1_review_items.py`). 6: the 5 MB test passed 10 full-suite runs,
0.41 to 0.60 s against the 10 s limit; the earlier failures stay unexplained. An uploaded file's `source_name`
is now `uploads/<name>`. Still open from the review: the `supersede()` status guard (start of M3) and the
single-sentence overlap note (before M4).
**Found in review and fixed the same day:** a `.docx` or `.pdf` rejected for a missing reader was remembered
against the file, even after the `docs` extra was installed. Now 169 tests pass.

| # | Problem | Fix |
| --- | --- | --- |
| 1 | `a/report.txt` and `b/report.txt` count as one document; the second silently retires the first | `source_name` is always the POSIX path relative to the data dir, so an upload is stored as `uploads/report.txt` (changes the value in API responses). Upload and re-ingest of that file stay one source. Also test an upload against a same-named file in the data dir root |
| 2 | An upload during a slow ingest returns 500 (`sqlite3.OperationalError: database is locked`, `pipeline.py:101`): the job insert opens a write transaction held through parsing and chunking | Commit the job row first; parse and chunk outside a transaction; write in a short `BEGIN IMMEDIATE` that re-reads the latest and active versions; unique index on (`source_name`, `version`) as migration 0002; mark `ingest` jobs left `running` by a crash as failed at startup |
| 3 | The app cannot start without `python-multipart`, which the README's `.[dev]` install does not bring | Move it to core dependencies |
| 4 | The blank `ANTHROPIC_API_KEY=` in `.env.example` counts as a configured key, and the client would send it | Treat blank as unset |
| 5 | Open review items C1-3 to C1-7, C2-2, C2-4 to C2-6 (`docs/HANDOVER.md` §2) | Fix the one-liners; C1-5 matters now, because fix 2 adds a migration |
| 6 | The 5 MB / 10 s test has failed before (D2) | Run it repeatedly; record the timing |

Exit: each fix has a test; tests and lint clean.

### M2: finish the LLM layer, then extraction
**Status 2026-12-24:** A to E built (streaming not needed at `max_tokens` 16000; `anthropic` not installed). F is open:
no real model has run. Details and limits: `docs/M2-design.md`.

**A. Repair the provider layer (no paid call needed)**
- One default model. `config.py` and D4 say `claude-opus-5`, `.env.example` says `claude-opus-5-5`; use `claude-opus-5-6`.
- Update D4's Haiku notes, written for 4.5: Haiku 5.5 thinks by default and accepts `effort`. Set low effort for
  extraction explicitly and revisit the 4096 `max_tokens` default, since thinking counts against it.
- Handle `stop_reason == "schema_enforcement_failed"` (today it is read as a normal reply).
- Add the refusal fallbacks D4 describes (not implemented; Haiku 5.5 has no server-side fallback).
- A 400 on one chunk must not be `LLMUnavailableError` (today every API status error is), or one bad chunk reads as an outage.
- Ollama: give it its own model setting (it now asks Ollama for a Claude model) and treat `done_reason: "length"` as truncation.
- Add the factory that builds a client from `llm_provider` (none exists).
- Streaming (D4) only if `max_tokens` grows large. Raise the `anthropic` version floor when installing it.

**B. Short design note, `docs/M2-design.md`**
- Migration 0003: tables for candidates and per-chunk extraction state (status, error, model, prompt version).
  Architecture §4 has neither.
- A chunk content hash, so unchanged chunks are skipped on re-ingest (the risk table promises this; impossible today).
- `ALTER TABLE` migrations need a real transaction: the runner is only safe to re-run for `IF NOT EXISTS` statements.

**C. Background worker** (M1 runs jobs inside the request; extraction is many LLM calls)
- `queued` jobs, one in-process worker, job kind `extract`, progress, resume after restart.

**D. `extraction/`:** `schema.py`, `prompts.py` (versioned), `extractor.py`. Per-chunk failure isolation; drop malformed
items with a logged reason; an outage fails the job resumably; document text is delimited and treated as data, not instructions.

**E. Gold set:** first 3 documents with labelled entities and relations, a stated matching rule, a P/R/F1 script, tests with the fake.

**F. Live baseline** (decisions 2 and 3): record F1, tokens and cost.

### M4a: embedder and chunk retrieval (decision 4)
1. Document and test the single-sentence overlap gap (accepted item 1).
2. `Embedder` and `VectorStore` Protocols, sentence-transformers embedder, numpy store.
3. Embedding job: batching, retries, content-hash cache, model-mismatch guard.
4. Vector retriever; gold questions for chunk retrieval; Recall@K, MRR, NDCG.

### M3: entity resolution and graph
1. Status guard in `DocumentRepo.supersede()` (prerequisite).
2. Normalise, block, score, merge, reversible log; LLM adjudication for the ambiguous band (**paid**).
3. `GraphStore` + SQLite, relationship-type vocabulary, evidence removal and orphan pruning on re-ingest, NetworkX projection.
4. `GET /graph`, `/graph/entities`, `/graph/relationships` with provenance.
5. Gold alias set, including same-name different-entity pairs.
6. Grow the gold corpus well past the 3 documents from M2: M6 skips graphs under about 30 entities, so the corpus must
   exceed that before M6 can be validated.

### M4b: entity and relationship vectors
Embed entity and relationship descriptions; add the Qdrant adapter (install needs OK).

### M5: graph retrieval
Entity matching, relationship retrieval, 1-hop, BFS (depth cap, decay, fan-out cap), Personalized PageRank; multi-hop
gold questions. `nx.pagerank` fails without `scipy`: add it as a dependency (recommended) or write a short power iteration.

### M6: communities
Leiden projection and hierarchy, lazy cached summaries (**paid**), community embeddings and retriever, skip under
about 30 entities, `GET /graph/communities`, global gold questions.

### M7: hybrid retrieval, router, answers
Fusion (RRF and weighted), router (rules, then one LLM call, **paid**), context builder, cited-JSON answerer, citation
verifier, confidence heuristic, `query_traces` table, `POST /graphrag/query`, `GET /graphrag/retrieval/{id}`, health
checks for graph, vector and LLM.

### M8: visualisation
`web/index.html` and `graph.js` with Cytoscape from a pinned CDN and integrity hash; search, expand, filters,
provenance panel; checked in a real browser with a 500-node graph and a screenshot.

### M9: evaluation
Full corpus (about 12 documents, 30+ questions including multi-hop, comparative, global and unanswerable), metrics,
runners for vector, graph-only and hybrid, report, `python -m graphrag.eval run` (**paid**: state the cost first).

### M10: production readiness
Fixes the benchmark justifies, rate limiting, caching, indexes, upload hardening (the whole file is read into memory
before the size check, `routes_documents.py:93`), security pass, Dockerfile and compose, final docs.

## Risks and open decisions

| Risk | Mitigation |
| --- | --- |
| Extraction cost on large corpora | Per-task model setting; hash-based skip of unchanged chunks; budget stated before runs |
| Wrong entity merges poison the graph | Conservative thresholds, merge log, gold dedup set with ambiguous cases |
| Router misclassifies | Plan stored in every trace; misroutes become evaluation cases |
| torch install size/GPU quirks on Windows | Ollama embedding alternative; CPU fallback |
| LLM judge variance in evaluation | Versioned judge prompt, programmatic checks first, report variance |

Open for the human: default Claude model for answers vs extraction (cost), embedding route (torch vs Ollama), whether to vendor Cytoscape.js.
