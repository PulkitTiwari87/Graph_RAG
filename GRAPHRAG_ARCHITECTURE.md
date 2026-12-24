# GraphRAG architecture

Status: **Implemented**, with the gaps listed in `IMPLEMENTATION_PLAN.md`. Gemini has been run on the sample
documents; Qdrant only in embedded mode. Built as fewer modules than section 3 lists:
`embeddings.py`, `vector.py`, `qdrant_store.py`, `resolution.py`, `graph.py`, `retrieval.py`, `generation.py`,
`api/routes_knowledge.py`, `eval/runner.py`, `web/` (our own canvas graph view, not Cytoscape).
Why these choices: `TECHNICAL_DECISIONS.md`. Background: `docs/RESEARCH.md`.

## 1. Goal

Ingest documents, build a persistent knowledge graph with provenance on every node and edge, and answer
questions with hybrid retrieval (vector + graph + communities) and cited answers, choosing a cheap
strategy for simple questions and graph traversal only when it is needed.

Non-goals for now: multi-user auth, distributed graph storage, a learned reranker, a separate frontend app.

## 2. Overview

```text
              upload / ingest                         ask
                    |                                  |
 files --> [ingestion] --> chunks                [query router] --classify--> plan
 (pdf, docx,    loaders, cleaning,                    |
  txt, md,      chunking, versions            +-------+----------+---------+--------+
  csv, json)         |                        v       v          v         v        v
                     v                     vector  entity    relation   graph   community
          [extraction (LLM)] --> entities,   |       |          |      traversal     |
                     |           relations   +-------+----------+------(BFS/PPR)-----+
                     v                                 |
          [entity resolution] -> [graph store] <-------+--> [fusion (RRF)] --> evidence
                     |            (SQLite + NetworkX)                              |
                     v                  |                                          v
          [embedding pipeline] -> [vector store]                      [answer generation (LLM)]
          (chunks, entities,                                          cited answer + trace
           relations, summaries)       [communities + summaries] (Leiden, lazy, cached)
```

Four stores, one SQLite file for the relational ones: documents and chunks, graph (entities,
relationships, evidence), communities, and query traces. Vectors live in a separate vector store behind
an interface. Embedding generation is a separate step that reads items without vectors, so it never
blocks or is blocked by graph construction.

## 3. Package layout (built milestone by milestone)

```text
src/graphrag/
  config.py  logging_setup.py            done
  domain/        models.py               Pydantic: Document, Chunk, Entity, Relationship, Community, Evidence, ...
  ingestion/     loaders.py cleaning.py chunking.py pipeline.py
  llm/           base.py (LLMClient Protocol) anthropic_client.py ollama_client.py
  embeddings/    base.py sentence_transformers_embedder.py ollama_embedder.py
  extraction/    schema.py prompts.py extractor.py
  resolution/    normalize.py resolver.py
  graph/         store.py (GraphStore Protocol) sqlite_store.py projection.py communities.py summaries.py
  vector/        base.py numpy_store.py qdrant_store.py
  retrieval/     vector.py entity.py relationship.py traversal.py community.py fusion.py router.py hybrid.py
  generation/    prompts.py answerer.py citations.py
  api/           app.py (done) routes_documents.py routes_graph.py routes_query.py schemas.py jobs.py
  eval/          dataset.py metrics.py runners.py report.py
  web/           index.html graph.js           one static Cytoscape.js page served by the API
```

## 4. Data model (SQLite)

All ids are UUID strings. Timestamps are ISO-8601 UTC.

| Table | Key columns |
| --- | --- |
| `documents` | id, source_name, content_hash, version, status (`active`/`superseded`/`failed`), metadata_json, created_at |
| `chunks` | id, document_id, document_version, ordinal, text, char_start, char_end, metadata_json, superseded |
| `chunk_extractions` | chunk_id, content_hash, status (`done`/`failed`), error, model, prompt_version, created_at |
| `entity_candidates` | chunk_id, name, type, description, confidence |
| `relationship_candidates` | chunk_id, source, target, type, description, supporting_text, confidence |
| `entities` | id, canonical_name, normalized_name, type, description, confidence, created_at, updated_at |
| `entity_aliases` | entity_id, alias, normalized_alias |
| `entity_mentions` | entity_id, chunk_id, document_id, surface, confidence (provenance) |
| `relationships` | id, source_id, target_id, type, description, weight, confidence |
| `relationship_evidence` | relationship_id, chunk_id, document_id, supporting_text, confidence (provenance) |
| `merge_log` | kept_entity_id, merged_entity_id, reason, score, created_at (merges are reversible) |
| `communities` | id, level, parent_id, title, summary, size, summary_status |
| `community_members` | community_id, entity_id |
| `query_traces` | id, question, strategy, plan_json, evidence_json, answer_json, timings_json, created_at |
| `jobs` | id, kind, status, progress, error, created_at, finished_at |

Rules: an entity or relationship exists only while at least one evidence row points to a chunk of an
active document version (re-ingesting a changed document removes the old evidence and prunes orphans).
A relationship's `weight` is the number of independent evidence rows, capped, and is used by weighted
traversal. Every API response that returns an entity or relationship can include its evidence.

Vectors: one collection per kind (`chunk`, `entity`, `relationship`, `community`), each record is
`(owner_id, vector, embedding_model)`. Changing the embedding model re-embeds; mixed models are never
searched together.

## 5. Pipelines

1. **Ingest.** Load, clean, hash. Unchanged hash for a known source: no-op. Changed: new version,
   old chunks superseded. Chunk with a sentence-aware splitter (target `chunk_size` characters, `chunk_overlap`
   overlap, never splitting inside a sentence unless one is longer than the target); keep character offsets.
2. **Extract.** Per chunk, one LLM call with a JSON schema: entities (`name`, `type`, `description`,
   `confidence`) and relationships (`source`, `target`, `type`, `description`, `supporting_text`,
   `confidence`). Validate and drop malformed items; never fail a document because one chunk failed.
3. **Resolve.** Normalise, block, score, merge, keep aliases and the merge log (see decisions D6).
   Relationship types are normalised to an upper-snake vocabulary (`DEVELOPED`, `USES`, ...) with synonyms mapped.
4. **Build.** Upsert entities and relationships, add mention and evidence rows, update weights. Transactional per document.
5. **Embed.** Separate worker: embeds chunks, entity descriptions, relationship descriptions and community summaries that
   have no vector for the current model. Batched; retries with backoff; failures leave the item un-embedded and retried.
6. **Enrich.** Build the undirected weighted projection in NetworkX, run Leiden (`metric="modularity"`, fixed seed),
   store communities. Summaries are generated lazily on first use or on request, then cached.

## 6. Retrieval

Each retriever is independent, returns ranked `Evidence` items (kind, id, text, score, provenance) and
can be called alone through the API.

| Retriever | Does |
| --- | --- |
| `vector` | Top-k chunks by cosine similarity |
| `entity` | Finds entities in the question (LLM or string match against names/aliases, then embedding match), returns them with their top chunks |
| `relationship` | Relationships between or around the matched entities, plus vector hits over relationship descriptions |
| `traversal` | From seed entities: 1-hop, multi-hop BFS (depth cap, hop weight decay, per-node fan-out cap), or **Personalized PageRank**; returns connected entities, edges and their evidence chunks |
| `community` | Vector search over community summaries (generated lazily); returns the best communities' summaries and members |
| `hybrid` | Runs the planned subset, fuses with weighted RRF, applies a final per-source diversity cap |

Fusion default: **weighted Reciprocal Rank Fusion** (`score = sum(weight_r / (rrf_k + rank_r))`), weights set
per question type by the router and overridable per request. Weighted-score fusion is available for
comparison in the evaluation.

**Router.** First rules (cheap): very short, no capitalised entity, "what is X" with one match means
`vector`; "themes", "overall", "across", "summarise the" means `community`; "between", "relationship",
"how does X relate to Y", "who works with" means `relationship` + `traversal`; two or more matched entities with "and/compare/versus"
means comparative. If the rules are unsure, one small LLM call classifies into the seven types
(factual, entity-centric, relationship, multi-hop, comparative, global/thematic, multi-document) and returns
a plan: which retrievers, their depth/weights. The plan is logged in the query trace so a wrong route is visible.

## 7. Answer generation

Context is assembled as numbered evidence items `[E1]...` (chunk text with document and offsets, and
graph facts written as `(A) -RELATION-> (B): description`) within a token budget, highest fused score first.
The LLM is told to use only that evidence, cite item ids for every claim, label any conclusion that
combines facts as `inferred`, and say plainly when the evidence is insufficient. It returns JSON:
`answer`, `claims[] {text, evidence_ids, kind: "retrieved"|"inferred"}`, `reasoning_summary` (two or three
sentences, never a transcript of its thinking), `insufficient_evidence`. The service then **verifies**
that every cited id exists in the supplied context and drops or flags claims that cite nothing, and maps
ids back to document + chunk references. `confidence` in the response is a heuristic (evidence count,
fused score margin, share of `retrieved` claims), documented as such, not a calibrated probability.

## 8. API (all under `/api`, one error shape, request ids)

| Endpoint | Purpose |
| --- | --- |
| `POST /documents/upload` | Multipart upload; stores the file, returns document id and `queued` job |
| `POST /documents/ingest` | Ingest an uploaded id or a server-side path inside the data dir; async job |
| `GET /documents`, `GET /documents/{id}` | List and inspect documents, versions, chunk counts, job status |
| `POST /documents/{id}/extract` | Queue extraction for an active document; returns the job (202) |
| `GET /jobs/{job_id}` | Status, progress and error of a job |
| `GET /graph`, `/graph/entities`, `/graph/relationships`, `/graph/communities` | Filterable, paginated graph reads with provenance (`?include=evidence`) |
| `POST /graphrag/query` | Body: `question`, optional `strategy` (`auto` default, or a retriever name), `top_k`, `depth`, `fusion`. Returns `{answer, retrieval_strategy, entities[], relationships[], sources[], confidence, query_id}` |
| `GET /graphrag/retrieval/{query_id}` | The stored trace: plan, per-retriever results, fused ranking, timings |
| `GET /health` | Done in milestone 0; later adds graph, vector and LLM checks |

## 9. Visualisation

One static page (`web/index.html` + `graph.js`) using Cytoscape.js, served by the API, no build step:
nodes coloured by entity type, edges labelled, community compound nodes/colours, click-to-inspect with
provenance (document, chunk, supporting text), expand neighbours, entity search, type/community/confidence
filters, zoom and pan. It reads the `/api/graph*` endpoints with a node cap and server-side neighbourhood
expansion so large graphs stay usable.

## 10. Evaluation

A small hand-written corpus (about 12 short documents across two domains) with gold entities, gold
relations, entity-merge gold (aliases) and 30+ questions with gold evidence and answers, including
multi-hop, comparative, global and unanswerable ones. Metrics: entity and relation precision/recall/F1,
dedup accuracy; Recall@K, Precision@K, MRR, NDCG, latency; answer faithfulness, relevance, context
relevance, citation correctness (programmatic where possible, LLM-as-judge for the rest, judge prompts
saved); ingestion, graph-build, embedding and query times and peak memory. Compared systems: vector RAG,
graph-only, hybrid, on the same corpus, models and `top_k`. `python -m graphrag.eval run` regenerates the report.

## 11. Production notes (done when measured, not before)

Asynchronous ingestion jobs (in-process worker with a persisted queue first), retry with backoff on LLM and
embedding calls (the Anthropic SDK already retries), batch embedding, caching of embeddings by content
hash and of community summaries, SQLite indexes on every foreign key and normalised name, per-IP rate
limiting on the query endpoint, structured logs with request ids, `.env`-based configuration, a Dockerfile
and compose file (the API only; it has no Qdrant service). Scale ceiling of the default stack: roughly 10^5 entities
and 10^6 edges in memory; beyond that, swap the graph store adapter (Neo4j) and the vector store (Qdrant server).

## 12. Block diagram (drawn by the Hivedesk Architecture board)

Keep this block in step with sections 2 to 9. Format: `id: Label | paths` and `from -> to : label`.

```hive-diagram
api: API (FastAPI) | src/graphrag/api/app.py
ingest: Ingestion | src/graphrag/ingestion
extract: Extraction (LLM) | src/graphrag/extraction src/graphrag/llm
resolve: Entity resolution | src/graphrag/resolution
graph: Graph store (SQLite) | src/graphrag/graph
embed: Embeddings | src/graphrag/embeddings
vector: Vector store | src/graphrag/vector
retrieve: Retrieval and router | src/graphrag/retrieval
answer: Cited answers | src/graphrag/generation
view: Graph page | src/graphrag/web
eval: Evaluation | src/graphrag/eval
api -> ingest : upload
ingest -> extract : chunks
extract -> resolve : entities
resolve -> graph
graph -> embed : text
embed -> vector
graph -> retrieve
vector -> retrieve
retrieve -> answer : evidence
graph -> view
answer -> eval
```
