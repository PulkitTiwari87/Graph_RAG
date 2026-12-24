# Technical decisions

Each decision lists what we chose, why, what we rejected, and when to revisit. Items marked
**needs human OK** must not be done by an agent without the human's go-ahead.

## D1. Graph store: SQLite as source of truth, NetworkX for algorithms
- **Chosen:** all graph data and provenance in one SQLite file (stdlib `sqlite3`); an in-memory NetworkX
  projection is built from it for traversal, PPR and community detection. Behind a `GraphStore` interface.
- **Why:** zero deployment, transactional incremental updates, one file to back up, and NetworkX 3.7 now has
  Leiden built in. Fits the stated ceiling of ~10^5 entities / 10^6 edges.
- **Rejected:** *Neo4j* (best at scale and Cypher, but a server to run for a project with no existing graph
  infrastructure; kept as a later adapter), *Kuzu* (abandoned and archived Oct 2025, forks only),
  *PostgreSQL* (nothing in this project runs Postgres; the parent Atlas project's rules do not apply here).
- **Revisit:** projection no longer fits in memory, or concurrent writers are needed.

## D2. Vector store: numpy behind an interface; Qdrant as the scale-up adapter
- **Chosen:** `VectorStore` Protocol; default implementation is exact cosine search over numpy arrays persisted
  on disk (fast and exact up to ~10^5 vectors); `QdrantVectorStore` (embedded or server) as the second
  implementation, which also proves the interface.
- **Why:** no extra service for the default path; the sibling project already uses Qdrant, so the second adapter is familiar.
- **Built 2026-12-25:** `qdrant_store.py`, chosen by `GRAPHRAG_VECTOR_BACKEND=qdrant`. Run in embedded mode only, where it
  returned the same top five as numpy on all 35 sample questions. Embedded Qdrant searches by brute force, so it is no
  scale-up by itself: that needs a server, and server mode has not been run.
- **Rejected:** FAISS (extra binary dependency, no payload filtering), a Postgres vector extension (no Postgres here).
- **Revisit:** exact search latency above ~100 ms at the corpus size in use.

## D3. Embeddings: local sentence-transformers by default, Ollama or API as alternatives
- **Chosen:** `Embedder` Protocol; default `BAAI/bge-small-en-v1.5` (384-dim, small, strong for its size) on GPU
  (RTX 4060) or CPU. Embeddings are normalised and cached by content hash + model name.
- **Why:** free, private, no per-call cost, works offline. Latency and memory are small. Cost-sensitive part of the pipeline.
- **Needs human OK:** installing `sentence-transformers` pulls `torch` (multi-GB). Until approved, the embedding
  milestone is blocked; the Ollama embedder (if Ollama is running) is the lightweight alternative.
- **Rejected as default:** hosted embedding APIs (cost, data leaves the machine), larger models (memory) without measured gain.
- **Revisit:** if Recall@K on the evaluation set is poor; swap the model and compare in `eval`.

## D4. LLM layer: provider interface, Claude as the default provider
- **Chosen:** `LLMClient` Protocol with `generate()` and `generate_json(schema)`. Providers: Anthropic (default) and Ollama (local).
  No LLM framework (LangChain, LlamaIndex): the surface is two methods.
- **Anthropic specifics (checked against the current API reference):** use the official `anthropic` SDK only. Default model
  `claude-opus-5-6`; per-task override via `GRAPHRAG_EXTRACTION_MODEL` (for example `claude-haiku-5-5`, far cheaper, for bulk
  extraction; **a cost/quality choice for the human**). Structured output through `output_config.format` (JSON schema), because forced
  `tool_choice` is rejected on these models, and assistant prefill returns a 400. Omit `thinking`; extraction sends
  `output_config.effort: low` (not to Haiku 4.5, which rejects it) and `max_tokens` 16000, since thinking counts against it.
  Stream long generations. Always check
  `stop_reason`: handle `refusal`, `max_tokens` and `schema_enforcement_failed` explicitly. Rely on the SDK's own retries (`max_retries`), do not write a retry loop;
  catch typed exceptions (`RateLimitError`, `APIConnectionError`, `APIStatusError`) most-specific first. Server-side `fallbacks` on refusal is enabled by default per the API guidance.
- **Credentials:** `ant auth login` or `ANTHROPIC_API_KEY`; never in code or git. The machine sets `ANTHROPIC_BASE_URL`; the client
  honours it.
- **Ollama:** native HTTP API via `httpx` (not an OpenAI shim); the machine already has Ollama environment variables, and the
  RTX 4060 (8 GB) fits a 7-8B 4-bit model for extraction experiments. Quality is lower; the evaluation will say how much.
- **Gemini (added 2026-12-25, the human supplied a key):** language model and embeddings over the REST API with `httpx`, so no
  SDK dependency. The key is read from `.env` and sent only in the `x-goog-api-key` header. Default model
  `gemini-3.5-flash-lite`, because the larger flash models often answered "high demand" when tried. Embeddings are
  `gemini-embedding-001` at 768 dimensions. This changes D3's "data stays on the machine" for anyone who selects it.
  Rate limits are retried using the server's delay; a request someone is waiting on retries once.
- **Tests:** a deterministic fake provider lives in `tests/` only. The runtime never falls back to a fake.
- **Needs human OK:** any run that calls a paid API (state the estimated cost first).

## D5. Extraction: LLM with a JSON schema, per chunk
- **Chosen:** one call per chunk returning entities and relationships with supporting text and confidence; an open type vocabulary
  seeded with a default list (person, organization, product, technology, location, concept, event, process); optional second
  "gleaning" pass only if the evaluation shows missed entities.
- **Why:** one pass gives entities and relations together and handles open domains. Supporting text per relation is the provenance.
- **Rejected:** spaCy-only (fixed types, no relations), a hybrid pre-filter (added complexity before any measurement).
- **Revisit:** extraction cost dominates the budget; then try a cheaper model or a NER pre-filter, measured on the gold set.

## D6. Entity resolution: normalise, block, score, merge, keep a reversible log
- **Chosen:** normalise names; candidate pairs share a block (token or character n-gram) and compatible type; score =
  weighted embedding similarity + string similarity (`rapidfuzz`, optional extra, falls back to `difflib`) + alias overlap;
  auto-merge above a high threshold, LLM adjudication for the narrow ambiguous band, never merge across incompatible types; log every merge.
- **Why:** duplicates are the main failure of GraphRAG graphs; wrong merges are worse than duplicates, so the thresholds are conservative
  and tuned on the gold dedup set (including deliberately ambiguous pairs).

## D7. Communities: Leiden (modularity), lazy summaries
- **Chosen:** `networkx.community.leiden_communities(G, metric="modularity", seed=...)` on the undirected weighted projection;
  hierarchy by recursively splitting communities above a size limit. Verified on NetworkX 3.7: the **default metric is `cpm`**, which
  over-fragments (18 vs 4 communities on the karate-club graph), so `metric="modularity"` is mandatory. Louvain is the fallback.
  Summaries are generated on first use and cached; regenerate when membership changes.
- **Why not eager:** per-community LLM summarisation is the main GraphRAG indexing cost, and many corpora never get a global question.
- **Skip entirely** when the graph is tiny (fewer than ~30 entities): community retrieval returns nothing and the router knows it.

## D8. Fusion: weighted Reciprocal Rank Fusion by default
- **Chosen:** weighted RRF (`k=60`), weights from the router; weighted-score fusion implemented for comparison; the evaluation reports both.
- **Why:** RRF needs no score calibration across vector, graph and community scores. **Rejected for now:** a learned cross-encoder reranker
  (extra model, latency); add only if the evaluation shows ranking, not recall, is the bottleneck.

## D9. Query routing: rules first, one small LLM call when unsure
- Keeps simple questions at one vector search. The plan is stored with the trace so misroutes are inspectable and become evaluation cases.

## D10. API: FastAPI, in-process background jobs first
- **Chosen:** FastAPI + Pydantic v2; long operations (ingest, embedding, community build) are jobs with status endpoints, run by an in-process
  worker with a persisted queue table. **Rejected for now:** Celery/Redis (a broker for a single-node app).

## D11. Visualisation: one static Cytoscape.js page
- There is no existing frontend to extend, so no separate app: a single HTML page and JS file served by FastAPI, no build step, loading
  Cytoscape.js from a pinned CDN URL with an integrity hash. **Needs human OK** if a vendored copy is preferred (that is a file download).

**Revised 2026-12-25:** Cytoscape.js was not used. The graph view is about 150 lines of our own canvas
code in `web/app.js`: no third-party script, no CDN, nothing to download, and it runs offline. Revisit
when graphs exceed a few hundred nodes on screen.

## D15. A model-free path (added 2026-12-25)
The owner chose to build without any model for now. `GRAPHRAG_EXTRACTOR=rules` (capitalised names,
sentence co-occurrence) and `GRAPHRAG_EMBEDDING_PROVIDER=hashing` (hashed words) make the whole system
run and be measured. Both are opt-in: the defaults above are unchanged, and nothing falls back to them.

## D12. Evaluation: small hand-written corpus with gold labels
- Exact gold makes precision/recall/F1 and Recall@K computable and the benchmark reproducible and free to re-run offline for retrieval.
  Generation metrics use programmatic checks where possible (citation ids exist, cited text supports the claim by overlap) and an
  LLM judge for faithfulness/relevance, with the judge prompt versioned.

## D13. Configuration and packaging
- `pydantic-settings`, prefix `GRAPHRAG_`, `.env` supported, secrets as `SecretStr` and never logged. `uv` with a project venv
  (`.venv`, Python 3.12). Core dependencies are small; torch, Anthropic, Qdrant, document loaders and fuzzy matching are extras.

## D14. Deliberately not doing (yet)
Node2Vec/graph embeddings, a learned reranker, Neo4j/Kuzu adapters, multi-tenant auth, distributed workers, a React frontend.
Each is listed with its revisit trigger above or in the plan.
