# Research: GraphRAG approaches and what we take from each

Evidence tags: **[V]** checked against a source while writing this (linked); **[K]** general knowledge
of the literature, not re-checked here (verify before relying on a number).

## 1. The approaches

| Approach | How it works | Strength | Cost / weakness | Take |
| --- | --- | --- | --- | --- |
| **Traditional vector RAG** | Chunk, embed, retrieve top-k by similarity, stuff into the prompt | Cheap, simple, strong for single-passage facts | Misses facts spread over documents; no notion of "how things connect"; weak on "what are the themes" | Keep as the baseline and as one retriever inside the hybrid |
| **Plain KG-RAG** | Extract triples, store a graph, retrieve neighbours of query entities | Explicit relations, explainable | Extraction errors become hard facts; entity duplicates fragment the graph | Needs entity resolution and provenance on every edge |
| **Microsoft GraphRAG** | LLM extracts entities, relations and claims per text unit, clusters the graph **hierarchically with Leiden**, writes a report per community; *local search* walks from query entities, *global search* map-reduces over community reports [V] [paper](https://arxiv.org/pdf/2404.16130), [overview](https://www.microsoft.com/en-us/research/blog/graphrag-new-tool-for-complex-data-discovery-now-on-github/) | Answers corpus-wide "themes" questions that vector RAG cannot | Expensive indexing (an LLM call per chunk plus per community) and expensive global queries | Use communities for global questions only, and build them lazily or on demand |
| **DRIFT / LazyGraphRAG** | DRIFT starts from the most relevant community reports, then follows up locally; LazyGraphRAG skips up-front summarisation and does best-first plus breadth-first search at query time, reported at over 700x lower query cost than global search for comparable quality [V] [DRIFT](https://microsoft.com/en-us/research/blog/introducing-drift-search-combining-global-and-local-search-methods-to-improve-quality-and-efficiency), [Lazy](https://www.microsoft.com/en-us/research/blog/lazygraphrag/) | Shows the cost can be cut a lot | Newer, vendor-reported numbers | Design for *optional* community summaries (generate on first use, cache) |
| **LightRAG** | Graph index of entities and relations, **dual-level retrieval** (low level: specific entities and relations; high level: broader themes via keywords), **incremental updates** without rebuilding [V] [paper](https://arxiv.org/html/2410.05779v3), [code](https://github.com/HKUDS/LightRAG) | Light indexing, cheap updates, simple | Theme retrieval is keyword/summary based, not community structure | Copy the dual-level idea and the incremental-update requirement |
| **HippoRAG / HippoRAG 2** | Build a schema-less KG; at query time pick seed nodes (HippoRAG 2 scores both passages and triples with an embedding model), run **Personalized PageRank**, rank passages by node mass [V] [v1](https://arxiv.org/html/2405.14831v3), [v2](https://arxiv.org/html/2502.14802) | Best-in-class on multi-hop in the authors' benchmarks; one cheap graph pass, no LLM in the loop | Quality depends on extraction and seed selection; reported gains are the authors' | Use PPR as the multi-hop traversal strategy |
| **Neo4j GraphRAG package** | Retrievers: vector, hybrid (vector + full text), and the "Cypher" variants that run a hand-written traversal after the vector hit [V] [docs](https://neo4j.com/docs/neo4j-genai-python/current/user_guide.html), [blog](https://neo4j.com/developer-blog/enhancing-hybrid-retrieval-graphrag-python-package/) | Production database, powerful query language | Needs a Neo4j server; traversal is hand-authored per use case | Same pattern (vector hit, then graph expansion), implemented over our own store |
| **LlamaIndex Property Graph Index** | Composable sub-retrievers: vector-context, LLM synonym expansion, text-to-Cypher [V] [cookbook](https://docs.mistral.ai/cookbooks/third_party-llamaindex-propertygraphs-property_graph_extractors_retrievers) | Flexible composition | Framework lock-in; text-to-Cypher is fragile | Composition idea only; we write our own small retrievers |

Differences that matter for design: a **vector DB** answers "what text is similar to this?"; a **knowledge
graph** answers "what is connected to this, and how?". They fail differently, so we run both and fuse.
**Entity extraction** finds mentions; **entity resolution** decides that "OpenAI", "OpenAI Inc." and
"the company" are one node; skipping the second step is the usual way GraphRAG graphs rot.
**Local** retrieval starts at specific entities; **global** retrieval summarises across the corpus
through communities.

## 2. Algorithms, and what we do with each

- **NER / relation extraction.** An LLM with a JSON schema handles open-domain entity types and
  relations in one pass and is the default; a classical NER model (spaCy) is cheaper but fixed-type and
  has no relations. We start LLM-only behind an interface, and add a hybrid pre-filter only if cost data
  justifies it. [K]
- **Entity resolution.** Normalise (case, punctuation, legal suffixes), block by shared tokens, score
  candidates by embedding similarity plus string similarity plus type match, auto-merge above a high
  threshold, send the ambiguous band to an LLM, keep every alias. Merges must be reversible: keep the
  merge log. [K]
- **Community detection.** Louvain is in NetworkX; **Leiden** (guarantees connected communities)
  is now in NetworkX too [V] [docs](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.community.leiden.leiden_communities.html).
  Measured here on NetworkX 3.7: `leiden_communities` **defaults to `metric="cpm"`**, which splits the karate-club graph
  into 18 communities; with `metric="modularity"` it gives the same 4 communities and modularity (0.444)
  as Louvain. Rule: always pass `metric="modularity"` and a seed.
- **Graph embeddings / Node2Vec.** Structural embeddings need training, drift as the graph changes, and
  add little over text embeddings of entity descriptions at our scale. Not used; revisit if retrieval
  quality plateaus. [K]
- **Personalized PageRank.** Random walk with restart from the query's seed nodes; the stationary mass
  ranks nodes and passages. Naturally weights many short paths over one long one. [V] via HippoRAG.
- **BFS / DFS.** BFS with a depth cap and a per-hop weight decay is the evidence-expansion workhorse;
  DFS is only useful for path finding between two named entities. [K]
- **Hybrid retrieval and fusion.** Reciprocal Rank Fusion needs no score calibration across retrievers
  (it uses ranks only); a weighted sum needs normalised scores but can express "trust the graph more
  for relationship questions"; a learned cross-encoder reranker is a later optimisation. [K]

## 3. Chosen direction (one paragraph)

A **LightRAG-style** index (entities, relations, descriptions, provenance, incremental updates), queried
by a **small set of independent retrievers** (vector, entity, relationship, BFS, **PPR**, community),
fused with weighted RRF, and **routed** per question so simple questions never pay for graph traversal.
Community summaries are **optional and lazy** (the LazyGraphRAG lesson), used for global questions.
Everything sits behind interfaces so stores and providers can change. Reasons and rejected options are
in `TECHNICAL_DECISIONS.md`.

## 4. Environment facts used in the decisions

Kuzu is not an option: the company was acquired by Apple and the project abandoned and archived in
October 2025; only community forks continue [V] [Register](https://www.theregister.com/2025/10/14/kuzudb_abandoned/),
[Waterloo](https://uwaterloo.ca/computer-science/news/waterloo-based-graph-database-start-up-kuzu-acquired-apple).
The development machine has Python 3.12, `uv`, Docker, an RTX 4060 (8 GB) and 15.6 GB RAM; Ollama is
installed but not running. A sibling project (`Real_Time_CRAG`) already uses sentence-transformers,
Qdrant and FastAPI, which we align with.
