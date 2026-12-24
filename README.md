# GraphRAG

A modular Graph Retrieval-Augmented Generation system: ingest documents, extract entities and
relationships, build a persistent knowledge graph with provenance, and answer questions with
hybrid (vector + graph + community) retrieval and source citations.

**Status:** milestones 0 (skeleton) and 1 (ingestion and documents API) are done. Milestone 2
(LLM layer and extraction) is built and tested with a fake model; its accuracy baseline on a real model is **unverified**.
See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the milestones and
[GRAPHRAG_ARCHITECTURE.md](GRAPHRAG_ARCHITECTURE.md) for the design.

| Document | What it answers |
| --- | --- |
| [docs/RESEARCH.md](docs/RESEARCH.md) | How GraphRAG approaches compare, and what we took from each |
| [GRAPHRAG_ARCHITECTURE.md](GRAPHRAG_ARCHITECTURE.md) | The system we are building: components, data model, retrieval, API |
| [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) | Milestones, dependencies, outputs, validation criteria |
| [TECHNICAL_DECISIONS.md](TECHNICAL_DECISIONS.md) | Each choice with the alternatives we rejected |

## Setup

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
Copy-Item .env.example .env   # optional: every setting has a default
.venv/Scripts/python.exe -m pytest
.venv/Scripts/python.exe -m uvicorn graphrag.api.app:create_app --factory --reload
```

Then open <http://127.0.0.1:8000/api/health> (and `/api/docs` for the API reference).

Heavy or provider-specific pieces are optional extras, so the core install stays small:
`.[anthropic]` (Claude), `.[local-embeddings]` (sentence-transformers, pulls torch),
`.[qdrant]`, `.[docs]` (PDF/DOCX loaders), `.[resolve]` (fuzzy entity matching).

## Credentials

No secret is ever stored in the code. For Claude, either sign in once with `ant auth login` or put
`ANTHROPIC_API_KEY` in your own `.env` (git-ignored). Local models run through Ollama.

## Layout

```text
src/graphrag/        the package (config, logging, api, and one folder per component as it is built)
tests/               unit, integration, API and end-to-end tests
docs/                research and design notes
data/                runtime data: SQLite graph, vectors, uploads (git-ignored)
```

## How this project is built

The implementation is carried out by the Hivedesk agent team, one milestone at a time, each ending
in a passing test suite and a short report. See [CLAUDE.md](CLAUDE.md) for the working rules.
