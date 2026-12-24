# GraphRAG: project rules

This is its own project. The `CLAUDE.md` in the parent folder (`D:\Claude Code`) is for a different
project (Atlas: phases 00-13, PostgreSQL, gRPC). **Ignore its phase list, database rules and report
template here.** Its general habits do apply: smallest working diff, test behaviour, no unrelated changes.

## What to read first
1. `GRAPHRAG_ARCHITECTURE.md`: what we are building.
2. `IMPLEMENTATION_PLAN.md`: the milestones. Work on the one you were assigned, nothing later.
3. `TECHNICAL_DECISIONS.md`: choices already made. Do not reverse one without saying why.
4. `docs/RESEARCH.md`: background, only when needed.

## Working rules
- Python 3.12, `src/` layout, package `graphrag`. Use the project venv: `.venv/Scripts/python.exe`.
- Run tests with `.venv/Scripts/python.exe -m pytest` and lint with `-m ruff check .`. A milestone is done
  only when its validation criteria in the plan pass.
- Typed, documented, modular code. One responsibility per module. Interfaces (`Protocol`) only where
  providers or stores really are interchangeable: LLM, embeddings, vector store, graph store.
- **No mocks in production code.** Test doubles live in `tests/` only. An offline test provider is fine
  for tests, never as the default runtime path.
- No secret in code or in git. Settings come from `graphrag.config.Settings` (environment or `.env`).
- No new dependency without a concrete reason. Heavy ones (torch, sentence-transformers) are opt-in
  extras and need the human's OK before they are installed.
- Never claim a feature works without running it. Say what you ran and what it printed.
- Calls to a paid LLM API need the human's OK first (state the estimated cost). Prefer a tiny sample.
- Keep prompts that reach an LLM free of secrets. Never ask the model to reveal its reasoning; ask for
  a short justification and evidence instead.

## Report format (to the manager, then to the human)
Milestone, what now works (with the test or command that proves it), files changed, what is left, risks.
Keep it short.
