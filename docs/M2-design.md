# M2: LLM layer and extraction

## How it works
- `POST /api/documents/{id}/extract` queues an `extract` job (202); `GET /api/jobs/{id}` reads it.
  Ingest never starts extraction, because a hosted provider bills per call.
- One in-process worker thread runs queued jobs, oldest first. A job left `running` by a crash is
  requeued at startup. One process per database.
- One model call per chunk, outside any transaction; each chunk's result commits on its own.
- State lives in `chunk_extractions` (migration 0003), so a chunk with no entities counts as done.
  A chunk is redone when the model or `PROMPT_VERSION` changes. Identical text is copied, not re-sent.

## Failures
| What | Effect |
| --- | --- |
| Bad output, refusal, truncation, timeout, request rejected (400/413/422) | That chunk is `failed`; the run goes on |
| Unreachable, rate limited, out of credit, other API status | Job `failed`; finished chunks stay; queueing again resumes |
| Every chunk of the document failed | Job `failed` |
| One malformed entity or relationship | Dropped with a logged reason; the rest are kept |

## Gold set and baseline
`src/graphrag/eval/gold/` holds 3 short documents; the matching rule is in `eval/metrics.py`.

    python -m graphrag.eval.extraction --provider ollama --model <pulled tag>

## Not verified, and limits
- **No real model has been called.** P/R/F1 is unverified. Neither provider has run live.
- The gold set was written by the same author as the extractor (before the prompt, but not
  independently). The documents are short: one chunk each at the default size.
- Nothing here has been reviewed by anyone but the author.
- Anthropic refusal fallbacks are on for Opus, Sonnet 5.5/5.6 and Fable. A fallback reply is recorded
  under the requested model's name.
- Ollama's default context window may be too small for large chunks. What happens then is unknown;
  the input may be cut without an error.
- **Open:** token counts and cost are not captured (plan item F). Add this before any paid run, or
  the run has to be paid for twice.
