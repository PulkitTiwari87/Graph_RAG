"""The extraction baseline: run the gold documents through a real model and report P/R/F1.

    python -m graphrag.eval.extraction --provider ollama --model <pulled tag>
    python -m graphrag.eval.extraction --provider anthropic --model <id> --paid-ok
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from graphrag.config import Settings
from graphrag.eval.metrics import Score, score_entities, score_relationships
from graphrag.extraction.extractor import extract_text
from graphrag.extraction.prompts import PROMPT_VERSION
from graphrag.ingestion.chunking import chunk_text
from graphrag.ingestion.cleaning import clean_text
from graphrag.llm.base import LLMClient, LLMError, LLMRateLimitError, LLMUnavailableError
from graphrag.llm.factory import build_extraction_client

GOLD_DIR = Path(__file__).parent / "gold"


def evaluate(client: LLMClient, settings: Settings) -> dict[str, Any]:
    """Score ``client`` on the gold set. A chunk that fails counts as finding nothing."""
    gold = json.loads((GOLD_DIR / "gold.json").read_text(encoding="utf-8"))
    entities, relations, failed = Score(0, 0, 0), Score(0, 0, 0), 0
    chunks = 0
    for name, labels in gold.items():
        text = clean_text((GOLD_DIR / name).read_text(encoding="utf-8"))
        names: list[str] = []
        pairs: list[tuple[str, str]] = []
        for span in chunk_text(text, settings.chunk_size, settings.chunk_overlap):
            chunks += 1
            try:
                found = extract_text(client, span.text, chunk_id=name)
            except LLMError as exc:
                if isinstance(exc, (LLMUnavailableError, LLMRateLimitError)):
                    raise  # an outage is not a score
                print(f"{name}: a chunk failed ({type(exc).__name__})", file=sys.stderr)
                failed += 1
                continue
            names += [e.name for e in found.entities]
            pairs += [(r.source, r.target) for r in found.relationships]
        entities += score_entities(names, labels["entities"])
        relations += score_relationships(pairs, labels["entities"], labels["relationships"])
    if failed == chunks:
        raise LLMError(f"all {chunks} chunks failed")
    return {
        "model": client.model,
        "prompt_version": PROMPT_VERSION,
        "documents": len(gold),
        "failed_chunks": failed,
        **{
            kind: {
                "precision": round(s.precision, 3),
                "recall": round(s.recall, 3),
                "f1": round(s.f1, 3),
            }
            for kind, s in (("entities", entities), ("relationships", relations))
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extraction P/R/F1 on the gold set")
    parser.add_argument("--provider", choices=["ollama", "anthropic"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--paid-ok", action="store_true", help="confirm a billed API may be used")
    args = parser.parse_args(argv)
    if args.provider == "anthropic" and not args.paid_ok:
        parser.error("the anthropic provider is billed; pass --paid-ok to confirm")
    settings = Settings(llm_provider=args.provider, extraction_model=args.model)
    try:
        result = evaluate(build_extraction_client(settings), settings)
    except LLMError as exc:
        print(f"no baseline: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
