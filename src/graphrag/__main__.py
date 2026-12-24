"""``python -m graphrag demo`` and ``python -m graphrag serve``.

``demo`` needs no model and no download: it loads the evaluation corpus with the rule extractor and
word-matching vectors into ``data/demo``, and serves the app. ``serve`` uses your own settings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn

from graphrag.api.app import create_app
from graphrag.config import Settings, get_settings
from graphrag.graph import index_documents
from graphrag.storage.db import connect, migrate

CORPUS = Path(__file__).parent / "eval" / "corpus.json"


def demo_settings() -> Settings:
    return Settings(
        data_dir=Path("data/demo"),
        extractor="rules",
        embedding_provider="hashing",
        llm_provider="none",
    )


def load_demo(settings: Settings) -> int:
    """Index the sample documents once. Returns how many documents the database holds."""
    conn = connect(settings.db_path)
    try:
        migrate(conn)
        count: int = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        if count:
            return count
        corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
        index_documents(
            conn, settings, {f"sample/{name}": d["text"] for name, d in corpus.items()}
        )
        return len(corpus)
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m graphrag")
    parser.add_argument("command", choices=["demo", "serve"])
    parser.add_argument("--port", type=int, help="port to listen on (default: from settings)")
    parser.add_argument(
        "--data", type=Path, help="demo only: a different data folder (sample docs load if empty)"
    )
    args = parser.parse_args(argv)
    if args.command == "demo":
        settings = demo_settings()
        if args.data:
            settings = settings.model_copy(update={"data_dir": args.data})
        print(f"sample documents indexed: {load_demo(settings)}")
    else:
        settings = get_settings()
    port = args.port or settings.api_port
    print(f"app:  http://{settings.api_host}:{port}/app")
    print(f"how it works:  http://{settings.api_host}:{port}/")
    uvicorn.run(create_app(settings), host=settings.api_host, port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
