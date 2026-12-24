"""Vector store interface, the numpy store, and keeping vectors in step with the database.

``build_store`` picks the backend: numpy files by default, or Qdrant (``qdrant_store``).
One collection per kind (chunk, entity, relationship, community). ``sync`` is the whole embedding
pipeline: it embeds what is new or changed, drops what no longer exists, and leaves a failed batch
un-embedded so the next run retries it. A change of embedding model rebuilds the collection.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from graphrag.config import Settings
from graphrag.embeddings import Embedder, EmbeddingError

log = logging.getLogger("graphrag.vector")

#: What gets embedded, per kind: each query returns ``id, text`` for the live items only.
SOURCES = {
    "chunk": "SELECT c.id, c.text FROM chunks c JOIN documents d ON d.id = c.document_id"
    " WHERE d.status = 'active' AND c.superseded = 0",
    "entity": "SELECT id, canonical_name || ' ' || description AS text FROM entities",
    "relationship": "SELECT r.id, s.canonical_name || ' ' || replace(r.type, '_', ' ') || ' ' ||"
    " t.canonical_name || '. ' || r.description AS text FROM relationships r"
    " JOIN entities s ON s.id = r.source_id JOIN entities t ON t.id = r.target_id",
    "community": "SELECT id, title || '. ' || summary AS text FROM communities",
}


class VectorStoreError(Exception):
    """The vector store could not be read or written."""


class VectorStore(Protocol):
    def hashes(self, kind: str, model: str) -> dict[str, str]:
        """``id -> content hash`` of what is stored for this model."""
        ...

    def replace(
        self, kind: str, model: str, ids: list[str], hashes: list[str], vectors: np.ndarray
    ) -> None: ...

    def vectors(self, kind: str, model: str) -> tuple[list[str], list[str], np.ndarray]: ...

    def search(self, kind: str, model: str, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        """The ``k`` most similar ids with a positive cosine score, best first."""
        ...


_WRITE_LOCK = threading.Lock()


class NumpyVectorStore:
    """Exact cosine search over arrays saved as ``<kind>.npz``.

    ponytail: reads the file on every search. Fine to about 10^5 vectors (D2); cache it, or move to
    a Qdrant server, when search latency says so.
    """

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def vectors(self, kind: str, model: str) -> tuple[list[str], list[str], np.ndarray]:
        path = self._folder / f"{kind}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as data:
                if str(data["model"]) == model:
                    return data["ids"].tolist(), data["hashes"].tolist(), data["vectors"]
        return [], [], np.zeros((0, 0), dtype=np.float32)

    def hashes(self, kind: str, model: str) -> dict[str, str]:
        ids, hashes, _ = self.vectors(kind, model)
        return dict(zip(ids, hashes, strict=True))

    def replace(
        self, kind: str, model: str, ids: list[str], hashes: list[str], vectors: np.ndarray
    ) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        temporary = self._folder / f"{kind}.tmp.npz"
        np.savez(
            temporary,
            model=np.array(model),
            ids=np.array(ids, dtype=str),
            hashes=np.array(hashes, dtype=str),
            vectors=vectors,
        )
        os.replace(temporary, self._folder / f"{kind}.npz")  # readers see old or new, never half

    def search(self, kind: str, model: str, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        ids, _, matrix = self.vectors(kind, model)
        if not ids:
            return []
        scores = matrix @ query
        best = np.argsort(-scores, kind="stable")[:k]
        return [(ids[i], float(scores[i])) for i in best if scores[i] > 0]


def build_store(settings: Settings) -> VectorStore:
    if settings.vector_backend == "qdrant":
        from graphrag.qdrant_store import QdrantVectorStore  # it imports this module

        return QdrantVectorStore(settings.vector_path / "qdrant", url=settings.qdrant_url)
    return NumpyVectorStore(settings.vector_path)


def _embed_with_retry(embedder: Embedder, texts: Sequence[str]) -> np.ndarray | None:
    for attempt in range(3):
        try:
            return embedder.embed(list(texts))
        except EmbeddingError as exc:
            log.warning("embedding batch failed (attempt %d): %s", attempt + 1, exc)
            time.sleep(0.2 * attempt)
    return None


def sync(
    conn: sqlite3.Connection, store: VectorStore, embedder: Embedder, *, batch_size: int = 32
) -> dict[str, int]:
    """Bring every collection in line with the database. Returns how many items it embedded."""
    embedded: dict[str, int] = {}
    with _WRITE_LOCK:
        for kind, query in SOURCES.items():
            wanted = {row["id"]: row["text"] for row in conn.execute(query)}
            digests = {
                i: hashlib.sha256(text.encode("utf-8")).hexdigest() for i, text in wanted.items()
            }
            ids, hashes, matrix = store.vectors(kind, embedder.model)
            keep = [n for n, i in enumerate(ids) if digests.get(i) == hashes[n]]
            kept_ids = [ids[n] for n in keep]
            have = set(kept_ids)
            new = [i for i in wanted if i not in have]
            rows = [matrix[keep]] if keep else []
            added: list[str] = []
            for start in range(0, len(new), batch_size):
                batch = new[start : start + batch_size]
                vectors = _embed_with_retry(embedder, [wanted[i] for i in batch])
                if vectors is None:
                    continue  # left un-embedded; the next sync tries again
                rows.append(vectors)
                added += batch
            embedded[kind] = len(added)
            if added or len(kept_ids) != len(ids) or (ids and not wanted):
                final = kept_ids + added
                store.replace(
                    kind,
                    embedder.model,
                    final,
                    [digests[i] for i in final],
                    np.vstack(rows) if rows else np.zeros((0, 0), dtype=np.float32),
                )
    return embedded
