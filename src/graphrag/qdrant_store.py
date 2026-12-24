"""The Qdrant vector store: embedded in a folder, or a server when ``GRAPHRAG_QDRANT_URL`` is set.

Vectors arrive L2-normalised, so the dot product is cosine similarity, as in the numpy store.
``qdrant-client`` (the ``qdrant`` extra) is imported only when this store is used.
"""

from __future__ import annotations

import atexit
import hashlib
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from graphrag.vector import VectorStoreError

_BATCH = 256
#: Embedded Qdrant opens a folder once per process and is not safe to share between threads.
_LOCK = threading.RLock()
_clients: dict[str, Any] = {}


def close_all() -> None:
    with _LOCK:
        while _clients:
            _clients.popitem()[1].close()


atexit.register(close_all)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _point(item_id: str) -> str:
    """Qdrant ids must be UUIDs or integers; the real id travels in the payload."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, item_id))


def _records(client: Any, name: str, *, with_vectors: bool = False) -> list[Any]:
    if not client.collection_exists(name):
        return []
    records: list[Any] = []
    offset = None
    while True:
        page, offset = client.scroll(name, limit=_BATCH, offset=offset, with_vectors=with_vectors)
        records += page
        if offset is None:
            return records


class QdrantVectorStore:
    """One collection per kind and embedding model."""

    def __init__(self, folder: Path, *, url: str = "") -> None:
        self._folder = folder.resolve()
        self._url = url
        # One server may serve several data folders: keep their collections apart.
        self._prefix = f"graphrag-{_digest(str(self._folder))}-" if url else "graphrag-"

    def _name(self, kind: str, model: str) -> str:
        return f"{self._prefix}{kind}-{_digest(model)}"

    @contextmanager
    def _open(self) -> Iterator[Any]:
        """The shared client, one caller at a time. Every failure is a ``VectorStoreError``."""
        with _LOCK:
            try:
                yield self._client()
            except VectorStoreError:
                raise
            except Exception as exc:
                raise VectorStoreError(f"Qdrant failed: {exc}") from exc

    def _client(self) -> Any:
        key = self._url or str(self._folder)
        if key not in _clients:
            try:
                from qdrant_client import QdrantClient
            except ImportError as exc:
                raise VectorStoreError(
                    "the qdrant backend needs qdrant-client: install the 'qdrant' extra"
                ) from exc
            _clients[key] = (
                QdrantClient(url=self._url)
                if self._url
                else QdrantClient(path=key, force_disable_check_same_thread=True)
            )
        return _clients[key]

    def hashes(self, kind: str, model: str) -> dict[str, str]:
        with self._open() as client:
            records = _records(client, self._name(kind, model))
        return {r.payload["id"]: r.payload["hash"] for r in records}

    def vectors(self, kind: str, model: str) -> tuple[list[str], list[str], np.ndarray]:
        with self._open() as client:
            records = _records(client, self._name(kind, model), with_vectors=True)
        if not records:
            return [], [], np.zeros((0, 0), dtype=np.float32)
        return (
            [r.payload["id"] for r in records],
            [r.payload["hash"] for r in records],
            np.asarray([r.vector for r in records], dtype=np.float32),
        )

    def replace(
        self, kind: str, model: str, ids: list[str], hashes: list[str], vectors: np.ndarray
    ) -> None:
        """Make the collection hold exactly these items. Unchanged ones are not rewritten."""
        name = self._name(kind, model)
        with self._open() as client:
            from qdrant_client import models

            for other in client.get_collections().collections:  # another model's vectors
                if other.name.startswith(f"{self._prefix}{kind}-") and other.name != name:
                    client.delete_collection(other.name)
            size = vectors.shape[1] if ids else 0
            if client.collection_exists(name) and (
                not ids or client.get_collection(name).config.params.vectors.size != size
            ):
                client.delete_collection(name)
            if not ids:
                return
            if not client.collection_exists(name):
                client.create_collection(
                    name,
                    vectors_config=models.VectorParams(size=size, distance=models.Distance.DOT),
                )
            stored = {r.payload["id"]: r.payload["hash"] for r in _records(client, name)}
            gone: list[int | str | uuid.UUID] = [_point(i) for i in stored.keys() - set(ids)]
            if gone:
                client.delete(name, models.PointIdsList(points=gone))
            changed = [n for n, i in enumerate(ids) if stored.get(i) != hashes[n]]
            for start in range(0, len(changed), _BATCH):
                client.upsert(
                    name,
                    [
                        models.PointStruct(
                            id=_point(ids[n]),
                            vector=vectors[n].tolist(),
                            payload={"id": ids[n], "hash": hashes[n]},
                        )
                        for n in changed[start : start + _BATCH]
                    ],
                )

    def search(self, kind: str, model: str, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        name = self._name(kind, model)
        with self._open() as client:
            if k < 1 or not client.collection_exists(name):
                return []
            total = client.count(name).count
            if not total:
                return []
            from qdrant_client import models

            hits = client.query_points(
                name,
                query=np.asarray(query, dtype=np.float32).tolist(),
                limit=min(k, total),
                # Embedded mode is always exact and warns if asked.
                search_params=models.SearchParams(exact=True) if self._url else None,
            ).points
        scored = [(str(h.payload["id"]), float(h.score)) for h in hits if h.score > 0]
        return sorted(scored, key=lambda hit: (-hit[1], hit[0]))
