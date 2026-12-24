"""The Qdrant store behaves like the numpy store. Runs against the embedded mode: no server."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from graphrag.api.app import create_app
from graphrag.config import Settings
from graphrag.embeddings import HashingEmbedder
from graphrag.ingestion.pipeline import run_ingest
from graphrag.qdrant_store import QdrantVectorStore, close_all
from graphrag.vector import NumpyVectorStore, VectorStore, VectorStoreError, build_store, sync

qdrant_client = pytest.importorskip("qdrant_client")

UPLOAD = {"file": ("a.txt", b"Frost damaged the turbine blades.", "text/plain")}
ASK = {"question": "turbine frost", "strategy": "vector", "answer": False}


@pytest.fixture(autouse=True)
def closed_afterwards() -> Iterator[None]:
    yield
    close_all()


@pytest.fixture(params=["numpy", "qdrant"])
def store(request: pytest.FixtureRequest, settings: Settings) -> VectorStore:
    return build_store(settings.model_copy(update={"vector_backend": request.param}))


def _unit(*values: float) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def test_the_backend_setting_chooses_the_store(settings: Settings) -> None:
    chosen = settings.model_copy(update={"vector_backend": "qdrant"})

    assert isinstance(build_store(settings), NumpyVectorStore)
    assert isinstance(build_store(chosen), QdrantVectorStore)


def test_search_ranks_by_similarity_and_leaves_out_the_opposite(store: VectorStore) -> None:
    vectors = np.vstack([_unit(1, 0), _unit(1, 1), _unit(-1, 0)])
    store.replace("chunk", "m", ["near", "far", "opposite"], ["1", "2", "3"], vectors)

    hits = store.search("chunk", "m", _unit(1, 0), 1_000_000)

    assert [i for i, _ in hits] == ["near", "far"]
    assert hits[0][1] == pytest.approx(1.0) and hits[1][1] == pytest.approx(0.7071, abs=1e-4)
    assert [i for i, _ in store.search("chunk", "m", _unit(1, 0), 1)] == ["near"]


def test_what_is_stored_can_be_read_back(store: VectorStore) -> None:
    store.replace("chunk", "m", ["a", "b"], ["h1", "h2"], np.eye(2, dtype=np.float32))

    ids, hashes, matrix = store.vectors("chunk", "m")

    assert store.hashes("chunk", "m") == {"a": "h1", "b": "h2"}
    assert matrix.dtype == np.float32 and hashes[ids.index("b")] == "h2"
    assert np.allclose(matrix[ids.index("b")], [0, 1])


def test_replacing_drops_what_left_and_models_never_mix(store: VectorStore) -> None:
    both = np.eye(2, dtype=np.float32)
    store.replace("chunk", "m", ["a", "b"], ["1", "2"], both)
    store.replace("chunk", "m", ["b"], ["2"], both[1:])

    assert store.hashes("chunk", "m") == {"b": "2"}
    assert store.hashes("chunk", "other") == {}
    assert store.search("chunk", "other", _unit(0, 1), 3) == []

    store.replace("chunk", "other", ["c"], ["3"], np.eye(3, dtype=np.float32)[:1])
    assert store.hashes("chunk", "m") == {}

    store.replace("chunk", "other", [], [], np.zeros((0, 0), dtype=np.float32))
    assert store.search("chunk", "other", np.ones(3, dtype=np.float32), 3) == []


def test_an_empty_store_searches_nothing(store: VectorStore) -> None:
    assert store.search("chunk", "m", np.ones(4, dtype=np.float32), 3) == []
    assert store.hashes("chunk", "m") == {}
    assert store.vectors("chunk", "m")[0] == []


def test_sync_through_either_store_gives_the_same_answers(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    documents = {
        "a.txt": "Frost damaged the turbine blades.",
        "b.txt": "The harbour freight schedule changed.",
        "c.txt": "Turbine repairs were scheduled after the frost.",
    }
    for name, text in documents.items():
        run_ingest(conn, settings, source_name=name, raw_bytes=text.encode())
    embedder = HashingEmbedder()
    plain = build_store(settings)
    qdrant = build_store(settings.model_copy(update={"vector_backend": "qdrant"}))

    assert sync(conn, plain, embedder) == sync(conn, qdrant, embedder)
    query = embedder.embed(["turbine blades frost"])[0]
    expected = plain.search("chunk", embedder.model, query, 3)
    got = qdrant.search("chunk", embedder.model, query, 3)

    assert len(expected) >= 2 and [i for i, _ in got] == [i for i, _ in expected]
    assert np.allclose([s for _, s in got], [s for _, s in expected])
    assert sync(conn, qdrant, embedder)["chunk"] == 0


def test_data_survives_closing_and_reopening(settings: Settings) -> None:
    folder = settings.vector_path / "qdrant"
    QdrantVectorStore(folder).replace("chunk", "m", ["a"], ["h"], _unit(1, 0)[None, :])
    close_all()

    assert QdrantVectorStore(folder).hashes("chunk", "m") == {"a": "h"}


def test_a_folder_someone_else_holds_is_a_clear_error(settings: Settings) -> None:
    folder = settings.vector_path / "qdrant"
    other = qdrant_client.QdrantClient(path=str(folder))
    try:
        with pytest.raises(VectorStoreError, match="Qdrant"):
            QdrantVectorStore(folder).hashes("chunk", "m")
    finally:
        other.close()


def test_the_app_ingests_and_searches_with_qdrant(settings: Settings) -> None:
    chosen = settings.model_copy(
        update={"vector_backend": "qdrant", "embedding_provider": "hashing", "llm_provider": "none"}
    )
    with TestClient(create_app(chosen)) as app:
        app.post("/api/documents/upload", files=UPLOAD)
        reply = app.post("/api/graphrag/query", json=ASK)

    assert reply.status_code == 200
    assert reply.json()["sources"][0]["source_name"] == "uploads/a.txt"
    assert (chosen.vector_path / "qdrant").is_dir()
    assert not list(chosen.vector_path.glob("*.npz"))


def test_a_broken_store_is_a_503_and_does_not_lose_an_upload(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken:
        def __getattr__(self, name: str):
            def fail(*args: object, **kwargs: object):
                raise VectorStoreError("Qdrant failed: connection refused")

            return fail

    monkeypatch.setattr("graphrag.graph.build_store", lambda _: Broken())
    monkeypatch.setattr("graphrag.api.routes_knowledge.build_store", lambda _: Broken())
    chosen = settings.model_copy(update={"embedding_provider": "hashing", "llm_provider": "none"})
    with TestClient(create_app(chosen)) as app:
        uploaded = app.post("/api/documents/upload", files=UPLOAD)
        reply = app.post("/api/graphrag/query", json=ASK)

    assert uploaded.status_code == 200
    assert reply.status_code == 503 and "connection refused" in reply.text
