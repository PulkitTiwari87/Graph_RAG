"""Embeddings, vectors, rule extraction, resolution, graph, retrieval, answers and their API."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from graphrag.config import Settings
from graphrag.embeddings import HashingEmbedder
from graphrag.extraction.extractor import extract_text
from graphrag.extraction.rules import RuleExtractor
from graphrag.ingestion.pipeline import run_ingest
from graphrag.llm.factory import build_extraction_client
from graphrag.vector import NumpyVectorStore, sync

COMPANY = (
    "Lumen Robotics was founded in Tallinn by Mara Velling and Teodor Kask. "
    "The company builds warehouse robots. Velling serves as chief executive."
)

# --- embeddings and vectors ------------------------------------------------------------------


def test_hashing_embedder_ranks_shared_words_above_unrelated_text() -> None:
    query, near, far, empty = HashingEmbedder().embed(
        ["heated lens housing", "a heated housing for the lens", "quarterly revenue", ""]
    )

    assert np.isclose(np.linalg.norm(query), 1.0)
    assert query @ near > 0.5 > query @ far
    assert not empty.any()


def test_sync_embeds_active_chunks_once_and_drops_superseded_ones(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    store, embedder = NumpyVectorStore(settings.vector_path), HashingEmbedder()
    run_ingest(conn, settings, source_name="a.txt", raw_bytes=b"Old wording about frost.")

    assert sync(conn, store, embedder)["chunk"] == 1
    assert sync(conn, store, embedder)["chunk"] == 0  # cached by content hash
    old = set(store.hashes("chunk", embedder.model))

    run_ingest(conn, settings, source_name="a.txt", raw_bytes=b"New wording about turbines.")
    sync(conn, store, embedder)

    current = set(store.hashes("chunk", embedder.model))
    assert len(current) == 1 and not current & old
    assert store.hashes("chunk", "another-model") == {}  # models are never mixed
    hit = store.search("chunk", embedder.model, embedder.embed(["turbines"])[0], 3)
    assert [i for i, _ in hit] == list(current)


def test_the_store_searches_nothing_without_complaint(tmp_path: Path) -> None:
    assert NumpyVectorStore(tmp_path).search("chunk", "m", np.ones(4), 3) == []


# --- rule extraction -------------------------------------------------------------------------


def test_rules_find_proper_names_and_link_those_sharing_a_sentence(settings: Settings) -> None:
    rules = settings.model_copy(update={"extractor": "rules"})
    client = build_extraction_client(rules)

    found = extract_text(client, COMPANY, chunk_id="c1")

    assert isinstance(client, RuleExtractor)
    names = {e.name: e.type for e in found.entities}
    assert names["Lumen Robotics"] == "organization"
    assert names["Mara Velling"] == "person"
    assert {"Tallinn", "Teodor Kask", "Velling"} <= set(names)
    assert not {"The", "The company"} & set(names)
    link = next(r for r in found.relationships if r.target == "Tallinn")
    assert link.type == "CO_OCCURS" and "founded in Tallinn" in link.supporting_text
