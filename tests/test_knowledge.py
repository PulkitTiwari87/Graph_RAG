"""Embeddings, vectors, rule extraction, resolution, graph, retrieval, answers and their API."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import networkx as nx
import numpy as np

from graphrag.config import Settings
from graphrag.embeddings import HashingEmbedder
from graphrag.extraction.extractor import extract_document, extract_text
from graphrag.extraction.rules import RuleExtractor
from graphrag.graph import (
    build_graph,
    detect_communities,
    list_entities,
    list_relationships,
    pagerank,
    set_override,
)
from graphrag.ingestion.pipeline import run_ingest
from graphrag.llm.factory import build_extraction_client
from graphrag.resolution import Mention, resolve
from graphrag.vector import NumpyVectorStore, sync

COMPANY = (
    "Lumen Robotics was founded in Tallinn by Mara Velling and Teodor Kask. "
    "The company builds warehouse robots. Velling serves as chief executive."
)

def _corpus(conn: sqlite3.Connection, settings: Settings, documents: dict[str, str]) -> None:
    """Ingest, extract with the rules, and build the graph."""
    for name, text in documents.items():
        result = run_ingest(conn, settings, source_name=name, raw_bytes=text.encode())
        extract_document(conn, RuleExtractor(), result.document.id)
    build_graph(conn)


def _names(conn: sqlite3.Connection) -> list[str]:
    return [e["canonical_name"] for e in list_entities(conn)]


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


# --- resolution and graph --------------------------------------------------------------------


def _mention(name: str, kind: str = "concept", chunk: str = "c") -> Mention:
    return Mention(name, kind, "", 0.5, chunk, "d")


def test_a_surname_joins_its_full_name_but_an_ambiguous_word_does_not() -> None:
    names = ["Teodor Kask", "Kask", "Baltic Freight Group", "Baltic Science Fund", "Baltic"]

    clusters, merges = resolve([_mention(n) for n in names])

    grouped = sorted(sorted(c.names) for c in clusters)
    assert ["kask", "teodor kask"] in grouped and ["baltic"] in grouped
    assert [m.reason for m in merges] == ["part of a longer name"]


def test_one_name_with_two_concrete_types_stays_two_entities() -> None:
    clusters, _ = resolve([_mention("Mercury", "product"), _mention("Mercury", "location")])

    assert sorted(c.type for c in clusters) == ["location", "product"]


def test_a_person_can_merge_and_undo(conn: sqlite3.Connection, settings: Settings) -> None:
    _corpus(conn, settings, {"a.txt": "Harbor Ventures backs Lumen Robotics."})
    before = _names(conn)

    set_override(conn, "Harbor Ventures", "Lumen Robotics", merge=True)
    build_graph(conn)
    assert len(_names(conn)) == len(before) - 1
    set_override(conn, "Harbor Ventures", "Lumen Robotics", merge=False)
    build_graph(conn)

    assert _names(conn) == before


def test_every_edge_traces_to_a_chunk_and_reingest_removes_stale_facts(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    _corpus(conn, settings, {"a.txt": COMPANY, "b.txt": "Anna Kivi chairs Northgate Institute."})
    for edge in list_relationships(conn, include_evidence=True):
        assert edge["evidence"] and edge["evidence"][0]["chunk_text"]

    _corpus(conn, settings, {"a.txt": "Priya Raman joined Virtus Optics."})

    names = _names(conn)
    assert "Priya Raman" in names and "Anna Kivi" in names
    assert "Mara Velling" not in names  # the old version's facts are gone


def test_pagerank_favours_neighbours_of_the_seed_and_is_deterministic() -> None:
    graph = nx.Graph([("a", "b"), ("b", "c"), ("c", "d"), ("x", "y")])

    scores = pagerank(graph, ["a"])

    assert scores == pagerank(graph, ["a"])
    assert scores["b"] > scores["d"] > scores["x"] == 0
    assert np.isclose(sum(scores.values()), 1.0)
    assert pagerank(graph, ["nobody"]) == {}


def test_communities_are_connected_repeatable_and_skipped_for_tiny_graphs() -> None:
    graph = nx.barbell_graph(20, 0)
    graph = nx.relabel_nodes(graph, {n: f"n{n:02}" for n in graph})

    first = detect_communities(graph)

    assert first == detect_communities(graph)
    assert all(nx.is_connected(graph.subgraph(members)) for _, _, members in first)
    assert len([c for c in first if c[0] == 0]) >= 2
    assert detect_communities(nx.path_graph(5)) == []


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
