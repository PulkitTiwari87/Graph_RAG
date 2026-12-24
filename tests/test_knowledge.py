"""Embeddings, vectors, rule extraction, resolution, graph, retrieval, answers and their API."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
from fastapi.testclient import TestClient
from tests.fake_llm import FakeLLM

from graphrag.__main__ import demo_settings, load_demo
from graphrag.api.app import create_app
from graphrag.config import Settings
from graphrag.embeddings import HashingEmbedder
from graphrag.eval.runner import SYSTEMS, metrics, page_data, run
from graphrag.extraction.extractor import extract_document, extract_text
from graphrag.extraction.rules import RuleExtractor
from graphrag.generation import answer, collect_evidence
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
from graphrag.retrieval import Index, Result, fuse, retrieve, route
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


def test_of_joins_an_institution_name_but_not_a_person_and_their_employer() -> None:
    text = "Ines Halloran of the Northgate Institute studied at the University of Tartu."

    names = {e.name for e in RuleExtractor().extract(text).entities}

    assert names == {"Ines Halloran", "Northgate Institute", "University of Tartu"}


# Found by loading four novels (2026-12-25).


def test_headings_and_everyday_words_are_not_names() -> None:
    text = (
        "CHAPTER III\n\nOh, yes. Well, said Pierre. No answer came. Now Pierre waited.\n"
        "THE END OF THE FIRST EPILOGUE\nMoscow was quiet and the captain said the word captain."
        " Captain!"
    )

    names = {e.name for e in RuleExtractor().extract(text).entities}

    assert names == {"Pierre", "Moscow"}


def test_fuzzy_merging_leaves_single_words_and_numbered_names_alone() -> None:
    names = ["Prince", "Princes", "Henry VII", "Henry VIII", "Baltic Freight Group"]

    clusters, merges = resolve([_mention(n) for n in [*names, "Baltic Freight Grop"]])

    assert [m.reason for m in merges] == ["near-identical spelling"]
    assert len(clusters) == 5


def test_a_hub_entity_does_not_bury_the_passage_the_question_is_about(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    documents = {f"{i:02}.txt": f"Pierre walked through Moscow on day {i}." for i in range(12)}
    documents["zz.txt"] = "Pierre married Helene in the spring."
    _corpus(conn, settings, documents)
    store, embedder = NumpyVectorStore(settings.vector_path), HashingEmbedder()
    sync(conn, store, embedder)

    found = retrieve(Index(conn, store, embedder), "Who married Pierre?", strategy="entity")

    assert _sources(Index(conn, store, embedder), found.fused)[0] == "zz.txt"


def test_accented_names_are_read_whole() -> None:
    names = {e.name for e in RuleExtractor().extract("Natásha Rostóv met Hélène.").entities}

    assert names == {"Natásha Rostóv", "Hélène"}


def test_one_long_document_can_fill_the_whole_result(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    book = " ".join(f"The captain sailed on day {i} across the grey sea." for i in range(400))
    run_ingest(conn, settings, source_name="book.txt", raw_bytes=book.encode())
    run_ingest(conn, settings, source_name="note.txt", raw_bytes=b"A captain lives here.")
    store, embedder = NumpyVectorStore(settings.vector_path), HashingEmbedder()
    sync(conn, store, embedder)
    index = Index(conn, store, embedder)

    found = retrieve(index, "Where did the captain sail?", strategy="vector", top_k=8)

    sources = _sources(index, found.fused)
    assert len(found.fused) == 8
    assert "note.txt" in sources  # other documents still get their place first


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


# --- retrieval and answers -------------------------------------------------------------------

WORLD = {
    "maker.txt": "Lumen Robotics makes the Porter arm. Teodor Kask leads Lumen Robotics.",
    "advisor.txt": "Ines Halloran advised Teodor Kask at Northgate Institute.",
    "wind.txt": "Skerry Cooperative runs turbines near Saaremaa.",
}


def _index(conn: sqlite3.Connection, settings: Settings) -> Index:
    _corpus(conn, settings, WORLD)
    store, embedder = NumpyVectorStore(settings.vector_path), HashingEmbedder()
    sync(conn, store, embedder)
    return Index(conn, store, embedder)


def _sources(index: Index, ranked: list[tuple[str, float]]) -> list[str]:
    return [e.source_name for e in collect_evidence(index.conn, ranked)]


def test_traversal_reaches_a_document_that_shares_no_words_with_the_question(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    index = _index(conn, settings)

    words_only = retrieve(index, "Lumen Robotics", strategy="vector")
    walked = retrieve(index, "Lumen Robotics", strategy="traversal", depth=2)

    assert _sources(index, words_only.fused) == ["maker.txt"]
    assert "advisor.txt" in _sources(index, walked.fused)
    assert "wind.txt" not in _sources(index, walked.fused)


def test_a_question_that_names_nothing_gets_nothing_from_the_graph(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    index = _index(conn, settings)

    for strategy in ("entity", "relationship", "traversal", "ppr", "community"):
        assert retrieve(index, "football championship", strategy=strategy).fused == []


def test_simple_questions_use_vector_search_only(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    index = _index(conn, settings)

    found = retrieve(index, "Where do the turbines run?")

    assert found.plan.question_type == "factual"
    assert list(found.results) == ["vector"]


def test_the_rules_route_by_the_wording() -> None:
    assert route("Compare Ada and Grace", 2).question_type == "comparative"
    assert route("Summarise the main themes", 0).question_type == "global"
    assert route("How is Ada related to Grace?", 2).question_type == "relationship"
    assert route("Who advised the engineer of the Porter arm?", 1).question_type == "multi-hop"
    unsure = route("Ada Grace payroll", 2, FakeLLM([{"question_type": "entity"}]))
    assert (unsure.question_type, unsure.routed_by) == ("entity", "model")


def test_fusion_rewards_what_two_retrievers_agree_on() -> None:
    results = {
        "a": Result([("x", 0.9), ("y", 0.8)]),
        "b": Result([("z", 5.0), ("y", 4.0)]),
    }

    for method in ("rrf", "weighted"):
        assert {c for c, _ in fuse(results, {}, method=method)} == {"x", "y", "z"}
    assert fuse(results, {})[0][0] == "y"


def test_citations_that_were_not_supplied_are_removed(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    index = _index(conn, settings)
    evidence = collect_evidence(conn, retrieve(index, "turbines", strategy="vector").fused)
    reply = {
        "answer": "Skerry runs them.",
        "claims": [
            {"text": "Skerry runs turbines", "evidence_ids": ["E1", "E9"], "kind": "retrieved"},
            {"text": "made up", "evidence_ids": ["E9"], "kind": "retrieved"},
        ],
        "reasoning_summary": "stated",
        "insufficient_evidence": False,
    }

    checked = answer(FakeLLM([reply]), "Who runs turbines?", evidence, [])

    assert [c["evidence_ids"] for c in checked["claims"]] == [["E1"]]
    assert checked["dropped_claims"] == 1 and 0 < checked["confidence"] <= 1
    assert answer(FakeLLM(), "?", [], [])["insufficient_evidence"] is True


def test_the_api_serves_the_graph_and_answers_without_a_model(client: TestClient) -> None:
    upload = client.post("/api/documents/upload", files={"file": ("a.txt", COMPANY.encode())})
    assert upload.status_code == 200

    asked = {"question": "Where was Lumen Robotics founded?", "answer": False}
    found = client.post("/api/graphrag/query", json=asked).json()
    stored = client.get(f"/api/graphrag/retrieval/{found['query_id']}")
    refused = client.post("/api/graphrag/query", json={"question": "Where?"})

    assert stored.status_code == 200 and stored.json()["question"] == found["question"]
    assert refused.status_code == 503 and "query" in refused.json()["error"]["message"]
    assert client.get("/api/graph").json() == {"nodes": [], "edges": [], "total_entities": 0}
    unknown = client.post("/api/graphrag/query", json={"question": "x", "strategy": "?"})
    assert unknown.status_code == 422


def test_an_extraction_job_leaves_the_graph_built(settings: Settings) -> None:
    rules = settings.model_copy(update={"extractor": "rules", "embedding_provider": "hashing"})
    with TestClient(create_app(rules)) as client:
        document = client.post(
            "/api/documents/upload", files={"file": ("a.txt", COMPANY.encode())}
        ).json()["document"]
        job = client.post(f"/api/documents/{document['id']}/extract").json()
        deadline = time.monotonic() + 10
        while job["status"] in ("queued", "running") and time.monotonic() < deadline:
            time.sleep(0.05)
            job = client.get(f"/api/jobs/{job['id']}").json()

        view = client.get("/api/graph").json()
        found = client.post(
            "/api/graphrag/query",
            json={"question": "Who is Mara Velling?", "answer": False},
        ).json()

    assert job["status"] == "done", job
    assert "Mara Velling" in [n["canonical_name"] for n in view["nodes"]] and view["edges"]
    assert "Mara Velling" in [e["name"] for e in found["entities"]]
    assert found["sources"][0]["source_name"] == "uploads/a.txt"


def test_the_demo_loads_the_sample_documents_once_and_serves_the_app(tmp_path: Path) -> None:
    demo = demo_settings().model_copy(update={"data_dir": tmp_path / "demo"})

    assert load_demo(demo) == 12
    assert load_demo(demo) == 12  # a second start does not load them again

    with TestClient(create_app(demo)) as client:
        assert "GraphRAG" in client.get("/app").text
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/api/graph/stats").json()["entities"] >= 30
        assert client.get("/api/graph/communities").json()["communities"]


def test_the_evaluation_scores_every_strategy_and_repeats_exactly() -> None:
    assert metrics(["a", "x", "b"], ["a", "b"])["recall@3"] == 1.0
    assert metrics(["x", "a"], ["a"]) == {
        "recall@3": 1.0,
        "recall@5": 1.0,
        "mrr": 0.5,
        "ndcg@5": 1 / np.log2(3),
    }

    first, second = run(), run()

    for part in ("rule_graph", "hand_graph"):
        assert set(first[part]["systems"]) == set(SYSTEMS)
        for name, scores in first[part]["systems"].items():
            assert 0 <= scores["recall@5"] <= 1, name
            assert scores["recall@5"] == second[part]["systems"][name]["recall@5"], name
    assert first["documents"] == 12 and sum(first["questions"].values()) == 35


def test_the_landing_page_shows_exactly_what_the_evaluation_measures(client: TestClient) -> None:
    page = client.get("/").text
    block = page.split('<script type="application/json" id="evidence">')[1].split("</script>")[0]

    assert json.loads(block) == json.loads(json.dumps(page_data(run())))


def test_communities_are_the_same_in_every_process() -> None:
    """Python orders sets of strings differently in each process; the seed alone is not enough."""
    script = (
        "import networkx as nx; from graphrag.graph import detect_communities;"
        "g = nx.les_miserables_graph(); print(detect_communities(g))"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("1", "2", "3", "4")
    }

    assert len(outputs) == 1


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
