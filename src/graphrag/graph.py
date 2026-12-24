"""The knowledge graph: build from candidates, read with provenance, PageRank, communities.

The graph is derived data. ``build_graph`` recreates it from the candidates of the chunks that are
live now, in one transaction, so a re-ingested document cannot leave stale facts behind. Ids are
derived from names, so they stay the same from one build to the next. What a person decided about
merges, and summaries already paid for, live in their own tables and survive rebuilds.

ponytail: a full rebuild is O(corpus). Make it per-document when a build takes more than a second
or two; the tables do not change.
"""

from __future__ import annotations

import logging
import sqlite3
import uuid
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import networkx as nx
import numpy as np

from graphrag.config import Settings
from graphrag.embeddings import EmbeddingError, build_embedder
from graphrag.extraction.extractor import extract_document
from graphrag.ingestion.pipeline import run_ingest
from graphrag.llm.factory import build_extraction_client
from graphrag.resolution import Mention, normalise, resolve
from graphrag.vector import VectorStoreError, build_store, sync

log = logging.getLogger("graphrag.graph")

_NAMESPACE = uuid.UUID("5f0c2a1e-7d0b-4c2a-9a1a-6b8f1d2e3c4a")
#: Below this many entities community detection says little, so it is skipped (D7).
MIN_ENTITIES_FOR_COMMUNITIES = 30
MAX_COMMUNITY = 15
MAX_WEIGHT = 5
_UNDIRECTED = frozenset({"CO_OCCURS", "RELATED_TO"})
_SYNONYMS = {
    "WORKS_AT": "WORKS_FOR",
    "EMPLOYED_BY": "WORKS_FOR",
    "CREATED": "DEVELOPED",
    "BUILT": "DEVELOPED",
    "BUILDS": "DEVELOPED",
    "UTILIZES": "USES",
    "USE": "USES",
    "ADOPTED": "USES",
}
#: Passive forms: same relation read the other way round.
_REVERSED = {"DEVELOPED_BY": "DEVELOPED", "FOUNDED_BY": "FOUNDED", "USED_BY": "USES"}
_LIVE = (
    " JOIN chunks c ON c.id = x.chunk_id JOIN documents d ON d.id = c.document_id"
    " WHERE d.status = 'active' AND c.superseded = 0"
)


def stable_id(*parts: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, "|".join(parts)))


def relation_type(raw: str) -> tuple[str, bool]:
    """``(UPPER_SNAKE type, whether source and target must swap)``."""
    name = "_".join("".join(ch if ch.isalnum() else " " for ch in raw.upper()).split())
    name = name or "RELATED_TO"
    if name in _REVERSED:
        return _REVERSED[name], True
    return _SYNONYMS.get(name, name), False


def overrides(conn: sqlite3.Connection) -> dict[frozenset[str], bool]:
    rows = conn.execute("SELECT name_a, name_b, merge FROM merge_overrides")
    return {frozenset((r["name_a"], r["name_b"])): bool(r["merge"]) for r in rows}


def set_override(conn: sqlite3.Connection, a: str, b: str, *, merge: bool) -> None:
    """Record "these are / are not the same". Undoing a manual merge just forgets it."""
    first, second = sorted((normalise(a), normalise(b)))
    stored = conn.execute(
        "SELECT merge FROM merge_overrides WHERE name_a = ? AND name_b = ?", (first, second)
    ).fetchone()
    if not merge and stored is not None and stored["merge"]:
        conn.execute(
            "DELETE FROM merge_overrides WHERE name_a = ? AND name_b = ?", (first, second)
        )
        return
    conn.execute(
        "INSERT OR REPLACE INTO merge_overrides VALUES (?, ?, ?, ?)",
        (first, second, int(merge), datetime.now(UTC).isoformat()),
    )


def build_graph(
    conn: sqlite3.Connection, *, adjudicate: Callable[[str, str], bool] | None = None
) -> dict[str, int]:
    """Recreate the graph from live candidates. Commits."""
    conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    mentions = [
        Mention(
            r["name"], r["type"].casefold(), r["description"], r["confidence"],
            r["chunk_id"], r["document_id"],
        )
        for r in conn.execute(
            "SELECT x.name, x.type, x.description, x.confidence, x.chunk_id, c.document_id"
            " FROM entity_candidates x" + _LIVE + " ORDER BY d.source_name, c.ordinal, x.rowid"
        )
    ]
    relations = conn.execute(
        "SELECT x.source, x.target, x.type, x.description, x.supporting_text, x.confidence,"
        " x.chunk_id, c.document_id FROM relationship_candidates x"
        + _LIVE
        + " ORDER BY d.source_name, c.ordinal, x.rowid"
    ).fetchall()
    # A relationship may name an end the extractor did not list; it still gets provenance.
    listed = {normalise(m.name) for m in mentions}
    for r in relations:
        for name in (r["source"], r["target"]):
            if normalise(name) not in listed:
                mentions.append(
                    Mention(name, "concept", "", r["confidence"], r["chunk_id"], r["document_id"])
                )

    clusters, merges = resolve(mentions, overrides=overrides(conn), adjudicate=adjudicate)

    conn.execute("DELETE FROM communities")
    conn.execute("DELETE FROM entities")  # aliases, mentions, relationships and evidence cascade
    conn.execute("DELETE FROM merge_log")
    now = datetime.now(UTC).isoformat()
    conn.executemany(
        "INSERT INTO merge_log VALUES (?, ?, ?, ?, ?)",
        [(m.kept, m.merged, m.reason, m.score, now) for m in merges],
    )
    #: (chunk, normalised surface) -> entity, so two entities sharing a name stay apart.
    in_chunk: dict[tuple[str, str], str] = {}
    by_name: dict[str, str] = {}
    for cluster in clusters:
        entity_id = stable_id(normalise(cluster.canonical_name), cluster.type)
        conn.execute(
            "INSERT OR IGNORE INTO entities VALUES (?, ?, ?, ?, ?, ?)",
            (
                entity_id,
                cluster.canonical_name,
                normalise(cluster.canonical_name),
                cluster.type,
                max((m.description for m in cluster.mentions), key=len),
                max(m.confidence for m in cluster.mentions),
            ),
        )
        surfaces = sorted({m.name for m in cluster.mentions})
        conn.executemany(
            "INSERT INTO entity_aliases VALUES (?, ?, ?)",
            [(entity_id, s, normalise(s)) for s in surfaces],
        )
        seen: set[tuple[str, str]] = set()
        for m in cluster.mentions:
            in_chunk[m.chunk_id, normalise(m.name)] = entity_id
            by_name.setdefault(normalise(m.name), entity_id)
            if (m.chunk_id, m.name) not in seen:
                seen.add((m.chunk_id, m.name))
                conn.execute(
                    "INSERT INTO entity_mentions VALUES (?, ?, ?, ?, ?)",
                    (entity_id, m.chunk_id, m.document_id, m.name, m.confidence),
                )

    edges: defaultdict[tuple[str, str, str], list[sqlite3.Row]] = defaultdict(list)
    for r in relations:
        ends = []
        for name in (r["source"], r["target"]):
            key = normalise(name)
            ends.append(in_chunk.get((r["chunk_id"], key)) or by_name.get(key))
        source, target = ends
        if source is None or target is None or source == target:
            continue
        kind, swap = relation_type(r["type"])
        if swap or (kind in _UNDIRECTED and source > target):
            source, target = target, source
        edges[source, kind, target].append(r)
    for (source, kind, target), rows in edges.items():
        relationship_id = stable_id(source, kind, target)
        evidence = {(r["chunk_id"], r["supporting_text"]): r for r in rows}
        conn.execute(
            "INSERT INTO relationships VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                relationship_id,
                source,
                target,
                kind,
                max((r["description"] for r in rows), key=len),
                min(len(evidence), MAX_WEIGHT),
                max(r["confidence"] for r in rows),
            ),
        )
        conn.executemany(
            "INSERT INTO relationship_evidence VALUES (?, ?, ?, ?, ?)",
            [
                (relationship_id, r["chunk_id"], r["document_id"], text, r["confidence"])
                for (_, text), r in evidence.items()
            ],
        )
    communities = _store_communities(conn)
    conn.commit()
    return {
        "entities": conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0],
        "relationships": len(edges),
        "merges": len(merges),
        "communities": communities,
    }


# --- algorithms -------------------------------------------------------------------------------


def projection(conn: sqlite3.Connection) -> nx.Graph:
    """Undirected, weighted: what traversal, PageRank and Leiden run on."""
    graph = nx.Graph()
    graph.add_nodes_from(
        r["id"] for r in conn.execute("SELECT id FROM entities ORDER BY id")
    )
    for r in conn.execute(
        "SELECT source_id, target_id, weight * confidence AS w FROM relationships ORDER BY id"
    ):
        previous = graph.get_edge_data(r["source_id"], r["target_id"], {}).get("weight", 0.0)
        graph.add_edge(r["source_id"], r["target_id"], weight=previous + r["w"])
    return graph


def pagerank(
    graph: nx.Graph, seeds: list[str], *, alpha: float = 0.85, iterations: int = 60
) -> dict[str, float]:
    """Personalised PageRank by power iteration (``nx.pagerank`` needs scipy). Deterministic."""
    nodes = sorted(graph.nodes)
    index = {node: i for i, node in enumerate(nodes)}
    restart = np.zeros(len(nodes))
    for seed in seeds:
        if seed in index:
            restart[index[seed]] = 1.0
    if not restart.any():
        return {}
    restart /= restart.sum()
    edges = [(index[a], index[b], w) for a, b, w in graph.edges(data="weight", default=1.0)]
    both = edges + [(b, a, w) for a, b, w in edges]
    sources = np.array([e[0] for e in both], dtype=int)
    targets = np.array([e[1] for e in both], dtype=int)
    weights = np.array([e[2] for e in both], dtype=float)
    out = np.zeros(len(nodes))
    np.add.at(out, sources, weights)
    scores = restart.copy()
    for _ in range(iterations):
        flow = np.zeros(len(nodes))
        np.add.at(flow, targets, scores[sources] * weights / out[sources])
        dangling = scores[out == 0].sum()
        scores = alpha * (flow + dangling * restart) + (1 - alpha) * restart
    return {node: float(scores[index[node]]) for node in nodes}


def detect_communities(
    graph: nx.Graph, *, seed: int = 42, max_size: int = MAX_COMMUNITY
) -> list[tuple[int, int | None, list[str]]]:
    """``(level, parent index, members)``. Large communities are split again one level down."""
    # Leiden sees numbers, not names: Python orders sets of strings differently in every process,
    # which would change the result despite the seed.
    names = sorted(graph.nodes)
    number = {name: i for i, name in enumerate(names)}
    numbered = nx.Graph()
    numbered.add_nodes_from(range(len(names)))
    numbered.add_edges_from(
        sorted(
            (*sorted((number[a], number[b])), {"weight": w})
            for a, b, w in graph.edges(data="weight", default=1.0)
        )
    )
    found: list[tuple[int, int | None, list[int]]] = []

    def split(subgraph: nx.Graph, level: int, parent: int | None) -> None:
        # metric="modularity": the default, cpm, fragments badly (D7).
        parts = nx.community.leiden_communities(
            subgraph, weight="weight", metric="modularity", seed=seed
        )
        for part in sorted((sorted(p) for p in parts), key=lambda p: (-len(p), p)):
            if len(part) < 2:
                continue
            found.append((level, parent, part))
            if len(part) > max_size and len(part) < subgraph.number_of_nodes():
                split(numbered.subgraph(part).copy(), level + 1, len(found) - 1)

    if graph.number_of_nodes() >= MIN_ENTITIES_FOR_COMMUNITIES and graph.number_of_edges():
        split(numbered, 0, None)
    return [(level, parent, [names[i] for i in part]) for level, parent, part in found]


def _store_communities(conn: sqlite3.Connection) -> int:
    graph = projection(conn)
    names = {r["id"]: r["canonical_name"] for r in conn.execute("SELECT * FROM entities")}
    # Read once: a query per pair of members takes minutes on a book-sized graph.
    links: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in conn.execute("SELECT source_id, target_id, type FROM relationships ORDER BY id"):
        links[r["source_id"]].append((r["target_id"], r["type"]))
    ids: list[str] = []
    for level, parent, members in detect_communities(graph):
        community_id = stable_id("community", str(level), *members)
        ids.append(community_id)
        top = sorted(members, key=lambda m: (-graph.degree(m, weight="weight"), names[m]))
        cached = conn.execute(
            "SELECT title, summary FROM community_summaries WHERE community_id = ?",
            (community_id,),
        ).fetchone()
        if cached:
            title, summary, status = cached["title"], cached["summary"], "llm"
        else:
            # Not a written summary: a listing of the facts, which is enough to search.
            title = ", ".join(names[m] for m in top[:3])
            inside = set(members)
            facts = [
                f"{names[a]} {kind.replace('_', ' ').lower()} {names[b]}"
                for a in top
                for b, kind in sorted(links[a])
                if b in inside and a != b
            ]
            summary = f"{', '.join(names[m] for m in top)}. {'; '.join(facts[:20])}"
            status = "facts"
        conn.execute(
            "INSERT OR IGNORE INTO communities VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                community_id,
                level,
                None if parent is None else ids[parent],
                title,
                summary,
                len(members),
                status,
            ),
        )
        conn.executemany(
            "INSERT INTO community_members VALUES (?, ?)", [(community_id, m) for m in members]
        )
    return len(ids)


def refresh_index(
    conn: sqlite3.Connection, settings: Settings, *, rebuild: bool = True
) -> dict[str, int]:
    """Bring the graph (if asked) and the vectors in step with the database."""
    stats = build_graph(conn) if rebuild else {}
    try:
        embedder = build_embedder(settings)
    except EmbeddingError as exc:
        log.info("vectors not updated: %s", exc)
        return stats
    try:
        sync(conn, build_store(settings), embedder, batch_size=settings.embedding_batch_size)
    except VectorStoreError as exc:  # the database is saved; the next sync catches up
        log.warning("vectors not updated: %s", exc)
    return stats


def index_documents(
    conn: sqlite3.Connection, settings: Settings, documents: dict[str, str]
) -> dict[str, int]:
    """Ingest, extract with the configured extractor, build the graph and embed, in one go."""
    client = build_extraction_client(settings)
    for name, text in documents.items():
        result = run_ingest(conn, settings, source_name=name, raw_bytes=text.encode("utf-8"))
        extract_document(conn, client, result.document.id)
    return refresh_index(conn, settings)


# --- reads with provenance --------------------------------------------------------------------


def evidence_for(conn: sqlite3.Connection, relationship_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT e.chunk_id, e.document_id, d.source_name, e.supporting_text, e.confidence,"
        " c.text AS chunk_text FROM relationship_evidence e JOIN chunks c ON c.id = e.chunk_id"
        " JOIN documents d ON d.id = e.document_id WHERE e.relationship_id = ?",
        (relationship_id,),
    )
    return [dict(r) for r in rows]


def mentions_of(conn: sqlite3.Connection, entity_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT m.chunk_id, m.document_id, d.source_name, m.surface, m.confidence,"
        " c.text AS chunk_text FROM entity_mentions m JOIN chunks c ON c.id = m.chunk_id"
        " JOIN documents d ON d.id = m.document_id WHERE m.entity_id = ?",
        (entity_id,),
    )
    return [dict(r) for r in rows]


def list_entities(
    conn: sqlite3.Connection,
    *,
    q: str = "",
    entity_type: str = "",
    ids: list[str] | None = None,
    limit: int = 100,
    offset: int = 0,
    include_evidence: bool = False,
) -> list[dict[str, Any]]:
    where, params = ["1 = 1"], []
    if q:
        where.append(
            "id IN (SELECT entity_id FROM entity_aliases WHERE instr(normalized_alias, ?) > 0)"
        )
        params.append(normalise(q))
    if entity_type:
        where.append("type = ?")
        params.append(entity_type)
    if ids is not None:
        where.append(f"id IN ({','.join('?' * len(ids))})")
        params += ids
    rows = conn.execute(
        f"SELECT * FROM entities WHERE {' AND '.join(where)}"
        " ORDER BY canonical_name, id LIMIT ? OFFSET ?",
        (*params, limit, offset),
    ).fetchall()
    result = []
    for row in rows:
        entity = dict(row)
        entity["aliases"] = [
            a["alias"]
            for a in conn.execute(
                "SELECT alias FROM entity_aliases WHERE entity_id = ? ORDER BY alias", (row["id"],)
            )
        ]
        if include_evidence:
            entity["evidence"] = mentions_of(conn, row["id"])
        result.append(entity)
    return result


def list_relationships(
    conn: sqlite3.Connection,
    *,
    entity_id: str = "",
    kind: str = "",
    ids: list[str] | None = None,
    limit: int = 200,
    offset: int = 0,
    include_evidence: bool = False,
) -> list[dict[str, Any]]:
    where, params = ["1 = 1"], []
    if entity_id:
        where.append("(r.source_id = ? OR r.target_id = ?)")
        params += [entity_id, entity_id]
    if kind:
        where.append("r.type = ?")
        params.append(kind)
    if ids is not None:
        where.append(f"r.id IN ({','.join('?' * len(ids))})")
        params += ids
    rows = conn.execute(
        "SELECT r.*, s.canonical_name AS source, t.canonical_name AS target FROM relationships r"
        " JOIN entities s ON s.id = r.source_id JOIN entities t ON t.id = r.target_id"
        f" WHERE {' AND '.join(where)} ORDER BY r.weight DESC, r.id LIMIT ? OFFSET ?",
        (*params, limit, offset),
    ).fetchall()
    result = [dict(r) for r in rows]
    if include_evidence:
        for relationship in result:
            relationship["evidence"] = evidence_for(conn, relationship["id"])
    return result


def subgraph(
    conn: sqlite3.Connection, *, center: str = "", depth: int = 1, limit: int = 200
) -> dict[str, Any]:
    """Nodes and edges for the graph view: a neighbourhood, or the best-connected nodes."""
    graph = projection(conn)
    if center:
        keep = (
            list(nx.single_source_shortest_path_length(graph, center, cutoff=depth))
            if center in graph
            else []
        )
    else:
        keep = sorted(graph.nodes, key=lambda n: (-graph.degree(n), n))
    keep = keep[:limit]
    nodes = list_entities(conn, ids=keep, limit=limit) if keep else []
    membership = {
        r["entity_id"]: r["community_id"]
        for r in conn.execute(
            "SELECT m.entity_id, m.community_id FROM community_members m"
            " JOIN communities c ON c.id = m.community_id WHERE c.level = 0"
        )
    }
    for node in nodes:
        node["community"] = membership.get(node["id"])
        node["degree"] = graph.degree(node["id"])
    shown = set(keep)
    edges = [
        dict(r)
        for r in conn.execute("SELECT * FROM relationships ORDER BY id")
        if r["source_id"] in shown and r["target_id"] in shown
    ]
    return {"nodes": nodes, "edges": edges, "total_entities": graph.number_of_nodes()}
