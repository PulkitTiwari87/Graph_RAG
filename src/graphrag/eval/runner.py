"""Compare retrieval strategies on the sample corpus and write the report.

    python -m graphrag.eval.runner            # writes docs/eval/results.json and report.md

Nothing here calls a model. "Word matching" is the hashing embedder, so it stands for keyword
search, not for RAG with a semantic embedding model. Each strategy is run twice over: on the graph
the rule extractor builds, and on a graph built from the hand labels, which shows what the retrieval
design can do when extraction is perfect. The corpus is small and written for this project, so the
numbers describe this set and nothing wider.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sqlite3
import statistics
import tempfile
import time
import tracemalloc
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import networkx as nx

from graphrag.config import Settings
from graphrag.embeddings import Embedder, build_embedder
from graphrag.eval.metrics import Score, score_entities, score_relationships
from graphrag.extraction import extractor
from graphrag.extraction.rules import RuleExtractor
from graphrag.extraction.schema import EntityCandidate, Extraction, RelationshipCandidate
from graphrag.generation import answer, collect_evidence
from graphrag.graph import list_entities, projection, refresh_index
from graphrag.ingestion.pipeline import run_ingest
from graphrag.llm.base import LLMClient, LLMError
from graphrag.llm.factory import build_extraction_client
from graphrag.resolution import normalise
from graphrag.retrieval import Index, retrieve
from graphrag.storage.db import connect, migrate
from graphrag.vector import NumpyVectorStore

log = logging.getLogger("graphrag.eval")

HERE = Path(__file__).parent
CAVEAT = (
    "The extractor's list of organisation words, one of its splitting rules and the router's cue"
    " words were written after the documents and questions, by the same author, so extraction and"
    " routing scores are optimistic."
)
#: Strategy in the report -> strategy in the code.
SYSTEMS = {
    "Word matching only": "vector",
    "Graph: PageRank": "ppr",
    "Graph: traversal": "traversal",
    "Graph: communities": "community",
    "Hybrid (words + graph)": "hybrid",
    "Router picks": "auto",
}


class GoldExtractor(RuleExtractor):
    """Replays the hand labels: what a perfect extractor would have reported."""

    model = "hand-labels"

    def __init__(self, corpus: dict[str, Any]) -> None:
        self._by_text = {d["text"]: d for d in corpus.values()}

    def extract(self, text: str) -> Extraction:
        labels = self._by_text[text]
        names = [entry.split("|")[0] for entry in labels["entities"]]
        return Extraction(
            entities=[EntityCandidate(name=n, type="concept", confidence=1.0) for n in names],
            relationships=[
                RelationshipCandidate(
                    source=a, target=b, type="RELATED_TO", supporting_text=text, confidence=1.0
                )
                for a, b in labels["relationships"]
            ],
        )


def metrics(ranked: list[str], gold: list[str]) -> dict[str, float]:
    """Recall@3, Recall@5, reciprocal rank and NDCG@5 over ranked document names."""
    wanted = set(gold)
    hits = [i for i, name in enumerate(ranked) if name in wanted]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(wanted), 5)))
    return {
        "recall@3": len(wanted & set(ranked[:3])) / len(wanted),
        "recall@5": len(wanted & set(ranked[:5])) / len(wanted),
        "mrr": 1 / (hits[0] + 1) if hits else 0.0,
        "ndcg@5": sum(1 / math.log2(i + 2) for i in hits if i < 5) / ideal,
    }


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return round(statistics.fmean(values), 3) if values else 0.0


def _evaluate(
    corpus: dict[str, Any],
    questions: list[dict[str, Any]],
    client: LLMClient,
    live: Settings | None = None,
) -> dict[str, Any]:
    """Model-free unless ``live`` settings are given; then its embedder is used and every
    question is also answered."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        settings = (
            live.model_copy(update={"data_dir": Path(folder)})
            if live
            else Settings(
                data_dir=Path(folder),
                extractor="rules",
                embedding_provider="hashing",
                llm_provider="none",
                _env_file=None,  # type: ignore[call-arg]
            )
        )
        conn = connect(settings.db_path)
        try:
            migrate(conn)
            tracemalloc.start()
            started = time.perf_counter()
            for name, document in corpus.items():
                result = run_ingest(
                    conn, settings, source_name=name, raw_bytes=document["text"].encode("utf-8")
                )
                extractor.extract_document(conn, client, result.document.id)
            stats = refresh_index(conn, settings)
            build_seconds = time.perf_counter() - started
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()

            names = {
                r["id"]: r["source_name"]
                for r in conn.execute(
                    "SELECT c.id, d.source_name FROM chunks c"
                    " JOIN documents d ON d.id = c.document_id"
                )
            }
            store, embedder = NumpyVectorStore(settings.vector_path), build_embedder(settings)
            systems: dict[str, Any] = {}
            for label, strategy in SYSTEMS.items():
                scored: list[tuple[str, dict[str, float]]] = []
                silent, latencies, rankings = [], [], []
                for item in questions:
                    index = Index(conn, store, embedder)
                    found = retrieve(index, item["q"], strategy=strategy, top_k=5)
                    latencies.append(found.timings_ms["total"])
                    ranked = list(dict.fromkeys(names[c] for c, _ in found.fused))
                    rankings.append(ranked[:3])
                    if item["docs"]:
                        scored.append((item["type"], metrics(ranked, item["docs"])))
                    else:
                        silent.append(not ranked)
                systems[label] = {
                    **{
                        key: _mean(m[key] for _, m in scored)
                        for key in ("recall@3", "recall@5", "mrr", "ndcg@5")
                    },
                    "by_type": {
                        kind: _mean(m["recall@3"] for t, m in scored if t == kind)
                        for kind in dict.fromkeys(t for t, _ in scored)
                    },
                    "unanswerable_returned_nothing": _mean(float(s) for s in silent),
                    "median_ms": round(statistics.median(latencies), 1),
                    "rankings": rankings,
                }
            drawing = _drawing(conn)
            resolution = resolution_scores(conn, corpus)
            answers = (
                _answers(conn, store, embedder, client, questions, names) if live else None
            )
        finally:
            conn.close()
    return {
        "systems": systems,
        "graph": stats,
        "build_seconds": round(build_seconds, 2),
        "build_peak_mb": round(peak / 1_000_000, 1),
        "drawing": drawing,
        "resolution": resolution,
        "answers": answers,
    }


def _answers(
    conn: sqlite3.Connection,
    store: NumpyVectorStore,
    embedder: Embedder,
    client: LLMClient,
    questions: list[dict[str, Any]],
    names: dict[str, str],
) -> dict[str, Any]:
    """Answer every question and check what can be checked by program: did it cite a document that
    holds the answer, and did it decline when none does?"""
    cited_right, answered, refused, failed = [], 0, [], 0
    for item in questions:
        found = retrieve(Index(conn, store, embedder), item["q"], strategy="auto", top_k=5)
        evidence = collect_evidence(conn, found.fused)
        try:
            reply = answer(client, item["q"], evidence, [])
        except LLMError as exc:
            log.warning("question not answered: %s", type(exc).__name__)
            failed += 1
            continue
        if not item["docs"]:
            refused.append(float(reply["insufficient_evidence"]))
            continue
        answered += not reply["insufficient_evidence"]
        used = {i for claim in reply["claims"] for i in claim["evidence_ids"]}
        cited = {e.source_name for e in evidence if e.id in used}
        if cited:
            cited_right.append(len(cited & set(item["docs"])) / len(cited))
    answerable = sum(1 for q in questions if q["docs"])
    return {
        "answerable": answerable,
        "answered": answered,
        "citation_precision": _mean(cited_right),
        "unanswerable_declined": _mean(refused),
        "failed": failed,
    }


def resolution_scores(conn: sqlite3.Connection, corpus: dict[str, Any]) -> dict[str, int]:
    """Were the labelled spellings of one thing joined, and were two different things?"""
    gold = {
        normalise(surface): entry.split("|")[0]
        for document in corpus.values()
        for entry in document["entities"]
        for surface in entry.split("|")
    }
    found: dict[str, set[str]] = {}
    spellings: dict[str, int] = {}
    wrong = 0
    for entity in list_entities(conn, limit=1000):
        known = {normalise(a) for a in entity["aliases"]} & gold.keys()
        wrong += len({gold[s] for s in known}) > 1
        for surface in known:
            found.setdefault(gold[surface], set()).add(entity["id"])
            spellings[gold[surface]] = spellings.get(gold[surface], 0) + 1
    extra = sum(count - 1 for count in spellings.values())
    split = sum(len(entities) - 1 for entities in found.values())
    return {"alternate_spellings": extra, "joined": extra - split, "wrong_merges": wrong}


def _drawing(conn: sqlite3.Connection) -> dict[str, Any]:
    """The graph laid out once, for the picture on the landing page."""
    graph = projection(conn)
    entities = {e["id"]: e for e in list_entities(conn, limit=1000, include_evidence=True)}
    ids = sorted(entities, key=lambda i: entities[i]["canonical_name"])
    ordered = nx.Graph()
    ordered.add_nodes_from(ids)
    ordered.add_edges_from(sorted(sorted(edge) for edge in graph.edges))
    # A faint hub holds the unconnected pieces in, so they do not squeeze the rest into a knot.
    held = ordered.copy()
    held.add_weighted_edges_from([("hub", entity_id, 0.15) for entity_id in ids])
    spots = nx.spring_layout(held, seed=7, k=0.6, iterations=300)
    number = {entity_id: n for n, entity_id in enumerate(ids)}
    return {
        "nodes": [
            {
                "name": entities[i]["canonical_name"],
                "x": round(float(spots[i][0]), 3),
                "y": round(float(spots[i][1]), 3),
                "documents": sorted({m["source_name"] for m in entities[i]["evidence"]}),
            }
            for i in ids
        ],
        "edges": sorted(sorted((number[a], number[b])) for a, b in ordered.edges),
    }


def extraction_scores(
    corpus: dict[str, Any], client: LLMClient | None = None
) -> dict[str, Any]:
    """How much of the hand-labelled entities and relationships an extractor finds."""
    entities, relations = Score(0, 0, 0), Score(0, 0, 0)
    for name, document in corpus.items():
        found = extractor.extract_text(client or RuleExtractor(), document["text"], chunk_id=name)
        gold = [
            {"name": parts[0], "aliases": parts[1:]}
            for parts in (entry.split("|") for entry in document["entities"])
        ]
        entities += score_entities([e.name for e in found.entities], gold)
        relations += score_relationships(
            [(r.source, r.target) for r in found.relationships], gold, document["relationships"]
        )
    return {
        kind: {
            "precision": round(s.precision, 3),
            "recall": round(s.recall, 3),
            "f1": round(s.f1, 3),
        }
        for kind, s in (("entities", entities), ("relationships", relations))
    }


def run() -> dict[str, Any]:
    corpus = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    types = [q["type"] for q in questions]
    return {
        "documents": len(corpus),
        "questions": {kind: types.count(kind) for kind in dict.fromkeys(types)},
        "extraction": extraction_scores(corpus),
        "rule_graph": _evaluate(corpus, questions, RuleExtractor()),
        "hand_graph": _evaluate(corpus, questions, GoldExtractor(corpus)),
    }


def _table(part: dict[str, Any]) -> str:
    timed = all("median_ms" in s for s in part["systems"].values())
    lines = [
        "| Strategy | Recall@3 | Recall@5 | MRR | NDCG@5 | Nothing for unanswerable |"
        + (" Median ms |" if timed else ""),
        "| --- | ---: | ---: | ---: | ---: | ---: |" + (" ---: |" if timed else ""),
    ]
    for label, s in part["systems"].items():
        lines.append(
            f"| {label} | {s['recall@3']:.2f} | {s['recall@5']:.2f} | {s['mrr']:.2f} |"
            f" {s['ndcg@5']:.2f} | {s['unanswerable_returned_nothing']:.0%} |"
            + (f" {s['median_ms']} |" if timed else "")
        )
    kinds = list(next(iter(part["systems"].values()))["by_type"])
    lines += [
        "",
        "Recall@3 by question type:",
        "",
        "| Strategy | " + " | ".join(kinds) + " |",
        "| --- |" + " ---: |" * len(kinds),
    ]
    for label, s in part["systems"].items():
        lines.append(f"| {label} | " + " | ".join(f"{s['by_type'][k]:.2f}" for k in kinds) + " |")
    return "\n".join(lines)


def report(results: dict[str, Any]) -> str:
    extraction = results["extraction"]
    counts = ", ".join(f"{n} {kind}" for kind, n in results["questions"].items())
    return "\n".join(
        [
            "# Retrieval evaluation",
            "",
            "Generated by `python -m graphrag.eval.runner`. Do not edit by hand.",
            "",
            f"{results['documents']} short documents,"
            f" {sum(results['questions'].values())} questions ({counts})."
            " No language model and no semantic embedding model: vectors are hashed"
            " words. These numbers say nothing about answer quality, which needs a model.",
            "",
            "## Rule extractor against the hand labels",
            "",
            "| | Precision | Recall | F1 |",
            "| --- | ---: | ---: | ---: |",
            *[
                f"| {kind} | {s['precision']:.2f} | {s['recall']:.2f} | {s['f1']:.2f} |"
                for kind, s in extraction.items()
            ],
            "",
            CAVEAT,
            "",
            "Entity resolution on the rule-built graph: {joined} of {alternate_spellings} alternate"
            " spellings joined to their entity, {wrong_merges} wrong merges.".format(
                **results["rule_graph"]["resolution"]
            ),
            "",
            "## Retrieval on the graph the rules built",
            "",
            _table(results["rule_graph"]),
            "",
            "## Retrieval on a graph built from the hand labels",
            "",
            "The same retrieval code on hand-labelled names and links. It is not a perfect graph:"
            " aliases are left out and every link has the same type.",
            "",
            _table(results["hand_graph"]),
            "",
        ]
    )


PAGE = HERE.parent / "web" / "landing.html"
_DATA = re.compile(r'(<script type="application/json" id="evidence">)(.*?)(</script>)', re.S)


def page_data(results: dict[str, Any]) -> dict[str, Any]:
    """What the landing page shows. Latency is left out: it differs on every run."""
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    part = results["rule_graph"]
    return {
        "documents": results["documents"],
        "extraction": results["extraction"],
        "resolution": part["resolution"],
        "questions": questions,
        "drawing": part["drawing"],
        **{
            name: {
                label: {k: v for k, v in s.items() if k != "median_ms"}
                for label, s in results[name]["systems"].items()
            }
            for name in ("rule_graph", "hand_graph")
        },
    }


def write_page(results: dict[str, Any], page: Path = PAGE) -> None:
    """Put the measured data inside the page, so it works as a single static file."""
    # "<" is escaped so that no document text can close the script element.
    data = json.dumps(page_data(results), separators=(",", ":")).replace("<", "\\u003c")
    text = page.read_text(encoding="utf-8")
    text, count = _DATA.subn(lambda m: m.group(1) + data + m.group(3), text)
    if count != 1:
        raise ValueError(f"{page} has no single evidence block")
    page.write_text(text, encoding="utf-8", newline="\n")


def run_live(settings: Settings) -> dict[str, Any]:
    """The same comparison with the configured model and embedder. Sends the corpus to them."""
    # A free tier allows a few requests a minute; be prepared to wait several times.
    settings = settings.model_copy(update={"llm_max_retries": 10})
    corpus = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    client = build_extraction_client(settings)
    part = _evaluate(corpus, questions, client, live=settings)
    part.pop("drawing")
    for system in part["systems"].values():
        system.pop("rankings")
    part["answers"]["unanswerable"] = sum(1 for q in questions if not q["docs"])
    return relabel(
        {
            "model": client.model,
            "embedder": build_embedder(settings).model,
            "date": time.strftime("%Y-%m-%d"),
            "extraction": extraction_scores(corpus, client),
            **part,
        }
    )


#: With a real embedder, the strategies that "match words" offline match meaning.
_LIVE_LABELS = {
    "Word matching only": "Embedding search only",
    "Hybrid (words + graph)": "Hybrid (embeddings + graph)",
}


def relabel(results: dict[str, Any]) -> dict[str, Any]:
    """Name the strategies for a live run and drop its timings. A question's vector is fetched by
    the first strategy and reused by the rest, so their times cannot be compared."""
    return {
        **results,
        "systems": {
            _LIVE_LABELS.get(label, label): {k: v for k, v in s.items() if k != "median_ms"}
            for label, s in results["systems"].items()
        },
    }


def live_report(results: dict[str, Any]) -> str:
    a = results["answers"]
    declined = round(a["unanswerable_declined"] * a["unanswerable"])
    return "\n".join(
        [
            "# Evaluation with a real model",
            "",
            f"`python -m graphrag.eval.runner --live` on {results['date']}:"
            f" extraction and answers by `{results['model']}`, vectors by"
            f" `{results['embedder']}`. The same 12 short, invented"
            " documents and 35 questions. One run; a model's replies vary between runs, and with"
            " this few questions a difference of 0.03 is about one question.",
            "",
            "## Extraction against the hand labels",
            "",
            "A relationship counts when both ends match; its type and direction are not checked."
            " These scores come from a second extraction pass, not the one that built the graph.",
            "",
            "| | Precision | Recall | F1 |",
            "| --- | ---: | ---: | ---: |",
            *[
                f"| {kind} | {s['precision']:.2f} | {s['recall']:.2f} | {s['f1']:.2f} |"
                for kind, s in results["extraction"].items()
            ],
            "",
            "## Retrieval",
            "",
            _table(results),
            "",
            "No timings here: each question's vector is fetched once and then reused.",
            "",
            "## Answers (router's choice of retrievers)",
            "",
            f"- The model answered {a['answered']} of the {a['answerable']} answerable questions."
            " Whether those answers are right was not checked.",
            f"- On average {a['citation_precision']:.0%} of the documents an answer cites are ones"
            " labelled as holding the answer. The claims themselves were not checked.",
            f"- It declined {declined} of {a['unanswerable']} questions the documents cannot"
            " answer.",
            f"- {a['failed']} questions got no reply from the provider.",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retrieval comparison on the sample corpus")
    parser.add_argument("--out", type=Path, default=Path("docs/eval"))
    parser.add_argument(
        "--live", action="store_true", help="use the model in your settings (.env); may be billed"
    )
    args = parser.parse_args(argv)
    if args.live:
        results = run_live(Settings())
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "results-live.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
        (args.out / "report-live.md").write_text(live_report(results), encoding="utf-8")
        print(live_report(results))
        return 0
    results = run()
    write_page(results)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (args.out / "report.md").write_text(report(results), encoding="utf-8")
    print(report(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
