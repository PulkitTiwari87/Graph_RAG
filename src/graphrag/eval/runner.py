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
import math
import statistics
import tempfile
import time
import tracemalloc
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from graphrag.config import Settings
from graphrag.embeddings import HashingEmbedder
from graphrag.eval.metrics import Score, score_entities, score_relationships
from graphrag.extraction import extractor
from graphrag.extraction.rules import RuleExtractor
from graphrag.extraction.schema import EntityCandidate, Extraction, RelationshipCandidate
from graphrag.graph import refresh_index
from graphrag.ingestion.pipeline import run_ingest
from graphrag.retrieval import Index, retrieve
from graphrag.storage.db import connect, migrate
from graphrag.vector import NumpyVectorStore

HERE = Path(__file__).parent
#: Strategy in the report -> strategy in the code.
SYSTEMS = {
    "Word matching only": "vector",
    "Graph: PageRank": "ppr",
    "Graph: traversal": "traversal",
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
    corpus: dict[str, Any], questions: list[dict[str, Any]], client: RuleExtractor
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        settings = Settings(
            data_dir=Path(folder),
            extractor="rules",
            embedding_provider="hashing",
            llm_provider="none",
            _env_file=None,  # type: ignore[call-arg]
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
            store, embedder = NumpyVectorStore(settings.vector_path), HashingEmbedder()
            systems: dict[str, Any] = {}
            for label, strategy in SYSTEMS.items():
                scored: list[tuple[str, dict[str, float]]] = []
                silent, latencies = [], []
                for item in questions:
                    index = Index(conn, store, embedder)
                    found = retrieve(index, item["q"], strategy=strategy, top_k=5)
                    latencies.append(found.timings_ms["total"])
                    ranked = list(dict.fromkeys(names[c] for c, _ in found.fused))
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
                }
        finally:
            conn.close()
    return {
        "systems": systems,
        "graph": stats,
        "build_seconds": round(build_seconds, 2),
        "build_peak_mb": round(peak / 1_000_000, 1),
    }


def extraction_scores(corpus: dict[str, Any]) -> dict[str, Any]:
    """How much of the hand-labelled entities and relationships the rule extractor finds."""
    entities, relations = Score(0, 0, 0), Score(0, 0, 0)
    for document in corpus.values():
        found = RuleExtractor().extract(document["text"])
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
    lines = [
        "| Strategy | Recall@3 | Recall@5 | MRR | NDCG@5 | Nothing for unanswerable | Median ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, s in part["systems"].items():
        lines.append(
            f"| {label} | {s['recall@3']:.2f} | {s['recall@5']:.2f} | {s['mrr']:.2f} |"
            f" {s['ndcg@5']:.2f} | {s['unanswerable_returned_nothing']:.0%} | {s['median_ms']} |"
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
            "One rule (splitting 'X of Y') was corrected after looking at this corpus, so these"
            " scores flatter the extractor.",
            "",
            "## Retrieval on the graph the rules built",
            "",
            _table(results["rule_graph"]),
            "",
            "## Retrieval on a graph built from the hand labels",
            "",
            "What the same retrieval code does when extraction is perfect.",
            "",
            _table(results["hand_graph"]),
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retrieval comparison on the sample corpus")
    parser.add_argument("--out", type=Path, default=Path("docs/eval"))
    args = parser.parse_args(argv)
    results = run()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (args.out / "report.md").write_text(report(results), encoding="utf-8")
    print(report(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
