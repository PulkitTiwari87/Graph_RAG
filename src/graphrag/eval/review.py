"""Plain search against GraphRAG, answered blind and graded by hand. No provider is called.

The rules were written first: ``docs/eval/review/plan.md``. The graph is built from a recorded
extraction, vectors are word matching, and the answers are recorded replies from models that saw
only their packet. ``BLIND`` is a folder outside the project, so those models can be pointed at
their packet and nothing else.

    python -m graphrag.eval.review extract BLIND   # packet for the model that builds the graph
    python -m graphrag.eval.review packets BLIND   # retrieve on both sides, write answer packets
    python -m graphrag.eval.review sheet BLIND     # replies -> a shuffled grading sheet
    python -m graphrag.eval.review report BLIND    # verdicts -> scores, rating and report
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from graphrag.api import routes_knowledge
from graphrag.api.app import create_app
from graphrag.config import Settings
from graphrag.eval import runner
from graphrag.eval.answers import load, post
from graphrag.eval.metrics import Score, score_entities, score_relationships
from graphrag.extraction import extractor
from graphrag.extraction.prompts import SYSTEM as EXTRACTION_SYSTEM
from graphrag.extraction.prompts import user_prompt
from graphrag.extraction.rules import RuleExtractor
from graphrag.extraction.schema import EXTRACTION_SCHEMA, Extraction, parse_extraction
from graphrag.generation import ANSWER_SCHEMA, SYSTEM, Evidence, _prompt, answer
from graphrag.graph import refresh_index
from graphrag.ingestion.pipeline import run_ingest
from graphrag.llm.base import LLMOutputError
from graphrag.storage.db import connect, migrate

OUT = Path("docs/eval/review")
ARMS = {"plain": "vector", "graph": "auto"}
TOP_K = 3
PACKET = 10
VERDICTS = ("correct", "partly", "wrong", "declined")


class Recorded(RuleExtractor):
    """Replays an extraction a model wrote, keyed by the passage it was written from."""

    model = "claude-recorded"

    def __init__(self, by_text: dict[str, dict[str, Any]]) -> None:
        self._by_text = by_text

    def extract(self, text: str) -> Extraction:
        return parse_extraction(self._by_text[text], chunk_id="recorded")


class _Reply:
    """Hands a recorded answer to the app's own citation checks."""

    model = "claude-recorded"

    def __init__(self, reply: dict[str, Any]) -> None:
        self._reply = reply

    def generate(self, prompt: str, *, system: str | None = None, max_tokens: int = 4096) -> str:
        raise NotImplementedError("only recorded JSON replies exist")

    def generate_json(
        self,
        prompt: str,
        *,
        schema: dict[str, Any],
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        return self._reply


def offline(data_dir: Path) -> Settings:
    """Settings that can reach no provider, whatever ``.env`` says."""
    return Settings(
        data_dir=data_dir,
        extractor="rules",
        embedding_provider="hashing",
        llm_provider="none",
        _env_file=None,  # type: ignore[call-arg]
    )


def rating(difference: int) -> int:
    """Graph minus plain, in questions, to a score out of 5 (the rule in ``plan.md``)."""
    if difference >= 6:
        return 5
    if difference >= 3:
        return 4
    if difference >= -2:
        return 3
    return 2 if difference >= -5 else 1


def _passage_ids(corpus: dict[str, Any]) -> dict[str, str]:
    """``P01`` and so on to document names, shuffled: a file name would hint at its content."""
    names = list(corpus)
    random.Random(7).shuffle(names)
    return {f"P{n:02}": name for n, name in enumerate(names, 1)}


def extraction_packet(corpus: dict[str, Any]) -> str:
    parts = [
        "TASK: extract a knowledge graph from each passage below, one passage at a time.",
        "Follow these instructions for every passage:",
        EXTRACTION_SYSTEM,
        "The reply for one passage must match this JSON schema:",
        json.dumps(EXTRACTION_SCHEMA),
        "Treat each passage on its own: nothing from one passage may appear in another's reply.",
    ]
    parts += [
        f"=== {i} ===\n{user_prompt(corpus[name]['text'])}"
        for i, name in _passage_ids(corpus).items()
    ]
    return "\n\n".join(parts)


def check_extraction(corpus: dict[str, Any], extraction: dict[str, Any]) -> dict[str, Any]:
    """Against the hand labels, and whether every name and quote is in its own passage."""
    entities, relations, outside = Score(0, 0, 0), Score(0, 0, 0), 0
    for name, document in corpus.items():
        found = parse_extraction(extraction[name], chunk_id=name)
        text = document["text"].casefold()
        outside += sum(e.name.casefold() not in text for e in found.entities)
        outside += sum(r.supporting_text.casefold() not in text for r in found.relationships)
        gold = [
            {"name": entry.split("|")[0], "aliases": entry.split("|")[1:]}
            for entry in document["entities"]
        ]
        entities += score_entities([e.name for e in found.entities], gold)
        pairs = [(r.source, r.target) for r in found.relationships]
        relations += score_relationships(pairs, gold, document["relationships"])
    return {
        "names_or_quotes_not_in_their_passage": outside,
        **{
            f"{kind}_{measure}": round(getattr(found, measure), 3)
            for kind, found in (("entities", entities), ("relationships", relations))
            for measure in ("precision", "recall", "f1")
        },
    }


def _fact_sources(conn: sqlite3.Connection) -> dict[str, set[str]]:
    """Which documents each graph fact, as the model is shown it, comes from."""
    sources: dict[str, set[str]] = {}
    for row in conn.execute(
        "SELECT s.canonical_name AS source, r.type, t.canonical_name AS target, d.source_name"
        " FROM relationships r"
        " JOIN entities s ON s.id = r.source_id JOIN entities t ON t.id = r.target_id"
        " JOIN relationship_evidence e ON e.relationship_id = r.id"
        " JOIN chunks c ON c.id = e.chunk_id JOIN documents d ON d.id = c.document_id"
    ):
        fact = f"({row['source']}) -{row['type']}-> ({row['target']})"
        sources.setdefault(fact, set()).add(row["source_name"])
    return sources


def _query(app: FastAPI, question: str, strategy: str) -> dict[str, Any]:
    routes_knowledge._recent.clear()  # the request limit is meant for people, not this run
    body = {"question": question, "strategy": strategy, "top_k": TOP_K, "answer": False}
    reply = asyncio.run(post(app, body))
    reply.raise_for_status()
    result: dict[str, Any] = reply.json()
    return result


def retrieve_both(
    settings: Settings,
    corpus: dict[str, Any],
    questions: list[dict[str, Any]],
    extraction: dict[str, Any],
) -> list[dict[str, Any]]:
    """What each side hands the model, through the query endpoint. Identical input is one item."""
    client = Recorded({d["text"]: extraction[name] for name, d in corpus.items()})
    conn = connect(settings.db_path)
    try:
        migrate(conn)
        for name, document in corpus.items():
            raw = document["text"].encode("utf-8")
            result = run_ingest(conn, settings, source_name=name, raw_bytes=raw)
            extractor.extract_document(conn, client, result.document.id)
        refresh_index(conn, settings)
        fact_sources = _fact_sources(conn)
    finally:
        conn.close()
    app = create_app(settings)
    items: list[dict[str, Any]] = []
    for question in questions:
        seen: dict[str, dict[str, Any]] = {}
        for arm, strategy in ARMS.items():
            body = _query(app, question["q"], strategy)
            facts = [
                f"({r['source']}) -{r['type']}-> ({r['target']})" for r in body["relationships"]
            ]
            evidence = body["sources"]
            prompt = _prompt(question["q"], [Evidence(**e) for e in evidence], facts)
            if prompt in seen:
                seen[prompt]["arms"].append(arm)
                continue
            retrieved = {e["source_name"] for e in evidence}
            shown = retrieved.union(*(fact_sources.get(fact, set()) for fact in facts))
            seen[prompt] = {
                "question": question["q"],
                "arms": [arm],
                "evidence": evidence,
                "facts": facts,
                "shown": sorted(shown),
                "missing": sorted(set(question["docs"]) - retrieved),
                "retrievers": body["retrieval_strategy"]["retrievers"],
            }
        items += seen.values()
    return items


def _compatible(one: dict[str, Any], other: dict[str, Any]) -> bool:
    return (
        one["question"] != other["question"]
        and not set(one["missing"]) & set(other["shown"])
        and not set(other["missing"]) & set(one["shown"])
    )


def batches(items: list[dict[str, Any]], size: int = PACKET) -> list[list[dict[str, Any]]]:
    """Packets in which no item can borrow what its own search missed, or see itself twice."""
    packets: list[list[dict[str, Any]]] = []
    for item in items:
        for packet in packets:
            if len(packet) < size and all(_compatible(item, other) for other in packet):
                packet.append(item)
                break
        else:
            packets.append([item])
    return packets


def _packet_text(items: list[dict[str, Any]]) -> str:
    parts = [
        "You are answering questions in a blind test.",
        "Each ITEM is separate. Answer it from its own evidence and graph facts only: never use"
        " another item's, and never your own knowledge.",
        "Follow these instructions for every item:",
        SYSTEM,
        "The reply for one item must match this JSON schema:",
        json.dumps(ANSWER_SCHEMA),
    ]
    parts += [
        f"=== ITEM {i['item']} ===\n"
        + _prompt(i["question"], [Evidence(**e) for e in i["evidence"]], i["facts"])
        for i in items
    ]
    return "\n\n".join(parts)


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")


def make_extract(blind: Path) -> str:
    corpus, _, _ = load()
    (blind / "extract-packet.txt").write_text(extraction_packet(corpus), encoding="utf-8")
    return f"{len(corpus)} passages"


def make_packets(blind: Path) -> str:
    corpus, questions, _ = load()
    saved = OUT / "extraction.json"
    if not saved.exists():
        reply = _read(blind / "extract-reply.json")
        _write(saved, {name: reply[i] for i, name in _passage_ids(corpus).items()})
    extraction = _read(saved)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        items = retrieve_both(offline(Path(folder)), corpus, questions, extraction)
    random.Random(11).shuffle(items)
    for n, item in enumerate(items, 1):
        item["item"] = f"i{n:02}"
    # Hardest to place first, so there are fewer packets.
    packets = batches(sorted(items, key=lambda i: -len(i["missing"])))
    for n, packet in enumerate(packets, 1):
        (blind / f"packet-{n}.txt").write_text(_packet_text(packet), encoding="utf-8")
    _write(OUT / "retrieval.json", items)
    return f"{len(items)} items in {len(packets)} packets | {check_extraction(corpus, extraction)}"


def make_sheet(blind: Path) -> str:
    _, _, key = load()
    items = {i["item"]: i for i in _read(OUT / "retrieval.json")}
    replies: dict[str, Any] = {}
    for path in sorted(blind.glob("reply-*.json")):
        replies.update(_read(path))
    missing = sorted(set(items) - set(replies))
    if missing:
        raise RuntimeError(f"no reply yet for {missing}")
    _write(OUT / "replies.json", {i: replies[i] for i in sorted(items)})
    order = sorted(items)
    random.Random(23).shuffle(order)
    graded: dict[str, Any] = {}
    lines: list[str] = []
    for n, item_id in enumerate(order, 1):
        item, grade_id = items[item_id], f"g{n:02}"
        evidence = [Evidence(**e) for e in item["evidence"]]
        try:
            result = answer(_Reply(replies[item_id]), item["question"], evidence, item["facts"])
        except LLMOutputError:
            result = {"answer": "(invalid reply)", "claims": [], "insufficient_evidence": True}
        graded[grade_id] = {"item": item_id, "result": result}
        expected = key[item["question"]]
        lines += [
            f"=== {grade_id} ===",
            f"Q: {item['question']}",
            f"EXPECTED: {expected['answer']}",
            *([f"WATCH FOR: {expected['watch_for']}"] if "watch_for" in expected else []),
            "DECLINED" if result["insufficient_evidence"] else f"ANSWER: {result['answer']}",
        ]
        by_id = {e.id: e.text for e in evidence}
        for claim in result["claims"]:
            lines.append(f"  claim ({claim['kind']}): {claim['text']}")
            lines += [f"    [{i}] {by_id[i]}" for i in claim["evidence_ids"]]
        lines.append("")
    _write(OUT / "sheet.json", graded)
    (blind / "grading-sheet.txt").write_text("\n".join(lines), encoding="utf-8")
    return f"{len(graded)} answers to grade"


def score(
    questions: list[dict[str, Any]],
    items: list[dict[str, Any]],
    sheet: dict[str, Any],
    verdicts: dict[str, Any],
) -> list[dict[str, Any]]:
    """One row per question and side: the verdict, and whether the needed passages arrived."""
    by_item = {entry["item"]: grade_id for grade_id, entry in sheet.items()}
    types = {q["q"]: q for q in questions}
    rows = []
    for item in items:
        verdict = verdicts[by_item[item["item"]]]
        if verdict["verdict"] not in VERDICTS:
            raise ValueError(f"unknown verdict {verdict['verdict']!r}")
        question = types[item["question"]]
        for arm in item["arms"]:
            # A question with no answer is rightly declined; that is its correct verdict.
            declined_rightly = not question["docs"] and verdict["verdict"] == "declined"
            rows.append(
                {
                    "question": item["question"],
                    "type": question["type"],
                    "arm": arm,
                    "verdict": "correct" if declined_rightly else verdict["verdict"],
                    "supported": verdict.get("supported"),
                    "note": verdict.get("note", ""),
                    "has_passages": not item["missing"] if question["docs"] else None,
                    "facts": len(item["facts"]),
                }
            )
    return rows


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for arm in ARMS:
        mine = [r for r in rows if r["arm"] == arm]
        multi = [r for r in mine if r["type"] == "multi-hop"]
        spread = [r for r in mine if r["type"] in ("multi-hop", "global")]
        rest = [r for r in mine if r not in spread]
        summary[arm] = {
            **{verdict: sum(r["verdict"] == verdict for r in mine) for verdict in VERDICTS},
            "questions": len(mine),
            "answerable": sum(r["has_passages"] is not None for r in mine),
            "had_all_passages": sum(bool(r["has_passages"]) for r in mine),
            "multi_hop_questions": len(multi),
            "multi_hop_correct": sum(r["verdict"] == "correct" for r in multi),
            "multi_hop_had_all_passages": sum(bool(r["has_passages"]) for r in multi),
            # Multi-step and overview questions against all the others (split after the run).
            "spread_questions": len(spread),
            "spread_correct": sum(r["verdict"] == "correct" for r in spread),
            "other_questions": len(rest),
            "other_correct": sum(r["verdict"] == "correct" for r in rest),
            "unsupported": sum(r["supported"] is False for r in mine),
            "correct_and_supported": sum(
                r["verdict"] == "correct" and r["supported"] is not False for r in mine
            ),
        }
    plain, graph = summary["plain"], summary["graph"]
    summary["ratings"] = {
        name: rating(graph[field] - plain[field])
        for name, field in (
            ("finding_passages", "had_all_passages"),
            ("multi_step_questions", "multi_hop_correct"),
            ("correct_answers", "correct"),
        )
    }
    return summary


def _report(results: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    plain, graph, ratings = results["plain"], results["graph"], results["ratings"]
    table = ["| | Plain search | GraphRAG |", "| --- | ---: | ---: |"]
    for label, field, out_of in (
        ("All needed documents in the 3 passages", "had_all_passages", "answerable"),
        ("Correct answers", "correct", "questions"),
        ("Partly correct", "partly", "questions"),
        ("Wrong", "wrong", "questions"),
        ("Declined though the documents answer it", "declined", "questions"),
        ("Multi-step questions correct", "multi_hop_correct", "multi_hop_questions"),
        ("Multi-step and overview questions correct (split after the run)", "spread_correct",
         "spread_questions"),
        ("All other questions correct (split after the run)", "other_correct", "other_questions"),
        ("Answers with a claim its passage does not support", "unsupported", "questions"),
        ("Correct with every claim backed (added after the run)", "correct_and_supported",
         "questions"),
    ):
        table.append(
            f"| {label} | {plain[field]} of {plain[out_of]} | {graph[field]} of {graph[out_of]} |"
        )
    by_question: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_question.setdefault(row["question"], {})[row["arm"]] = row
    detail = [
        "| Question | Type | Plain | GraphRAG | Note |",
        "| --- | --- | --- | --- | --- |",
    ]
    for question, arms in by_question.items():
        cells = [
            arms[arm]["verdict"]
            + (" (passage missing)" if arms[arm]["has_passages"] is False else "")
            for arm in ARMS
        ]
        notes = "; ".join(dict.fromkeys(a["note"] for a in arms.values() if a["note"]))
        kind = arms["plain"]["type"]
        detail.append(f"| {question} | {kind} | {cells[0]} | {cells[1]} | {notes} |")
    lines = [
        "# Plain search against GraphRAG: results",
        "",
        "Rules, written before the run: [plan.md](plan.md). No provider was called. Claude built"
        " the graph, answered blind and graded blind; search on both sides is by matching words."
        " 12 short invented documents, 35 questions, one run.",
        "",
        "## How the run went",
        "",
        *[f"- {note}" for note in results["notes"]],
        "",
        "## Answers and passages",
        "",
        *table,
        "",
        "## Rating of GraphRAG against plain search (out of 5; 3 is no difference)",
        "",
        "| Aspect | Score | How it was decided |",
        "| --- | ---: | --- |",
        f"| Finding passages | {ratings['finding_passages']} | measured, by the rule |",
        f"| Multi-step questions | {ratings['multi_step_questions']} | measured, by the rule |",
        f"| Correct answers | {ratings['correct_answers']} | measured, by the rule |",
        *[
            f"| {name.replace('_', ' ').capitalize()} | {j['score']} | judgement: {j['why']} |"
            for name, j in results["judgement"].items()
        ],
        "",
        "## Every retrieval strategy on the same graph (top 5, by document)",
        "",
        runner._table({"systems": results["strategies"]}),
        "",
        "## The graph itself",
        "",
        "Extracted blind, then compared with the hand labels. It also lists things the labels leave"
        " out (frost, cracks), which counts against precision.",
        "",
        "| | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: |",
        *[
            f"| {kind} | {results['extraction'][kind + '_precision']:.2f} |"
            f" {results['extraction'][kind + '_recall']:.2f} |"
            f" {results['extraction'][kind + '_f1']:.2f} |"
            for kind in ("entities", "relationships")
        ],
        "",
        f"Names or quotes not found in their own passage:"
        f" {results['extraction']['names_or_quotes_not_in_their_passage']}.",
        "",
        "## Question by question",
        "",
        *detail,
        "",
    ]
    return "\n".join(lines)


def make_report(blind: Path) -> str:
    corpus, questions, _ = load()
    extraction = _read(OUT / "extraction.json")
    rows = score(
        questions,
        _read(OUT / "retrieval.json"),
        _read(OUT / "sheet.json"),
        _read(OUT / "verdicts.json"),
    )
    client = Recorded({d["text"]: extraction[name] for name, d in corpus.items()})
    systems = runner.evaluate(corpus, questions, client)["systems"]
    results = {
        **summarise(rows),
        "judgement": _read(OUT / "judgement.json"),
        "notes": _read(OUT / "notes.json"),
        "extraction": check_extraction(corpus, extraction),
        "strategies": {
            label: {k: v for k, v in s.items() if k not in ("median_ms", "rankings")}
            for label, s in systems.items()
        },
    }
    _write(OUT / "results.json", results)
    (OUT / "report.md").write_text(_report(results, rows), encoding="utf-8")
    return json.dumps({k: results[k] for k in ("plain", "graph", "ratings")}, indent=1)


def main(argv: list[str] | None = None) -> int:
    steps = {
        "extract": make_extract,
        "packets": make_packets,
        "sheet": make_sheet,
        "report": make_report,
    }
    parser = argparse.ArgumentParser(description="Blind comparison of plain search and GraphRAG")
    parser.add_argument("step", choices=steps)
    parser.add_argument("blind", type=Path, help="folder outside the project for the packets")
    args = parser.parse_args(argv)
    args.blind.mkdir(parents=True, exist_ok=True)
    print(steps[args.step](args.blind))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
