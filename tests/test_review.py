"""The blind comparison: no packet leaks what a question missed, and the scoring rule holds."""

from __future__ import annotations

from typing import Any

import pytest

from graphrag.config import Settings
from graphrag.eval import review


def _item(question: str, shown: set[str], missing: set[str]) -> dict[str, Any]:
    return {"question": question, "shown": sorted(shown), "missing": sorted(missing)}


def test_no_packet_shows_a_question_what_its_own_search_missed() -> None:
    items = [
        _item("q1", shown={"a"}, missing={"b"}),
        _item("q2", shown={"b"}, missing=set()),  # would hand q1 the passage it missed
        _item("q1", shown={"a", "b"}, missing=set()),  # the same question, the other search
        _item("q3", shown={"c"}, missing=set()),
    ]

    packets = review.batches(items, size=4)

    for packet in packets:
        assert len({i["question"] for i in packet}) == len(packet)
        for one in packet:
            others = [i for i in packet if i is not one]
            assert not any(set(one["missing"]) & set(other["shown"]) for other in others)
    assert sum(map(len, packets)) == 4


def test_a_packet_holds_no_more_than_its_size() -> None:
    items = [_item(f"q{n}", {"a"}, set()) for n in range(5)]

    assert [len(p) for p in review.batches(items, size=2)] == [2, 2, 1]


@pytest.mark.parametrize(
    ("difference", "score"),
    [(9, 5), (6, 5), (5, 4), (3, 4), (2, 3), (0, 3), (-2, 3), (-3, 2), (-5, 2), (-6, 1)],
)
def test_the_rating_rule_written_before_the_run(difference: int, score: int) -> None:
    assert review.rating(difference) == score


def test_both_searches_run_on_a_recorded_graph_and_identical_inputs_merge(
    settings: Settings,
) -> None:
    text = "Lumen Robotics was founded in Tallinn by Mara Velling."
    extraction = {
        "entities": [
            {"name": n, "type": "concept", "description": "", "confidence": 1.0}
            for n in ("Lumen Robotics", "Tallinn")
        ],
        "relationships": [
            {
                "source": "Lumen Robotics",
                "target": "Tallinn",
                "type": "FOUNDED_IN",
                "description": "",
                "supporting_text": text,
                "confidence": 1.0,
            }
        ],
    }
    corpus = {"01.txt": {"text": text}}
    questions = [{"q": "Where was Lumen Robotics founded?", "type": "factual", "docs": ["01.txt"]}]

    items = review.retrieve_both(
        review.offline(settings.data_dir), corpus, questions, {"01.txt": extraction}
    )

    (only,) = items  # a factual question is routed to passage search: the same input twice
    assert only["arms"] == ["plain", "graph"]
    assert only["shown"] == ["01.txt"] and only["missing"] == []
    assert only["evidence"][0]["source_name"] == "01.txt" and only["facts"] == []
