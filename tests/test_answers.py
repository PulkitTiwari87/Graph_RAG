"""The answer check: the key fits the documents, and a run keeps what the model said."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from tests.fake_llm import FakeLLM

from graphrag.api import routes_knowledge
from graphrag.config import Settings
from graphrag.eval import answers
from graphrag.llm.base import LLMRateLimitError


def test_every_question_has_an_expected_answer_that_its_documents_support() -> None:
    corpus, questions, key = answers.load()

    assert set(key) == {item["q"] for item in questions}
    for item in questions:
        facts = key[item["q"]]["facts"]
        assert bool(facts) == bool(item["docs"]), item["q"]
        text = " ".join(corpus[name]["text"] for name in item["docs"])
        assert all(re.search(fact, text, re.I) for fact in facts), item["q"]


@pytest.mark.parametrize(
    ("documents", "facts", "said", "declined", "verdict"),
    [
        (["a"], [r"\bRay\b"], "It is called Ray.", False, "has the facts"),
        (["a"], [r"\bRay\b"], "An array of sensors.", False, "missing a fact"),
        (["a"], [r"\bRay\b"], "", True, "declined"),
        ([], [], "", True, "declined"),
        ([], [], "It is blue.", False, "answered without support"),
    ],
)
def test_the_first_pass_verdicts(
    documents: list[str], facts: list[str], said: str, declined: bool, verdict: str
) -> None:
    reply = {"answer": said, "insufficient_evidence": declined}

    assert answers.first_pass({"docs": documents}, facts, reply) == verdict


def test_a_run_keeps_the_reply_retries_a_busy_model_and_resumes(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    question = "Where was Lumen Robotics founded?"
    reply = {
        "answer": "Tallinn.",
        "claims": [{"text": "In Tallinn.", "evidence_ids": ["E1"], "kind": "retrieved"}],
        "reasoning_summary": "It says so.",
        "insufficient_evidence": False,
    }
    model = FakeLLM([LLMRateLimitError("quota"), reply])
    monkeypatch.setattr(routes_knowledge, "_client", lambda _: model)
    corpus = {"01.txt": {"text": "Lumen Robotics was founded in Tallinn by Mara Velling."}}
    items = [{"q": question, "type": "factual", "docs": ["01.txt"]}]
    monkeypatch.setattr(
        answers, "load", lambda: (corpus, items, {question: {"facts": ["Tallinn"]}})
    )
    chosen = settings.model_copy(
        update={"embedding_provider": "hashing", "extractor": "rules", "llm_provider": "none"}
    )
    out = tmp_path / "answers.json"

    (record,) = answers.run(chosen, out, pause=0, wait=0)

    assert record["first_pass"] == "has the facts" and record["provider_failures"] == 1
    assert record["model_reply"] == reply
    assert record["claims"][0]["sources"] == ["01.txt"]
    assert answers.run(chosen, out, pause=0, wait=0) == json.loads(out.read_text("utf-8"))
    assert len(model.prompts) == 2  # a saved question is not asked again
