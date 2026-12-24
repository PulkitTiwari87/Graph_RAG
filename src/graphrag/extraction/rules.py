"""Model-free extraction: capitalised names and sentence co-occurrence.

A baseline, not a substitute for a model. It finds proper names, guesses a type from the words in
them, and links names that share a sentence with one relation type, ``CO_OCCURS``. It reads no
grammar, so it cannot say *how* two things are related. Select it with
``GRAPHRAG_EXTRACTOR=rules``; how well it does is measured by the evaluation.
"""

from __future__ import annotations

import re
from itertools import combinations
from typing import Any

from graphrag.extraction.schema import EntityCandidate, Extraction, RelationshipCandidate
from graphrag.llm.base import LLMUnavailableError

_TITLE = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof)\.\s+")
_CAPITAL = r"[A-ZÀ-ÖØ-Þ]"  # accented capitals too, or "Natásha" is read as "Nat"
_NAME = re.compile(rf"\b{_CAPITAL}[\w'-]*(?:\s+(?:of\s+(?:the\s+)?)?{_CAPITAL}[\w'-]*)*")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_SKIP_TEXT = """
    A An And Are As At But By Each For From He Her His How I If In Into It Its Of On Or Our She So
    That The Their Then There These They This Those To Was We What When Where Which Who Why With
    You January February March April May June July August September October November December
    Monday Tuesday Wednesday Thursday Friday Saturday Sunday
    Yes No Oh Ah Well Now All My Our Your One Two Some Any Such Not Only Even Still Just Here Yet
    Thus Also Indeed Perhaps Certainly Surely Nothing Something Everything Nobody Never Ever Do
    Does Did Is Am Are Was Were Be Have Has Had Will Would Shall Should Can Could Might Must Let
    Come Go Look See Very Much Many More Most After Before While Though Although Because Since
    Until Unless Thank Dear Good Pray Sir Madam Chapter Book Volume Part
"""
_ORGANISATION_TEXT = """
    Institute University Group Fund Robotics Optics Systems Cooperative Ventures Labs Inc Ltd
    Company Corporation Foundation Agency Laboratory
"""
_NOT_NAMES = frozenset(_SKIP_TEXT.split())
#: Words after which "of" continues the same name.
_HEADS = frozenset(("University", "Institute", "Bank", "Ministry", "Department", "Society"))
_ORGANISATION = frozenset(_ORGANISATION_TEXT.split())
#: Names per sentence that get linked to each other; a long list sentence would otherwise explode.
_MAX_LINKED = 6


def _names(sentence: str) -> list[str]:
    found: list[str] = []
    for match in _NAME.finditer(sentence):
        for candidate in _split_of(match.group()):
            parts = candidate.split()
            while parts and (parts[0] in _NOT_NAMES or parts[0].endswith("'s")):
                parts = parts[1:]
            name = " ".join(parts).removesuffix("'s")
            if len(name) > 1 and name not in found:
                found.append(name)
    return found


def _split_of(phrase: str) -> list[str]:
    """"University of Tartu" is one name; "Ines Halloran of the Northgate Institute" is two."""
    head, of, tail = phrase.partition(" of ")
    if not of or head.split()[-1] in _HEADS:
        return [phrase]
    return [head, *_split_of(tail.removeprefix("the "))]


def _type(name: str) -> str:
    parts = name.split()
    if _ORGANISATION.intersection(parts):
        return "organization"
    if len(parts) == 2 and all(p.istitle() for p in parts):
        return "person"
    return "concept"


class RuleExtractor:
    """Stands where an ``LLMClient`` stands for extraction, and can do nothing else."""

    model = "rules-v2"

    def extract(self, text: str) -> Extraction:
        entities: dict[str, EntityCandidate] = {}
        links: dict[tuple[str, str], RelationshipCandidate] = {}
        # A line in capitals is a heading. A single word also written in lower case here is a word.
        body = "\n".join(line for line in text.split("\n") if not line.strip().isupper())
        ordinary = {word for word in re.findall(r"\w+", body) if word.islower()}
        for sentence in _SENTENCE.split(_TITLE.sub("", body)):
            names = [n for n in _names(sentence) if " " in n or n.lower() not in ordinary]
            for name in names:
                entities.setdefault(
                    name, EntityCandidate(name=name, type=_type(name), confidence=0.5)
                )
            for source, target in combinations(names[:_MAX_LINKED], 2):
                links.setdefault(
                    (source, target),
                    RelationshipCandidate(
                        source=source,
                        target=target,
                        type="CO_OCCURS",
                        supporting_text=sentence.strip(),
                        confidence=0.3,
                    ),
                )
        return Extraction(entities=list(entities.values()), relationships=list(links.values()))

    def generate(self, prompt: str, *, system: str | None = None, max_tokens: int = 4096) -> str:
        raise LLMUnavailableError("the rule extractor cannot generate text")

    def generate_json(
        self,
        prompt: str,
        *,
        schema: dict[str, Any],
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        raise LLMUnavailableError("the rule extractor cannot generate text")
