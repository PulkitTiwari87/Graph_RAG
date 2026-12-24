"""Precision, recall and F1 for extraction against the gold set.

Matching rule, per document:

- Names are compared normalised: casefolded, punctuation and a leading "the" removed.
- A predicted entity matches a gold entity by its name or any listed alias. Entity type is ignored.
- A relationship matches when both ends match, in either order. Type and direction are ignored:
  direction only means something once M3 normalises types (FOUNDED_BY versus FOUNDED).
- Predictions are de-duplicated after mapping to gold names, so chunk overlap costs nothing.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Score:
    true_positives: int
    predicted: int
    gold: int

    @property
    def precision(self) -> float:
        return self.true_positives / self.predicted if self.predicted else 0.0

    @property
    def recall(self) -> float:
        return self.true_positives / self.gold if self.gold else 0.0

    @property
    def f1(self) -> float:
        total = self.precision + self.recall
        return 2 * self.precision * self.recall / total if total else 0.0

    def __add__(self, other: Score) -> Score:
        return Score(
            self.true_positives + other.true_positives,
            self.predicted + other.predicted,
            self.gold + other.gold,
        )


def normalise(name: str) -> str:
    words = re.sub(r"[^\w\s]", " ", name.casefold()).split()
    if len(words) > 1 and words[0] == "the":
        words = words[1:]
    return " ".join(words)


def _canonical(gold_entities: list[dict[str, list[str] | str]]) -> dict[str, str]:
    table: dict[str, str] = {}
    for entity in gold_entities:
        name = normalise(str(entity["name"]))
        for surface in (str(entity["name"]), *entity["aliases"]):
            table[normalise(surface)] = name
    return table


def score_entities(predicted: Iterable[str], gold: list[dict[str, list[str] | str]]) -> Score:
    table = _canonical(gold)
    found = {table.get(normalise(n), normalise(n)) for n in predicted}
    wanted = set(table.values())
    return Score(len(found & wanted), len(found), len(wanted))


def score_relationships(
    predicted: Iterable[tuple[str, str]],
    gold_entities: list[dict[str, list[str] | str]],
    gold_pairs: list[list[str]],
) -> Score:
    table = _canonical(gold_entities)

    def key(source: str, target: str) -> tuple[str, str]:
        a, b = normalise(source), normalise(target)
        first, second = sorted((table.get(a, a), table.get(b, b)))
        return first, second

    found = {key(s, t) for s, t in predicted}
    wanted = {key(s, t) for s, t in gold_pairs}
    return Score(len(found & wanted), len(found), len(wanted))
