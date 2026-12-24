"""Entity resolution: which names refer to the same thing (D6).

Wrong merges are worse than duplicates, so the rules are conservative:

- the same normalised name is one entity, unless it was given two different concrete types;
- a single word that begins or ends exactly one longer name is that name ("Kask" for
  "Teodor Kask"); if it fits two, it is left alone;
- near-identical spellings merge; the band below that goes to ``adjudicate`` if one is given;
- a person's decision (``overrides``) beats all of the above.

Embedding similarity is not used yet: the only embedder installed matches words, which the string
rules already do.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from difflib import SequenceMatcher

#: Types that say nothing about what a thing is, so they are compatible with any type.
UNTYPED = frozenset({"concept", "unknown", "other", ""})
MERGE_AT = 0.92
ADJUDICATE_AT = 0.82


@dataclass(frozen=True)
class Mention:
    name: str
    type: str
    description: str
    confidence: float
    chunk_id: str
    document_id: str


@dataclass
class Cluster:
    names: set[str] = field(default_factory=set)
    """Normalised names."""
    mentions: list[Mention] = field(default_factory=list)

    @property
    def type(self) -> str:
        types = Counter(m.type for m in self.mentions if m.type not in UNTYPED)
        return types.most_common(1)[0][0] if types else "concept"

    @property
    def canonical_name(self) -> str:
        """The fullest way it was written, then the most frequent."""
        counts = Counter(_display(m.name) for m in self.mentions)
        return max(counts, key=lambda n: (len(n.split()), counts[n], len(n), n))


@dataclass(frozen=True)
class Merge:
    kept: str
    merged: str
    reason: str
    score: float


def _display(name: str) -> str:
    return re.sub(r"^(?:the|dr|mr|mrs|ms|prof)\.?\s+", "", name.strip(), flags=re.IGNORECASE)


def normalise(name: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", _display(name).casefold()).split())


def _compatible(a: str, b: str) -> bool:
    return a == b or a in UNTYPED or b in UNTYPED


def _by_name_and_type(mentions: list[Mention]) -> list[Cluster]:
    named: defaultdict[str, list[Mention]] = defaultdict(list)
    for mention in mentions:
        if key := normalise(mention.name):
            named[key].append(mention)
    clusters: list[Cluster] = []
    for name, group in sorted(named.items()):
        typed: defaultdict[str, list[Mention]] = defaultdict(list)
        for mention in group:
            if mention.type not in UNTYPED:
                typed[mention.type].append(mention)
        untyped = [m for m in group if m.type in UNTYPED]
        parts = sorted(typed.values(), key=len, reverse=True) or [[]]
        parts[0] = parts[0] + untyped  # untyped mentions follow the commonest reading
        clusters += [Cluster({name}, part) for part in parts]
    return clusters


def resolve(
    mentions: list[Mention],
    *,
    overrides: dict[frozenset[str], bool] | None = None,
    adjudicate: Callable[[str, str], bool] | None = None,
) -> tuple[list[Cluster], list[Merge]]:
    overrides = overrides or {}
    clusters = _by_name_and_type(mentions)
    names = [next(iter(c.names)) for c in clusters]
    parent = list(range(len(clusters)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    members: dict[int, list[int]] = {i: [i] for i in parent}
    merges: list[Merge] = []

    def union(i: int, j: int, reason: str, score: float) -> None:
        a, b = root(i), root(j)
        if a == b:
            return
        split = any(
            overrides.get(frozenset((names[x], names[y]))) is False
            for x in members[a]
            for y in members[b]
        )
        types_clash = any(
            not _compatible(clusters[x].type, clusters[y].type)
            for x in members[a]
            for y in members[b]
        )
        if split or (types_clash and reason != "decided by a person"):
            return
        parent[b] = a
        members[a] += members.pop(b)
        merges.append(Merge(names[a], names[b], reason, round(score, 3)))

    words = [n.split() for n in names]
    for i, (name, parts) in enumerate(zip(names, words, strict=True)):
        if len(parts) == 1:
            longer = [
                j
                for j, other in enumerate(words)
                if len(other) > 1 and "of" not in other and parts[0] in (other[0], other[-1])
            ]
            if len(longer) == 1:
                union(longer[0], i, "part of a longer name", 0.95)
        for j in range(i + 1, len(names)):
            if overrides.get(frozenset((name, names[j]))):
                union(i, j, "decided by a person", 1.0)
                continue
            if not set(parts) & set(words[j]) and name[:3] != names[j][:3]:
                continue  # blocking: only compare names that share a word or a prefix
            score = SequenceMatcher(None, name, names[j]).ratio()
            if score >= MERGE_AT:
                union(i, j, "near-identical spelling", score)
            elif score >= ADJUDICATE_AT and adjudicate and adjudicate(name, names[j]):
                union(i, j, "model judged them the same", score)

    merged: list[Cluster] = []
    for indexes in members.values():
        cluster = Cluster()
        for index in indexes:
            cluster.names |= clusters[index].names
            cluster.mentions += clusters[index].mentions
        merged.append(cluster)
    return merged, merges
