"""Sentence-aware chunking with character offsets and overlap.

Offsets are indices into the *cleaned* text, and every chunk's ``text`` is exactly
``cleaned[char_start:char_end]`` - later milestones cite chunks back to their source, so that has to
hold literally, not approximately.

Sentence boundaries are ``.``/``!``/``?`` followed by whitespace, as the M1 design specifies, plus a
run of newlines. The newline rule is a small, deliberate addition: CSV rows, JSON and markdown have
no terminal punctuation, so without it six of the seven supported formats would collapse into one
enormous "sentence" and be hard-split with no overlap at all. Abbreviations ("Dr. Smith") still
false-split; that is accepted at M1.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

# Group 1: sentence-ending punctuation with any closing quotes/brackets, followed by whitespace.
# Group 3: a bare run of newlines (a line or paragraph break with no punctuation).
_SEPARATOR = re.compile(r"([.!?]+[)\"'\u2019\u201d]*)(\s+)|(\n+)")


class ChunkSpan(BaseModel):
    """One chunk's text and its half-open offsets into the cleaned document text."""

    text: str
    char_start: int
    char_end: int


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """Sentence spans in order, each stripped of surrounding whitespace. Never overlapping."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for match in _SEPARATOR.finditer(text):
        # Cut after the punctuation, or immediately before a bare newline run.
        cut = match.end(1) if match.group(1) else match.start(3)
        if cut <= pos:
            continue
        start = pos
        while start < cut and text[start].isspace():
            start += 1
        if start < cut:
            spans.append((start, cut))
        pos = cut

    start, end = pos, len(text)
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        spans.append((start, end))
    return spans


def _span(text: str, start: int, end: int) -> ChunkSpan:
    return ChunkSpan(text=text[start:end], char_start=start, char_end=end)


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[ChunkSpan]:
    """Pack whole sentences into chunks of at most ``chunk_size`` characters.

    A chunk closes when the next sentence would not fit. The following chunk then re-includes
    trailing sentences of the one just closed until their combined length reaches ``chunk_overlap``,
    never splitting a sentence to do it. The single exception is a sentence longer than
    ``chunk_size``: it is hard-split on character boundaries into chunks of its own, with no
    overlap.

    With ``chunk_overlap=0`` the whitespace between two chunks belongs to neither of them, so the
    chunks do not cover every offset. Every non-whitespace character is still in a chunk.

    "Overlap is at least ``chunk_overlap``" does **not** hold after a chunk of a single sentence:
    repeating it would restart where that chunk began, so the next one starts after it. Retrieval
    over long-sentence documents therefore gets little or no overlap.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    sentences = _sentence_spans(text)
    if not sentences:
        return []

    chunks: list[ChunkSpan] = []
    index = 0
    total = len(sentences)
    while index < total:
        start, first_end = sentences[index]

        if first_end - start > chunk_size:
            # Too long to ever pack: hard-split it and move on. No overlap inside a sentence.
            for cut in range(start, first_end, chunk_size):
                chunks.append(_span(text, cut, min(cut + chunk_size, first_end)))
            index += 1
            continue

        end = first_end
        nxt = index + 1
        while nxt < total and sentences[nxt][1] - start <= chunk_size:
            end = sentences[nxt][1]
            nxt += 1
        chunks.append(_span(text, start, end))
        if nxt >= total:
            break

        if chunk_overlap <= 0:
            index = nxt
            continue
        back = nxt - 1
        while back > index and end - sentences[back][0] < chunk_overlap:
            back -= 1
        # max(..., index + 1) is the progress guarantee: a trailing sentence long enough to cover
        # the overlap alone would otherwise restart the next chunk exactly where this one began.
        index = max(back, index + 1)

    return chunks
