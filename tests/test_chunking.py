"""Chunker behaviour: offsets, overlap, hard splits, and forward progress."""

from __future__ import annotations

import pytest
from tests.sample_documents import sentences

from graphrag.ingestion.chunking import chunk_text


def _offsets_are_exact(text: str, chunks: list) -> bool:
    return all(text[c.char_start : c.char_end] == c.text for c in chunks)


def test_empty_text_gives_no_chunks() -> None:
    assert chunk_text("", 100, 10) == []
    assert chunk_text("   \n\n\t ", 100, 10) == []


def test_short_text_is_one_chunk_covering_everything() -> None:
    text = "One sentence only."
    chunks = chunk_text(text, 100, 10)
    assert len(chunks) == 1
    assert chunks[0].text == text
    assert (chunks[0].char_start, chunks[0].char_end) == (0, len(text))


def test_every_chunk_text_is_exactly_its_slice_of_the_source() -> None:
    text = sentences(200)
    chunks = chunk_text(text, 300, 60)
    assert len(chunks) > 1
    assert _offsets_are_exact(text, chunks)


def test_chunk_starts_strictly_increase_and_chunks_overlap() -> None:
    text = sentences(200)
    chunks = chunk_text(text, 300, 60)
    starts = [c.char_start for c in chunks]
    assert starts == sorted(starts)
    assert len(set(starts)) == len(starts)
    # Chunks overlap by design, so consecutive ones are not contiguous: the next starts before the
    # previous ended.
    assert all(b.char_start < a.char_end for a, b in zip(chunks, chunks[1:], strict=False))


def test_no_chunk_exceeds_chunk_size() -> None:
    text = sentences(300)
    for chunk in chunk_text(text, 250, 40):
        assert chunk.char_end - chunk.char_start <= 250


def test_overlap_reaches_the_requested_length() -> None:
    text = sentences(200)
    overlap = 60
    chunks = chunk_text(text, 400, overlap)
    for previous, nxt in zip(chunks, chunks[1:], strict=False):
        # The shared region is whole sentences, so it is at least the requested overlap, never less.
        assert previous.char_end - nxt.char_start >= overlap


def test_zero_overlap_produces_no_shared_text() -> None:
    text = sentences(100)
    chunks = chunk_text(text, 300, 0)
    assert len(chunks) > 1
    for previous, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.char_start >= previous.char_end


def test_sentence_longer_than_chunk_size_is_hard_split() -> None:
    long_sentence = "x" * 250 + "."
    chunks = chunk_text(long_sentence, 100, 20)
    assert [c.char_end - c.char_start for c in chunks] == [100, 100, 51]
    assert _offsets_are_exact(long_sentence, chunks)
    # Hard splits carry no overlap, so the pieces join back up exactly.
    assert "".join(c.text for c in chunks) == long_sentence


def test_a_long_sentence_between_normal_ones_does_not_lose_text() -> None:
    text = "Short one. " + "y" * 300 + ". Short two."
    chunks = chunk_text(text, 120, 30)
    assert _offsets_are_exact(text, chunks)
    assert chunks[0].text.startswith("Short one.")
    assert chunks[-1].text.endswith("Short two.")


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(100, 99), (100, 90), (120, 100), (200, 199), (50, 49)],
)
def test_overlap_close_to_chunk_size_still_terminates(chunk_size: int, overlap: int) -> None:
    """The backward walk for overlap must never restart a chunk where the previous one began."""
    text = sentences(120)
    chunks = chunk_text(text, chunk_size, overlap)
    starts = [c.char_start for c in chunks]
    assert starts == sorted(set(starts))
    assert _offsets_are_exact(text, chunks)
    assert chunks[-1].char_end == len(text)


def test_sentences_near_chunk_size_terminate() -> None:
    """Each sentence is just under chunk_size, so most chunks hold exactly one sentence."""
    text = " ".join(f"{'z' * 90} {index}." for index in range(40))
    chunks = chunk_text(text, 100, 95)
    assert len(chunks) >= 40
    assert _offsets_are_exact(text, chunks)


def test_newlines_split_text_that_has_no_terminal_punctuation() -> None:
    """CSV rows and JSON have no full stops; without this they would be one giant hard split."""
    text = "\n".join(f"name: row {index} | value: {index}" for index in range(50))
    chunks = chunk_text(text, 200, 40)
    assert len(chunks) > 1
    assert _offsets_are_exact(text, chunks)
    # Rows stay whole: no chunk begins mid-row.
    assert all(not c.text.startswith("ow ") for c in chunks)


def test_the_whole_document_is_covered() -> None:
    text = sentences(150)
    chunks = chunk_text(text, 280, 50)
    assert chunks[0].char_start == 0
    assert chunks[-1].char_end == len(text)
    covered = set()
    for chunk in chunks:
        covered.update(range(chunk.char_start, chunk.char_end))
    assert covered == set(range(len(text)))


def test_non_positive_chunk_size_is_rejected() -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_text("anything.", 0, 0)
