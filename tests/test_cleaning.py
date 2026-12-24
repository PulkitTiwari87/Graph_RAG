"""Cleaning behaviour: it normalises whitespace and control characters, nothing else."""

from __future__ import annotations

from graphrag.ingestion.cleaning import clean_text


def test_line_endings_are_normalised() -> None:
    assert clean_text("a\r\nb\rc") == "a\nb\nc"


def test_control_characters_go_but_tabs_and_newlines_stay() -> None:
    assert clean_text("a\x00b\x07c\td\ne") == "abc\td\ne"


def test_blank_line_runs_collapse_to_one_blank_line() -> None:
    assert clean_text("a\n\n\n\n\nb") == "a\n\nb"
    assert clean_text("a\n\nb") == "a\n\nb"


def test_trailing_spaces_on_a_line_are_removed() -> None:
    assert clean_text("a   \nb\t\nc") == "a\nb\nc"


def test_leading_and_trailing_whitespace_is_stripped() -> None:
    assert clean_text("\n\n  hello.  \n\n") == "hello."


def test_empty_and_whitespace_only_text_become_empty() -> None:
    assert clean_text("") == ""
    assert clean_text("   \n\t\n  ") == ""


def test_real_content_is_left_alone() -> None:
    text = "First sentence. Second one!\n\nA new paragraph?"
    assert clean_text(text) == text
