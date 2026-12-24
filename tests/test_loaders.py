"""Loader behaviour: a happy path per format, and a malformed case per format that has one."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.sample_documents import write_docx, write_pdf

from graphrag.ingestion.errors import MalformedDocumentError, UnsupportedFileTypeError
from graphrag.ingestion.loaders import SUPPORTED_SUFFIXES, load_file


def test_every_format_in_the_build_list_has_a_loader() -> None:
    assert {".txt", ".md", ".csv", ".json", ".docx", ".pdf"} <= SUPPORTED_SUFFIXES


def test_txt_is_read_as_is(tmp_path: Path) -> None:
    path = tmp_path / "note.txt"
    path.write_text("Plain text.\nSecond line.", encoding="utf-8")
    loaded = load_file(path)
    assert loaded.text == "Plain text.\nSecond line."
    assert loaded.metadata["source_suffix"] == ".txt"


@pytest.mark.parametrize("suffix", [".md", ".markdown"])
def test_markdown_keeps_its_syntax(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"readme{suffix}"
    path.write_text("# Title\n\nSome **bold** text.", encoding="utf-8")
    # M1 does not parse markdown; the syntax survives for a later milestone to use.
    assert load_file(path).text == "# Title\n\nSome **bold** text."


def test_csv_becomes_one_labelled_line_per_row(tmp_path: Path) -> None:
    path = tmp_path / "people.csv"
    path.write_text("name,city\nAda,London\nGrace,New York\n", encoding="utf-8")
    loaded = load_file(path)
    assert loaded.text == "name: Ada | city: London\nname: Grace | city: New York"
    assert loaded.metadata["rows"] == 2
    assert loaded.metadata["columns"] == ["name", "city"]


def test_csv_with_only_a_header_loads_as_empty_text(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("name,city\n", encoding="utf-8")
    assert load_file(path).text == ""


@pytest.mark.parametrize(
    ("name", "body", "expected"),
    [
        ("bom.txt", "Plain prose.", "Plain prose."),
        ("bom.csv", "name,city\nAda,London\n", "name: Ada | city: London"),
    ],
)
def test_a_utf8_bom_is_stripped(tmp_path: Path, name: str, body: str, expected: str) -> None:
    """Excel writes CSVs with a BOM; kept, it corrupts the first column name and chunk 0."""
    path = tmp_path / name
    path.write_bytes(b"\xef\xbb\xbf" + body.encode("utf-8"))
    loaded = load_file(path)
    assert "﻿" not in loaded.text
    assert loaded.text == expected
    assert "﻿" not in "".join(loaded.metadata.get("columns", []))


def test_json_is_reserialised_with_structure_intact(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    payload = {"name": "Ada", "tags": ["maths", "engines"]}
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_file(path)
    assert json.loads(loaded.text) == payload
    assert "\n" in loaded.text  # indent=2 keeps it readable for extraction


def test_malformed_json_is_a_malformed_document(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text('{"name": "Ada",}', encoding="utf-8")
    with pytest.raises(MalformedDocumentError, match="not valid JSON"):
        load_file(path)


def test_docx_paragraphs_are_joined(tmp_path: Path) -> None:
    path = write_docx(tmp_path / "doc.docx", ["First paragraph.", "", "Second paragraph."])
    loaded = load_file(path)
    assert loaded.text == "First paragraph.\n\nSecond paragraph."
    assert loaded.metadata["loader"] == "docx"


def test_corrupt_docx_is_a_malformed_document(tmp_path: Path) -> None:
    path = tmp_path / "broken.docx"
    path.write_bytes(b"this is not a zip archive at all")
    with pytest.raises(MalformedDocumentError, match="readable .docx"):
        load_file(path)


def test_pdf_pages_are_joined(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "doc.pdf", ["Hello from a PDF.", "Second line here."])
    loaded = load_file(path)
    assert "Hello from a PDF." in loaded.text
    assert "Second line here." in loaded.text
    assert loaded.metadata["pages"] == 1


def test_pdf_with_no_extractable_text_loads_as_empty(tmp_path: Path) -> None:
    """A scanned PDF. There is no OCR in M1, so this is empty, not a parse failure."""
    path = write_pdf(tmp_path / "scan.pdf", [])
    assert load_file(path).text.strip() == ""


def test_corrupt_pdf_is_a_malformed_document(tmp_path: Path) -> None:
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4\nnot really a pdf")
    with pytest.raises(MalformedDocumentError, match="readable .pdf"):
        load_file(path)


def test_undecodable_text_file_is_a_malformed_document(tmp_path: Path) -> None:
    path = tmp_path / "bytes.txt"
    path.write_bytes(b"\xff\xfe\x00valid utf-8 this is not")
    with pytest.raises(MalformedDocumentError, match="not valid UTF-8"):
        load_file(path)


def test_unknown_extension_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "archive.zip"
    path.write_bytes(b"PK\x03\x04")
    with pytest.raises(UnsupportedFileTypeError, match="supported:"):
        load_file(path)


def test_extension_matching_ignores_case(tmp_path: Path) -> None:
    path = tmp_path / "SHOUTY.TXT"
    path.write_text("Fine.", encoding="utf-8")
    assert load_file(path).text == "Fine."
