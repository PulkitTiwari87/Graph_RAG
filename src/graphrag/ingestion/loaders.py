"""File loaders, dispatched by extension.

Every loader returns plain text plus a little metadata. Library-specific exceptions are caught and
re-raised as ``IngestionError`` subclasses, so callers never have to know that ``pypdf`` or
``python-docx`` exist. ``.docx`` and ``.pdf`` need the ``.[docs]`` extra; when it is missing the
``ImportError`` surfaces as ``UnsupportedFileTypeError`` (in that install the type genuinely is
not supported) rather than crashing the request.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from graphrag.ingestion.errors import (
    IngestionError,
    MalformedDocumentError,
    UnsupportedFileTypeError,
)

log = logging.getLogger("graphrag.ingestion.loaders")


class LoadedDocument(BaseModel):
    """Raw text pulled out of a file, before cleaning."""

    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Loader(Protocol):
    def load(self, path: Path) -> LoadedDocument: ...


def _read_text(path: Path) -> str:
    # utf-8-sig, not utf-8: Excel writes CSVs with a BOM, and a kept BOM becomes part of the first
    # column name (``﻿name``) or the first character of chunk 0. Reads a file without a BOM
    # identically to plain utf-8.
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise MalformedDocumentError(f"{path.name} is not valid UTF-8 text") from exc


def load_text(path: Path) -> LoadedDocument:
    """``.txt``, ``.md``, ``.markdown``: taken as-is. M1 does not parse markdown structure."""
    return LoadedDocument(text=_read_text(path), metadata={"loader": "text"})


def load_csv(path: Path) -> LoadedDocument:
    """One line per row, ``"col: val | col: val"``, so a row stays one readable unit."""
    raw = _read_text(path)
    reader = csv.DictReader(io.StringIO(raw))
    try:
        rows = list(reader)
    except csv.Error as exc:
        raise MalformedDocumentError(f"{path.name} is not readable CSV: {exc}") from exc
    # DictReader collects fields beyond the header under the key None. They are not ingested.
    extra = sum(
        1
        for row in rows
        if any(value for key, values in row.items() if key is None for value in values)
    )
    if extra:
        log.warning(
            "%s: %d row(s) have more fields than the header; the extra values were dropped",
            path.name,
            extra,
        )
    lines = [
        " | ".join(f"{key}: {value}" for key, value in row.items() if key is not None and value)
        for row in rows
    ]
    lines = [line for line in lines if line]
    return LoadedDocument(
        text="\n".join(lines),
        metadata={"loader": "csv", "rows": len(lines), "columns": reader.fieldnames or []},
    )


def load_json(path: Path) -> LoadedDocument:
    """Re-serialised with indentation: keeps the structure visible for later extraction."""
    raw = _read_text(path)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise MalformedDocumentError(f"{path.name} is not valid JSON: {exc}") from exc
    return LoadedDocument(
        text=json.dumps(data, indent=2, ensure_ascii=False), metadata={"loader": "json"}
    )


def load_docx(path: Path) -> LoadedDocument:
    try:
        import docx
    except ImportError as exc:  # the .[docs] extra is not installed
        raise UnsupportedFileTypeError(
            ".docx needs the '[docs]' extra (python-docx), which is not installed"
        ) from exc
    try:
        paragraphs = [p.text for p in docx.Document(str(path)).paragraphs]
    except Exception as exc:  # python-docx raises several unrelated types on a corrupt file
        raise MalformedDocumentError(f"{path.name} is not a readable .docx: {exc}") from exc
    text = "\n\n".join(p for p in paragraphs if p.strip())
    return LoadedDocument(
        text=text, metadata={"loader": "docx", "paragraphs": len(paragraphs)}
    )


def load_pdf(path: Path) -> LoadedDocument:
    try:
        import pypdf
    except ImportError as exc:  # the .[docs] extra is not installed
        raise UnsupportedFileTypeError(
            ".pdf needs the '[docs]' extra (pypdf), which is not installed"
        ) from exc
    try:
        pages = [page.extract_text() or "" for page in pypdf.PdfReader(str(path)).pages]
    except Exception as exc:  # pypdf raises several unrelated types on a corrupt file
        raise MalformedDocumentError(f"{path.name} is not a readable .pdf: {exc}") from exc
    # A scanned PDF yields empty strings here. There is no OCR in M1, so the pipeline's
    # empty-content check reports it as an empty document rather than a parse failure.
    return LoadedDocument(
        text="\n\n".join(pages), metadata={"loader": "pdf", "pages": len(pages)}
    )


LOADERS = {
    ".txt": load_text,
    ".text": load_text,
    ".md": load_text,
    ".markdown": load_text,
    ".csv": load_csv,
    ".json": load_json,
    ".docx": load_docx,
    ".pdf": load_pdf,
}

SUPPORTED_SUFFIXES = frozenset(LOADERS)


def load_file(path: Path) -> LoadedDocument:
    """Dispatch on the suffix. Raises only ``IngestionError`` subclasses for a bad input."""
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        known = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise UnsupportedFileTypeError(
            f"cannot load {path.suffix or path.name!r}; supported: {known}"
        )
    if not path.is_file():
        raise IngestionError(f"no such file: {path.name}")
    loaded = loader(path)
    loaded.metadata["source_suffix"] = path.suffix.lower()
    return loaded
