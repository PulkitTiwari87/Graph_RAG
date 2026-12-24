"""The only exceptions the ingestion pipeline raises.

The API layer maps these to HTTP status codes; nothing in here knows about HTTP, so the domain never
raises ``HTTPException`` itself (CLAUDE.md: transport stays out of business logic).
"""

from __future__ import annotations


class IngestionError(Exception):
    """Base class. Registering one FastAPI handler on this covers every subclass below.

    ``document_id`` and ``job_id`` are set by the pipeline when it recorded a failed document and
    job before re-raising, so the API can tell the caller which rows to look at. They stay ``None``
    for errors raised during plain input validation, where nothing was written.
    """

    document_id: str | None = None
    job_id: str | None = None


class UnsupportedFileTypeError(IngestionError):
    """The file extension has no loader."""


class FileTooLargeError(IngestionError):
    """The upload exceeds ``settings.max_upload_mb``."""


class MalformedDocumentError(IngestionError):
    """A loader could not parse the file (bad JSON, corrupt docx/pdf, undecodable bytes)."""


class EmptyDocumentError(IngestionError):
    """The file parsed, but cleaning left no text (blank file, or a scanned PDF with no text)."""
