"""Job persistence. Like ``DocumentRepo``, the caller owns the transaction."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

from graphrag.domain.models import Job, JobStatus
from graphrag.storage.db import utc_text

_JOB_COLUMNS = "id, kind, status, progress, document_id, error, created_at, finished_at"


def _to_job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        kind=row["kind"],
        status=row["status"],
        progress=row["progress"],
        document_id=row["document_id"],
        error=row["error"],
        created_at=datetime.fromisoformat(row["created_at"]),
        finished_at=datetime.fromisoformat(row["finished_at"]) if row["finished_at"] else None,
    )


class JobRepo:
    """Reads and writes ``jobs``."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def insert(self, job: Job) -> None:
        self._conn.execute(
            f"INSERT INTO jobs ({_JOB_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                job.id,
                job.kind,
                job.status,
                job.progress,
                job.document_id,
                job.error,
                utc_text(job.created_at),
                utc_text(job.finished_at) if job.finished_at else None,
            ),
        )

    def get(self, job_id: str) -> Job | None:
        row = self._conn.execute(
            f"SELECT {_JOB_COLUMNS} FROM jobs WHERE id = ?", (job_id,)
        ).fetchone()
        return _to_job(row) if row else None

    def finish(
        self,
        job_id: str,
        *,
        status: JobStatus,
        document_id: str | None,
        progress: float,
        finished_at: datetime,
        error: str | None = None,
    ) -> None:
        """Close a job out.

        ``document_id`` is set here rather than at insert time: the job row is created before the
        document exists, and with ``PRAGMA foreign_keys=ON`` it has to start NULL.
        """
        self._conn.execute(
            "UPDATE jobs SET status = ?, document_id = ?, progress = ?, finished_at = ?, error = ?"
            " WHERE id = ?",
            (status, document_id, progress, utc_text(finished_at), error, job_id),
        )

    def fail_interrupted(self) -> int:
        """Fail ``ingest`` jobs left ``running``. Call at startup only; returns how many.

        ponytail: assumes one API process per database. With several workers, a starting one would
        fail another's live job until it finishes; that needs an owner or heartbeat column.
        """
        cursor = self._conn.execute(
            "UPDATE jobs SET status = 'failed', finished_at = ?, error = ?"
            " WHERE kind = 'ingest' AND status = 'running'",
            (datetime.now(UTC).isoformat(), "interrupted: the server stopped before it finished"),
        )
        return cursor.rowcount

    def set_progress(self, job_id: str, progress: float) -> None:
        self._conn.execute("UPDATE jobs SET progress = ? WHERE id = ?", (progress, job_id))

    def pending_extract(self, document_id: str) -> Job | None:
        """The queued or running extraction for this document, if there is one."""
        row = self._conn.execute(
            f"SELECT {_JOB_COLUMNS} FROM jobs WHERE kind = 'extract' AND document_id = ?"
            " AND status IN ('queued','running') LIMIT 1",
            (document_id,),
        ).fetchone()
        return _to_job(row) if row else None

    def claim_next_extract(self) -> Job | None:
        """Mark the oldest queued extraction ``running`` and return it. One statement, so atomic."""
        row = self._conn.execute(
            "UPDATE jobs SET status = 'running' WHERE id = (SELECT id FROM jobs"
            " WHERE kind = 'extract' AND status = 'queued' ORDER BY created_at, rowid LIMIT 1)"
            f" RETURNING {_JOB_COLUMNS}"
        ).fetchone()
        return _to_job(row) if row else None

    def requeue_interrupted_extractions(self) -> int:
        """At startup only: extraction resumes, so an interrupted job goes back in the queue."""
        cursor = self._conn.execute(
            "UPDATE jobs SET status = 'queued' WHERE kind = 'extract' AND status = 'running'"
        )
        return cursor.rowcount

    def latest_for_document(self, document_id: str) -> Job | None:
        row = self._conn.execute(
            f"SELECT {_JOB_COLUMNS} FROM jobs WHERE document_id = ?"
            " ORDER BY created_at DESC, rowid DESC LIMIT 1",  # ids are random; rowid is order
            (document_id,),
        ).fetchone()
        return _to_job(row) if row else None
