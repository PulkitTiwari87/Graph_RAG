"""The background worker: one thread that runs queued ``extract`` jobs, oldest first.

The queue is the ``jobs`` table, so a restart loses nothing.

ponytail: one thread, one process per database. More workers would need an owner column and a
heartbeat so that a starting process does not requeue another's live job.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import Callable
from datetime import UTC, datetime

from graphrag.config import Settings
from graphrag.domain.models import Job
from graphrag.extraction.extractor import extract_document
from graphrag.graph import refresh_index
from graphrag.llm.base import LLMClient, LLMError
from graphrag.storage.db import connect
from graphrag.storage.documents import DocumentRepo
from graphrag.storage.jobs import JobRepo

log = logging.getLogger("graphrag.worker")

ClientFactory = Callable[[Settings], LLMClient]


def run_job(
    conn: sqlite3.Connection,
    settings: Settings,
    job: Job,
    client_factory: ClientFactory,
    *,
    should_stop: Callable[[], bool] = lambda: False,
) -> None:
    """Run one claimed job to ``done`` or ``failed``. Stopped early, it stays ``running``."""
    jobs = JobRepo(conn)

    def finish(*, failed: bool, error: str | None, progress: float) -> None:
        jobs.finish(
            job.id,
            status="failed" if failed else "done",
            document_id=job.document_id,
            progress=progress,
            finished_at=datetime.now(UTC),
            error=error,
        )
        conn.commit()

    def on_progress(value: float) -> None:
        jobs.set_progress(job.id, value)
        conn.commit()

    document = DocumentRepo(conn).get(job.document_id or "")
    if document is None or document.status != "active":
        finish(failed=True, error="the document is no longer active", progress=0.0)
        return
    try:
        summary = extract_document(
            conn,
            client_factory(settings),
            document.id,
            on_progress=on_progress,
            should_stop=should_stop,
        )
    except LLMError as exc:
        conn.rollback()
        current = jobs.get(job.id)
        log.error("job %s failed: %s", job.id, exc)
        finish(failed=True, error=str(exc), progress=current.progress if current else 0.0)
        return
    except Exception as exc:
        conn.rollback()
        log.exception("job %s failed unexpectedly", job.id)
        finish(failed=True, error=f"unexpected error ({type(exc).__name__})", progress=0.0)
        return
    if summary.stopped:
        return
    try:
        refresh_index(conn, settings)
    except Exception:  # the extraction is stored; a rebuild can be asked for again
        conn.rollback()
        log.exception("job %s: the graph could not be rebuilt", job.id)
    note =f"{summary.failed} of {summary.total} chunks failed" if summary.failed else None
    all_failed = summary.failed > 0 and summary.failed == summary.total
    finish(failed=all_failed, error=note, progress=1.0)


class Worker:
    def __init__(self, settings: Settings, client_factory: ClientFactory) -> None:
        self._settings = settings
        self._client_factory = client_factory
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="graphrag-worker", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def wake(self) -> None:
        self._wake.set()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            try:
                ran = self._run_next()
            except (OSError, sqlite3.Error):
                log.exception("the job queue is unavailable")
                ran = False
            if not ran:
                self._wake.wait(timeout=5.0)

    def _run_next(self) -> bool:
        conn = connect(self._settings.db_path)
        try:
            job = JobRepo(conn).claim_next_extract()
            conn.commit()
            if job is None:
                return False
            run_job(
                conn, self._settings, job, self._client_factory, should_stop=self._stop.is_set
            )
            return True
        finally:
            conn.close()
