"""Queue an extraction and read a job back. Extraction is never started by ingestion itself,
because with a hosted provider it costs money."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Request

from graphrag.api.routes_documents import SettingsDep, request_connection
from graphrag.api.schemas import JobOut
from graphrag.domain.models import Job
from graphrag.storage.documents import DocumentRepo
from graphrag.storage.jobs import JobRepo

router = APIRouter(tags=["jobs"])


@router.post("/documents/{document_id}/extract", status_code=202)
def extract(request: Request, settings: SettingsDep, document_id: str) -> JobOut:
    """Queue extraction for an active document. Asking again while one is pending returns it."""
    with request_connection(settings) as conn:
        conn.execute("BEGIN IMMEDIATE")
        document = DocumentRepo(conn).get(document_id)
        if document is None:
            raise HTTPException(status_code=404, detail=f"no document {document_id}")
        if document.status != "active":
            raise HTTPException(
                status_code=409, detail=f"the document is {document.status}, not active"
            )
        jobs = JobRepo(conn)
        job = jobs.pending_extract(document_id)
        if job is None:
            job = Job(
                id=str(uuid.uuid4()),
                kind="extract",
                status="queued",
                document_id=document_id,
                created_at=datetime.now(UTC),
            )
            jobs.insert(job)
        conn.commit()
    request.app.state.worker.wake()
    return JobOut.of(job)


@router.get("/jobs/{job_id}")
def get_job(settings: SettingsDep, job_id: str) -> JobOut:
    with request_connection(settings) as conn:
        job = JobRepo(conn).get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    return JobOut.of(job)
