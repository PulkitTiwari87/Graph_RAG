"""FastAPI application factory.

Route handlers stay thin: they validate input, call a service, and shape the response. Errors always
use one JSON shape: ``{"error": {"code", "message", "request_id", "details"?}}``.
"""

from __future__ import annotations

import logging
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from graphrag import __version__
from graphrag.api.routes_documents import INGESTION_STATUS
from graphrag.api.routes_documents import router as documents_router
from graphrag.api.routes_jobs import router as jobs_router
from graphrag.api.routes_knowledge import router as knowledge_router
from graphrag.config import Settings, get_settings
from graphrag.extraction.worker import ClientFactory, Worker
from graphrag.ingestion.errors import IngestionError
from graphrag.llm.factory import build_extraction_client
from graphrag.logging_setup import configure_logging, request_id_var
from graphrag.storage.db import connect, migrate
from graphrag.storage.jobs import JobRepo

log = logging.getLogger("graphrag.api")
WEB = Path(__file__).resolve().parent.parent / "web"


def _error(
    status: int, code: str, message: str, details: Any = None
) -> JSONResponse:
    body: dict[str, Any] = {
        "error": {"code": code, "message": message, "request_id": request_id_var.get()}
    }
    if details is not None:
        body["error"]["details"] = details
    return JSONResponse(status_code=status, content=body)


def _check_storage(data_dir: Path) -> str | None:
    """Return None when the data folder is writable, else a short reason."""
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=data_dir):
            pass
    except OSError as exc:
        return exc.strerror or type(exc).__name__
    return None


def _health_router(settings: Settings) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["system"])

    @router.get("/health")
    def health() -> JSONResponse:
        """Liveness and basic readiness. Later milestones add graph, vector and LLM checks."""
        problem = _check_storage(settings.data_dir)
        components = {"storage": {"ok": problem is None, **({"error": problem} if problem else {})}}
        ok = all(c["ok"] for c in components.values())
        return JSONResponse(
            status_code=200 if ok else 503,
            content={
                "status": "ok" if ok else "degraded",
                "version": __version__,
                "components": components,
                "config": settings.public_summary(),
            },
        )

    return router


def create_app(
    settings: Settings | None = None, *, llm_factory: ClientFactory = build_extraction_client
) -> FastAPI:
    """Build the app. Pass ``settings`` in tests; production reads the environment."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    worker = Worker(settings, llm_factory)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        worker.start()
        try:
            yield
        finally:
            worker.stop()

    app = FastAPI(
        lifespan=lifespan,
        title="GraphRAG",
        version=__version__,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    app.state.settings = settings
    app.state.worker = worker

    # Once, at startup - never per request. Requests open their own short-lived connection.
    # Unreachable storage must not stop the app from starting: /api/health is what reports that,
    # and it cannot report anything if the factory raises.
    try:
        startup_conn = connect(settings.db_path)
    except OSError as exc:
        log.error("database at %s is unavailable: %s", settings.db_path, exc)
    else:
        try:
            migrate(startup_conn)
            interrupted = JobRepo(startup_conn).fail_interrupted()
            resumed = JobRepo(startup_conn).requeue_interrupted_extractions()
            startup_conn.commit()
            if resumed:
                log.info("requeued %d interrupted extraction job(s)", resumed)
            if interrupted:
                log.warning("marked %d interrupted ingest job(s) failed", interrupted)
        finally:
            startup_conn.close()

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        token = request_id_var.set(rid)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("%s %s failed", request.method, request.url.path)
            raise
        else:
            response.headers["x-request-id"] = rid
            log.info(
                "%s %s -> %s (%.1f ms)",
                request.method,
                request.url.path,
                response.status_code,
                (time.perf_counter() - started) * 1000,
            )
            return response
        finally:
            request_id_var.reset(token)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {"where": ".".join(str(p) for p in e["loc"]), "problem": e["msg"]} for e in exc.errors()
        ]
        return _error(422, "validation_error", "The request is not valid.", details)

    @app.exception_handler(IngestionError)
    async def ingestion_error(_: Request, exc: IngestionError) -> JSONResponse:
        """One handler for the whole family: Starlette walks the MRO to find it."""
        status, code = INGESTION_STATUS.get(type(exc), (422, "ingestion_error"))
        # When the pipeline recorded a failed document and job before re-raising, point at them so
        # the caller can read the failure back from GET /documents/{id}.
        rows = {k: v for k, v in (("document_id", exc.document_id), ("job_id", exc.job_id)) if v}
        return _error(status, code, str(exc), rows or None)

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        # The log has the traceback and the request id; the client never sees internals.
        return _error(500, "internal_error", "Something went wrong on our side.")

    app.include_router(_health_router(settings))
    # Everything the API serves sits under /api (GRAPHRAG_ARCHITECTURE.md), health included.
    app.include_router(documents_router, prefix="/api")
    app.include_router(jobs_router, prefix="/api")
    app.include_router(knowledge_router, prefix="/api")

    # The pages: how it works at /, the app at /app, their files under /static.
    @app.get("/", include_in_schema=False)
    def landing() -> FileResponse:
        return FileResponse(WEB / "landing.html")

    @app.get("/app", include_in_schema=False)
    def web_app() -> FileResponse:
        return FileResponse(WEB / "index.html")

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app
