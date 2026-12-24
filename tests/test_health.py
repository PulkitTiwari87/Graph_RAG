from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from graphrag.api.app import create_app
from graphrag.config import Settings


def test_health_is_ok_with_working_storage(settings: Settings) -> None:
    client = TestClient(create_app(settings))
    response = client.get("/api/health")
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "ok"
    assert body["components"]["storage"]["ok"] is True
    assert body["config"]["llm_provider"] == "anthropic"
    assert "version" in body
    assert response.headers["x-request-id"]


def test_request_id_from_the_caller_is_echoed(settings: Settings) -> None:
    client = TestClient(create_app(settings))
    response = client.get("/api/health", headers={"x-request-id": "abc123"})
    assert response.headers["x-request-id"] == "abc123"


def test_health_never_exposes_the_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-topsecret")
    client = TestClient(create_app(Settings(data_dir=tmp_path, _env_file=None)))
    response = client.get("/api/health")
    assert "sk-ant-topsecret" not in response.text
    assert response.json()["config"]["anthropic_key_configured"] is True


def test_health_reports_degraded_when_storage_is_not_writable(tmp_path: Path) -> None:
    blocker = tmp_path / "a-file"
    blocker.write_text("not a folder", encoding="utf-8")
    client = TestClient(create_app(Settings(data_dir=blocker / "sub", _env_file=None)))
    response = client.get("/api/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"
    assert response.json()["components"]["storage"]["ok"] is False


def test_unknown_route_uses_the_error_shape(settings: Settings) -> None:
    client = TestClient(create_app(settings))
    response = client.get("/api/nope")
    error = response.json()["error"]
    assert response.status_code == 404
    assert error["code"] == "http_error"
    assert error["request_id"] == response.headers["x-request-id"]


def test_unexpected_errors_do_not_leak_internals(settings: Settings) -> None:
    app = create_app(settings)

    @app.get("/api/boom")
    def boom() -> None:
        raise RuntimeError("secret internals")

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get("/api/boom")
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "secret internals" not in response.text
