"""Shared fixtures: every test starts from a clean environment, never the developer's real keys."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from graphrag.api.app import create_app
from graphrag.config import Settings
from graphrag.storage.db import connect, migrate


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("GRAPHRAG_") or name.endswith("_API_KEY"):
            monkeypatch.delenv(name, raising=False)
    # The developer's .env holds real keys. No test may read it (an explicit _env_file still works).
    monkeypatch.setitem(Settings.model_config, "env_file", None)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings that point at a throwaway data folder and ignore any .env file."""
    return Settings(data_dir=tmp_path / "data", _env_file=None)


@pytest.fixture
def conn(settings: Settings) -> Iterator[sqlite3.Connection]:
    """A migrated, throwaway SQLite database. Migrations run once here, as they do at startup."""
    connection = connect(settings.db_path)
    migrate(connection)
    try:
        yield connection
    finally:
        connection.close()


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    """The real app against the throwaway data folder."""
    with TestClient(create_app(settings)) as test_client:
        yield test_client
