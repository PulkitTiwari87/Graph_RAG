"""Typed application settings.

Everything is read from environment variables (prefix ``GRAPHRAG_``) and an optional ``.env`` file.
Secrets are ``SecretStr`` so they never show up in ``repr()``, logs or the health endpoint, and no
key is ever hardcoded. ``ANTHROPIC_API_KEY`` is also accepted under its standard name.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["anthropic", "gemini", "ollama", "none"]
EmbeddingProvider = Literal["sentence-transformers", "gemini", "ollama", "hashing", "none"]
VectorBackend = Literal["numpy", "qdrant"]
FusionMethod = Literal["rrf", "weighted"]


class Settings(BaseSettings):
    """All runtime configuration. Defaults give a working, offline-capable setup."""

    model_config = SettingsConfigDict(
        env_prefix="GRAPHRAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # a blank ``KEY=`` line, as in .env.example, means unset
        extra="ignore",
        populate_by_name=True,
    )

    # --- service -------------------------------------------------------------------------
    data_dir: Path = Path("data")
    log_level: str = "INFO"
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    max_upload_mb: int = Field(default=25, ge=1, le=1024)

    # --- LLM (answer generation, extraction, community summaries) -----------------------
    llm_provider: LLMProvider = "anthropic"
    # Complete as written - never append a date suffix, which 404s.
    llm_model: str = "claude-opus-5-6"
    # Bulk extraction can run on a different (e.g. cheaper) model; empty means "use llm_model".
    extraction_model: str = ""
    # "llm" asks llm_provider; "rules" is the model-free baseline in extraction/rules.py.
    extractor: Literal["llm", "rules"] = "llm"
    anthropic_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GRAPHRAG_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"),
    )
    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GRAPHRAG_GEMINI_API_KEY", "GEMINI_API_KEY"),
    )
    # Lite: the larger flash models were often overloaded (503) when this was chosen, 2026-12-25.
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    ollama_base_url: str = "http://127.0.0.1:11434"
    # A pulled Ollama model tag. No default: which models exist is up to the machine.
    ollama_model: str = ""
    llm_timeout_s: float = Field(default=120.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=0, le=10)

    # --- embeddings and vector store -----------------------------------------------------
    embedding_provider: EmbeddingProvider = "sentence-transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = Field(default=32, ge=1, le=1024)
    vector_backend: VectorBackend = "numpy"
    qdrant_url: str = ""  # empty = embedded (local path) mode

    # --- chunking ------------------------------------------------------------------------
    chunk_size: int = Field(default=1200, ge=100, description="target characters per chunk")
    chunk_overlap: int = Field(default=150, ge=0)

    # --- retrieval defaults (every one can be overridden per request) -------------------
    retrieval_top_k: int = Field(default=8, ge=1, le=100)
    traversal_depth: int = Field(default=2, ge=0, le=6)
    fusion_method: FusionMethod = "rrf"
    rrf_k: int = Field(default=60, ge=1)

    # --- validation ----------------------------------------------------------------------
    @field_validator("log_level")
    @classmethod
    def _log_level(cls, value: str) -> str:
        name = value.upper()
        if name not in logging.getLevelNamesMapping():
            raise ValueError(f"unknown log level {value!r}")
        return name

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    # --- derived -------------------------------------------------------------------------
    @property
    def db_path(self) -> Path:
        """SQLite file: documents, chunks, graph, provenance, communities."""
        return self.data_dir / "graphrag.sqlite3"

    @property
    def vector_path(self) -> Path:
        """Folder for the vector index (numpy arrays, or the embedded Qdrant store)."""
        return self.data_dir / "vectors"

    @property
    def effective_extraction_model(self) -> str:
        return self.extraction_model or self.llm_model

    def public_summary(self) -> dict[str, Any]:
        """The configuration that is safe to show in logs and the health endpoint (no secrets)."""
        return {
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "extractor": self.extractor,
            "extraction_model": self.effective_extraction_model,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "vector_backend": self.vector_backend,
            "fusion_method": self.fusion_method,
            "anthropic_key_configured": self.anthropic_api_key is not None,
            "gemini_model": self.gemini_model,
            "gemini_key_configured": self.gemini_api_key is not None,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, read once. Tests build ``Settings(...)`` directly instead."""
    return Settings()
