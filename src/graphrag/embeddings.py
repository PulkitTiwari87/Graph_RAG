"""Embedder interface and its implementations.

``HashingEmbedder`` needs no model and no download: it matches words, not meaning. It is what the
demo and the evaluation use when no embedding model is installed, and it is labelled as such. The
Ollama and sentence-transformers embedders are the semantic routes (D3).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Protocol

import httpx
import numpy as np

from graphrag.config import Settings
from graphrag.llm.base import LLMError
from graphrag.llm.gemini_client import gemini_http, post

_STOP_TEXT = (
    "a an and are as at be been but by did do does for from had has have how in into is it its of "
    "on or that the their them there these this those to was were what when where which who whom "
    "why will with would"
)
_STOPWORDS = frozenset(_STOP_TEXT.split())


class EmbeddingError(Exception):
    """The embedder cannot produce vectors."""


class Embedder(Protocol):
    @property
    def model(self) -> str:
        """Recorded with every vector, so two models' vectors are never compared."""
        ...

    def embed(self, texts: list[str]) -> np.ndarray:
        """One L2-normalised row per text."""
        ...


def words(text: str) -> list[str]:
    """Casefolded content words."""
    return [w for w in re.findall(r"\w+", text.casefold()) if w not in _STOPWORDS]


def _normalised(matrix: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.asarray(matrix / np.where(lengths == 0, 1, lengths), dtype=np.float32)


class HashingEmbedder:
    """Hashed bag of words and word pairs. Stateless, so a cached vector never goes stale."""

    model = "hashing-words-v1"

    def __init__(self, dimensions: int = 4096) -> None:
        self._dimensions = dimensions

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self._dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = words(text)
            counts: Counter[str] = Counter(tokens)
            counts.update(f"{a} {b}" for a, b in zip(tokens, tokens[1:], strict=False))
            for feature, count in counts.items():
                # hashlib, not hash(): Python's hash of a string differs between processes.
                digest = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest())
                sign = 1.0 if digest >> 63 else -1.0
                weight = (0.5 if " " in feature else 1.0) * (1 + math.log(count))
                matrix[row, digest % self._dimensions] += sign * weight
        return _normalised(matrix)


class OllamaEmbedder:
    """A local embedding model served by Ollama."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        timeout: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self._client = client or httpx.Client(base_url=base_url, timeout=timeout)

    def embed(self, texts: list[str]) -> np.ndarray:
        try:
            response = self._client.post("/api/embed", json={"model": self.model, "input": texts})
            response.raise_for_status()
            matrix = np.asarray(response.json()["embeddings"], dtype=np.float32)
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise EmbeddingError(f"Ollama could not embed with {self.model}: {exc}") from exc
        return _normalised(matrix)


class SentenceTransformerEmbedder:
    """A local sentence-transformers model. The package is an opt-in extra (it pulls torch)."""

    def __init__(self, model: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed (extra 'local-embeddings'); "
                "set GRAPHRAG_EMBEDDING_PROVIDER=hashing for word matching without a model"
            ) from exc
        self.model = model
        self._model = SentenceTransformer(model)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float32)


class GeminiEmbedder:
    """Gemini's embedding model: matches meaning. Text is sent to Google."""

    BATCH = 100
    DIMENSIONS = 768

    def __init__(self, settings: Settings, *, client: httpx.Client | None = None) -> None:
        self._settings = settings
        self._name = settings.gemini_embedding_model
        self.model = f"{self._name}@{self.DIMENSIONS}"
        self._client = client or gemini_http(settings)
        #: One query is embedded several times while it is answered; ask the service once.
        self._recent: dict[str, np.ndarray] = {}

    def embed(self, texts: list[str]) -> np.ndarray:
        if len(texts) != 1:
            return self._request(texts)
        if texts[0] not in self._recent:
            if len(self._recent) >= 256:
                self._recent.pop(next(iter(self._recent)))
            self._recent[texts[0]] = self._request(texts)
        return self._recent[texts[0]]

    def _request(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH):
            requests = [
                {
                    "model": f"models/{self._name}",
                    "content": {"parts": [{"text": text}]},
                    "outputDimensionality": self.DIMENSIONS,
                }
                for text in texts[start : start + self.BATCH]
            ]
            try:
                reply = post(
                    self._client,
                    self._settings,
                    f"models/{self._name}:batchEmbedContents",
                    {"requests": requests},
                )
                rows += [e["values"] for e in reply["embeddings"]]
            except (LLMError, KeyError, ValueError) as exc:
                raise EmbeddingError(f"Gemini could not embed: {exc}") from exc
        return _normalised(np.asarray(rows, dtype=np.float32))


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "gemini":
        if settings.gemini_api_key is None:
            raise EmbeddingError("no Gemini key is configured (GEMINI_API_KEY in .env)")
        return GeminiEmbedder(settings)
    if settings.embedding_provider == "hashing":
        return HashingEmbedder()
    if settings.embedding_provider == "ollama":
        return OllamaEmbedder(
            settings.ollama_base_url, settings.embedding_model, timeout=settings.llm_timeout_s
        )
    if settings.embedding_provider == "sentence-transformers":
        return SentenceTransformerEmbedder(settings.embedding_model)
    raise EmbeddingError("no embedding provider is configured (GRAPHRAG_EMBEDDING_PROVIDER=none)")
