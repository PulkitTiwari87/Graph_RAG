"""Builds the configured ``LLMClient``. The one place that knows both providers."""

from __future__ import annotations

from graphrag.config import Settings
from graphrag.extraction.rules import RuleExtractor
from graphrag.llm.anthropic_client import AnthropicClient
from graphrag.llm.base import LLMClient, LLMUnavailableError
from graphrag.llm.gemini_client import GeminiClient
from graphrag.llm.ollama_client import OllamaClient


def build_extraction_client(settings: Settings) -> LLMClient:
    """The client for bulk extraction. Raises ``LLMUnavailableError`` when none is configured."""
    if settings.extractor == "rules":
        return RuleExtractor()
    return build_client(settings)


def build_client(settings: Settings) -> LLMClient:
    """The configured model, for extraction, answers, routing and summaries."""
    if settings.llm_provider == "anthropic":
        # Low effort: extraction is bulk work, and thinking counts against max_tokens.
        effort = None if settings.effective_extraction_model.startswith(
            "claude-haiku-4"
        ) else "low"
        return AnthropicClient(settings, model=settings.effective_extraction_model, effort=effort)
    if settings.llm_provider == "gemini":
        if settings.gemini_api_key is None:
            raise LLMUnavailableError("no Gemini key is configured (GEMINI_API_KEY in .env)")
        return GeminiClient(settings, model=settings.extraction_model or settings.gemini_model)
    if settings.llm_provider == "ollama":
        model = settings.extraction_model or settings.ollama_model
        if not model:
            raise LLMUnavailableError("set GRAPHRAG_OLLAMA_MODEL to a model you have pulled")
        return OllamaClient(settings, model=model)
    raise LLMUnavailableError("no LLM provider is configured (GRAPHRAG_LLM_PROVIDER=none)")
