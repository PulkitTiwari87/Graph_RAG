from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from graphrag.config import Settings

SECRET = "sk-ant-secret-123"


def make(**kwargs: object) -> Settings:
    return Settings(_env_file=None, **kwargs)  # type: ignore[arg-type]


def test_defaults_work_without_any_configuration() -> None:
    s = make()
    assert (s.llm_provider, s.vector_backend, s.fusion_method) == ("anthropic", "numpy", "rrf")
    assert s.db_path == Path("data") / "graphrag.sqlite3"
    assert s.vector_path == Path("data") / "vectors"
    assert s.anthropic_api_key is None


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPHRAG_API_PORT", "9001")
    monkeypatch.setenv("GRAPHRAG_LLM_MODEL", "claude-haiku-5-5")
    s = make()
    assert (s.api_port, s.llm_model) == (9001, "claude-haiku-5-5")


def test_dotenv_file_is_read(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "GRAPHRAG_TRAVERSAL_DEPTH=4\nGRAPHRAG_FUSION_METHOD=weighted\n", encoding="utf-8"
    )
    s = Settings(_env_file=env)
    assert (s.traversal_depth, s.fusion_method) == (4, "weighted")


def test_anthropic_key_is_read_under_its_standard_name_and_never_leaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    s = make()
    assert s.anthropic_api_key is not None
    assert s.anthropic_api_key.get_secret_value() == SECRET
    for text in (repr(s), str(s), str(s.public_summary())):
        assert SECRET not in text
    assert s.public_summary()["anthropic_key_configured"] is True


def test_prefixed_key_name_also_works(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPHRAG_ANTHROPIC_API_KEY", SECRET)
    s = make()
    assert s.anthropic_api_key is not None and s.anthropic_api_key.get_secret_value() == SECRET


def test_missing_key_is_reported_as_not_configured() -> None:
    assert make().public_summary()["anthropic_key_configured"] is False


def test_extraction_model_falls_back_to_the_main_model() -> None:
    assert make(llm_model="m1").effective_extraction_model == "m1"
    assert make(llm_model="m1", extraction_model="m2").effective_extraction_model == "m2"


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError, match="chunk_overlap"):
        make(chunk_size=200, chunk_overlap=200)


@pytest.mark.parametrize(
    "bad",
    [
        {"log_level": "loud"},
        {"api_port": 0},
        {"api_port": 70000},
        {"llm_provider": "skynet"},
        {"vector_backend": "pinecone"},
        {"retrieval_top_k": 0},
    ],
)
def test_invalid_values_are_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        make(**bad)


def test_log_level_is_normalised() -> None:
    assert make(log_level="debug").log_level == "DEBUG"
