"""The extraction JSON schema, and validation of what a model actually sends back.

The schema constrains decoding where the provider can. It carries no numeric or length limits,
because structured output does not accept them everywhere, so those are checked here, item by item:
one bad entity is dropped with a logged reason and the rest of the chunk survives.
"""

from __future__ import annotations

import logging
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from graphrag.llm.base import LLMOutputError

log = logging.getLogger("graphrag.extraction")
_Item = TypeVar("_Item", bound=BaseModel)


class EntityCandidate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=1)
    type: str = Field(min_length=1)
    description: str = ""
    confidence: float = Field(ge=0, le=1)


class RelationshipCandidate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    type: str = Field(min_length=1)
    description: str = ""
    supporting_text: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)


class Extraction(BaseModel):
    entities: list[EntityCandidate] = Field(default_factory=list)
    relationships: list[RelationshipCandidate] = Field(default_factory=list)


def _object(**properties: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {name: {"type": kind} for name, kind in properties.items()},
        "required": list(properties),
        "additionalProperties": False,
    }


EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": _object(name="string", type="string", description="string",
                             confidence="number"),
        },
        "relationships": {
            "type": "array",
            "items": _object(source="string", target="string", type="string",
                             description="string", supporting_text="string", confidence="number"),
        },
    },
    "required": ["entities", "relationships"],
    "additionalProperties": False,
}


def _valid_items(items: list[Any], model: type[_Item], chunk_id: str) -> list[_Item]:
    kept: list[_Item] = []
    for index, item in enumerate(items):
        try:
            kept.append(model.model_validate(item))
        except ValidationError as exc:
            # Field names and error kinds only: the values are document text.
            reasons = ", ".join(
                f"{'.'.join(map(str, e['loc'])) or 'item'}: {e['type']}" for e in exc.errors()
            )
            log.warning(
                "chunk %s: dropped %s #%d (%s)", chunk_id, model.__name__, index, reasons
            )
    return kept


def parse_extraction(reply: dict[str, Any], *, chunk_id: str) -> Extraction:
    """Validate a reply. ``LLMOutputError`` when it does not have the two lists at all."""
    entities, relationships = reply.get("entities"), reply.get("relationships")
    if not isinstance(entities, list) or not isinstance(relationships, list):
        raise LLMOutputError("the reply has no 'entities' and 'relationships' lists")
    return Extraction(
        entities=_valid_items(entities, EntityCandidate, chunk_id),
        relationships=_valid_items(relationships, RelationshipCandidate, chunk_id),
    )
