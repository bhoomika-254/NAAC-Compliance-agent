"""Internal vector-store models used by Phase 3 infrastructure services."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.schemas import DocType


class ChunkMetadata(BaseModel):
    """Metadata stored in public.chunks, anchored on section_header."""

    section_header: str = Field(..., description="NAAC heading or section title")

    model_config = ConfigDict(extra="allow")

    @field_validator("section_header")
    @classmethod
    def validate_section_header(cls, value: str) -> str:
        """Ensure section_header is not blank."""
        normalized = value.strip()

        if not normalized:
            raise ValueError("section_header cannot be blank.")

        return normalized


class ChunkInsert(BaseModel):
    """Typed insert payload for the public.chunks table."""

    doc_type: DocType
    content: str
    metadata: ChunkMetadata
    embedding: list[float]

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        """Ensure chunk content is not blank."""
        normalized = value.strip()

        if not normalized:
            raise ValueError("content cannot be blank.")

        return normalized


class ChunkRecord(BaseModel):
    """Basic chunk record returned from fetch queries."""

    doc_type: DocType
    content: str
    metadata: dict[str, Any]


class ChunkMatch(ChunkRecord):
    """Similarity-search result with vector distance attached."""

    distance: float
