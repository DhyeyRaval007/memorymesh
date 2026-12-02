"""Pydantic v2 request, extraction, and response schemas."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class IngestRequest(BaseModel):
    """Raw input payload submitted to the memory ingestion pipeline."""

    text: str = Field(..., min_length=1, description="Natural-language text containing factual claims.")
    source_name: str = Field(default="user_input", min_length=1, max_length=255)
    source_reliability: float = Field(default=0.85, ge=0.0, le=1.0)
    context: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime | None = Field(
        default=None,
        description="Optional event timestamp (UTC ISO-8601). Defaults to current UTC time.",
    )


class ExtractedClaim(BaseModel):
    """Atomic claim extracted from raw input text."""

    subject: str = Field(..., description="Normalized snake_case entity or topic, e.g. 'server_a'.")
    predicate: str = Field(..., description="Normalized snake_case relation or attribute, e.g. 'python_version'.")
    object_value: str = Field(..., description="Value or target of the relation, e.g. 'Python 3.12'.")
    claim_text: str = Field(..., description="Standalone canonical sentence expressing the fact.")
    context: dict[str, str] = Field(
        default_factory=dict,
        description="Scope/context key-values such as env, region, team, or project.",
    )
    temporal_hint: str | None = Field(
        default=None,
        description="Optional temporal cue extracted from text, e.g. 'migrated', 'until 2025', 'currently'.",
    )
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    depends_on_subjects: list[str] = Field(
        default_factory=list,
        description="Optional subjects this claim logically depends on.",
    )


class ExtractedClaimsBatch(BaseModel):
    """Structured LLM output containing all atomic claims from an input."""

    claims: list[ExtractedClaim] = Field(default_factory=list)


class MemoryEdgeResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    source_id: str
    target_id: str
    relation_type: str
    reason: str | None
    confidence: float
    created_at: datetime


class ProvenanceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    memory_id: str
    source_name: str
    source_reliability: float
    raw_input: str
    action_taken: str
    reasoning: str | None
    timestamp: datetime


class MemoryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    subject: str
    predicate: str
    object_value: str
    claim_text: str
    context: dict[str, Any]
    status: str
    confidence: float
    valid_from: datetime
    valid_to: datetime | None
    dependency_flag: bool
    created_at: datetime
    updated_at: datetime


class MemoryDetailResponse(MemoryResponse):
    provenance_logs: list[ProvenanceResponse] = Field(default_factory=list)
    outgoing_edges: list[MemoryEdgeResponse] = Field(default_factory=list)
    incoming_edges: list[MemoryEdgeResponse] = Field(default_factory=list)


class IngestedClaimResult(BaseModel):
    memory: MemoryResponse
    action_taken: str
    reasoning: str


class IngestResponse(BaseModel):
    raw_input: str
    source_name: str
    extracted_count: int
    results: list[IngestedClaimResult]
