from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class IngestRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source_name: str = Field(default="user_input", min_length=1, max_length=255)
    source_reliability: float = Field(default=0.85, ge=0.0, le=1.0)
    context: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime | None = Field(default=None)


class ExtractedClaim(BaseModel):
    subject: str
    predicate: str
    object_value: str
    claim_text: str
    context: dict[str, str] = Field(default_factory=dict)
    temporal_hint: str | None = Field(default=None)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    depends_on_subjects: list[str] = Field(default_factory=list)


class ExtractedClaimsBatch(BaseModel):
    claims: list[ExtractedClaim] = Field(default_factory=list)


class ConflictDecision(BaseModel):
    action: Literal["REPLACE", "MODIFY", "COEXIST", "REJECT"]
    target_memory_id: str | None = Field(default=None)
    reasoning: str
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    refined_claim_text: str | None = Field(default=None)
    refined_object_value: str | None = Field(default=None)
    is_contradiction: bool = Field(default=False)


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
    workspace_id: str = "default"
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
    affected_memory_ids: list[str] = Field(default_factory=list)
    flagged_dependent_ids: list[str] = Field(default_factory=list)


class IngestResponse(BaseModel):
    raw_input: str
    source_name: str
    extracted_count: int
    results: list[IngestedClaimResult]


class PreviewClaimImpact(BaseModel):
    claim: ExtractedClaim
    action_taken: str
    predicted_status: str
    reasoning: str
    target_memory_id: str | None = None
    target_claim_text: str | None = None
    will_flag_dependent_ids: list[str] = Field(default_factory=list)
    will_flag_claims: list[str] = Field(default_factory=list)


class PreviewIngestResponse(BaseModel):
    raw_input: str
    source_name: str
    extracted_count: int
    previews: list[PreviewClaimImpact]


class GraphNodeResponse(BaseModel):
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


class MemoryGraphResponse(BaseModel):
    node_count: int
    edge_count: int
    as_of: datetime | None = None
    nodes: list[GraphNodeResponse]
    edges: list[MemoryEdgeResponse]


class MemoryProvenanceHistoryResponse(BaseModel):
    memory: MemoryResponse
    provenance_logs: list[ProvenanceResponse]
    outgoing_edges: list[MemoryEdgeResponse]
    incoming_edges: list[MemoryEdgeResponse]


class ResolveDependencyRequest(BaseModel):
    new_status: Literal["active", "historical"] = "active"
    reason: str = Field(default="Reviewed upstream dependency change.", min_length=1)
    source_name: str = Field(default="reviewer", min_length=1, max_length=255)


class ResolveConflictRequest(BaseModel):
    decision: Literal["accept", "reject"]
    reason: str = Field(default="Adjudicated disputed claim.", min_length=1)
    source_name: str = Field(default="adjudicator", min_length=1, max_length=255)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    context: dict[str, Any] = Field(default_factory=dict)
    as_of: datetime | None = Field(default=None)
    top_k: int = Field(default=5, ge=1, le=20)
    include_disputed: bool = Field(default=True)


class RetrievedMemoryItem(BaseModel):
    memory: MemoryResponse
    relevance_score: float
    context_match: bool
    related_notes: list[str] = Field(default_factory=list)


class QueryResponse(BaseModel):
    question: str
    answer: str
    as_of: datetime | None = None
    context_filter: dict[str, Any] = Field(default_factory=dict)
    retrieved_memories: list[RetrievedMemoryItem] = Field(default_factory=list)
    conflicts_detected: list[str] = Field(default_factory=list)
    latency_ms: float


class NaiveQueryResult(BaseModel):
    answer: str
    retrieved_claims: list[str] = Field(default_factory=list)
    latency_ms: float


class QueryCompareResponse(BaseModel):
    question: str
    memorymesh: QueryResponse
    naive_rag: NaiveQueryResult


class DemoRunRequest(BaseModel):
    scenario: Literal["payment_gateway", "company_policy", "personal_assistant"] = "payment_gateway"
    reset_first: bool = Field(default=True)
    use_live_llm: bool = Field(default=False)


class DemoStepResult(BaseModel):
    step: int
    raw_input: str
    source_name: str
    source_reliability: float
    context: dict[str, Any]
    timestamp: datetime
    ingest_result: IngestResponse


class DemoRunResponse(BaseModel):
    scenario: str
    steps_executed: int
    mode: str
    steps: list[DemoStepResult]
    graph: MemoryGraphResponse


class EvalRunRequest(BaseModel):
    use_live_llm: bool = Field(default=False)
