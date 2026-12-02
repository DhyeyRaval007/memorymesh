"""Day 1 ingestion pipeline: extract atomic claims and commit to Postgres + Chroma."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import EdgeType, Memory, MemoryEdge, MemoryStatus, ProvenanceAction, ProvenanceLog
from app.schemas.memory import ExtractedClaim, IngestedClaimResult, IngestRequest, IngestResponse, MemoryResponse
from app.services.vector_store import MemoryVectorStore

ClaimExtractorFn = Callable[[str, dict], list[ExtractedClaim]]


def _normalize_key(value: str) -> str:
    return "_".join(value.strip().lower().split())


def ingest_text(
    db: Session,
    vector_store: MemoryVectorStore,
    payload: IngestRequest,
    extractor: ClaimExtractorFn,
) -> IngestResponse:
    """Extract atomic claims from raw input and persist initial memories, edges, and provenance."""
    event_time = payload.timestamp or datetime.now(timezone.utc)
    if event_time.tzinfo is None:
        event_time = event_time.replace(tzinfo=timezone.utc)

    extracted = extractor(payload.text, payload.context)
    results: list[IngestedClaimResult] = []

    for claim in extracted:
        merged_context = {**payload.context, **claim.context}
        subject = _normalize_key(claim.subject)
        predicate = _normalize_key(claim.predicate)

        memory = Memory(
            subject=subject,
            predicate=predicate,
            object_value=claim.object_value.strip(),
            claim_text=claim.claim_text.strip(),
            context=merged_context,
            status=MemoryStatus.ACTIVE.value,
            confidence=round(min(max((claim.confidence + payload.source_reliability) / 2.0, 0.0), 1.0), 3),
            valid_from=event_time,
            valid_to=None,
            dependency_flag=False,
        )
        db.add(memory)
        db.flush()

        # Link any explicit subject dependencies to currently active memories.
        for dep_subject in claim.depends_on_subjects:
            norm_dep = _normalize_key(dep_subject)
            if not norm_dep or norm_dep == subject:
                continue
            target = db.scalar(
                select(Memory)
                .where(Memory.subject == norm_dep, Memory.status == MemoryStatus.ACTIVE.value)
                .order_by(Memory.created_at.desc())
            )
            if target is not None:
                db.add(
                    MemoryEdge(
                        source_id=memory.id,
                        target_id=target.id,
                        relation_type=EdgeType.DEPENDS_ON.value,
                        reason=f"Extracted dependency from '{subject}' to '{norm_dep}'.",
                        confidence=memory.confidence,
                    )
                )

        reasoning = "Initial Day 1 ingestion (conflict resolution engine scheduled for Day 2)."
        db.add(
            ProvenanceLog(
                memory_id=memory.id,
                source_name=payload.source_name,
                source_reliability=payload.source_reliability,
                raw_input=payload.text,
                action_taken=ProvenanceAction.CREATED.value,
                reasoning=reasoning,
                timestamp=event_time,
            )
        )

        db.commit()
        db.refresh(memory)

        vector_store.upsert_memory(
            memory_id=memory.id,
            claim_text=memory.claim_text,
            subject=memory.subject,
            predicate=memory.predicate,
            status=memory.status,
            confidence=memory.confidence,
            context=memory.context,
        )

        results.append(
            IngestedClaimResult(
                memory=MemoryResponse.model_validate(memory),
                action_taken=ProvenanceAction.CREATED.value,
                reasoning=reasoning,
            )
        )

    return IngestResponse(
        raw_input=payload.text,
        source_name=payload.source_name,
        extracted_count=len(results),
        results=results,
    )
