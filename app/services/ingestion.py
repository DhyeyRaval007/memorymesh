from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.db.models import Memory, MemoryStatus, ProvenanceAction
from app.schemas.memory import (
    ConflictDecision,
    IngestRequest,
    IngestResponse,
    PreviewClaimImpact,
    PreviewIngestResponse,
)
from app.services.conflict_graph import (
    ClaimExtractorFn,
    ConflictClassifierFn,
    build_ingestion_graph,
    collect_candidates_for_claim,
    contexts_overlap,
    ensure_utc,
    find_dependent_memories,
    normalize_key,
)
from app.services.vector_store import MemoryVectorStore


def ingest_text(
    db: Session,
    vector_store: MemoryVectorStore,
    payload: IngestRequest,
    extractor: ClaimExtractorFn,
    classifier: ConflictClassifierFn,
    workspace_id: str = "default",
) -> IngestResponse:
    event_time = ensure_utc(payload.timestamp) if payload.timestamp else datetime.now(timezone.utc)

    workflow = build_ingestion_graph(
        db=db,
        vector_store=vector_store,
        extractor=extractor,
        classifier=classifier,
    )
    final_state = workflow.invoke(
        {
            "workspace_id": workspace_id,
            "raw_input": payload.text,
            "source_name": payload.source_name,
            "source_reliability": payload.source_reliability,
            "default_context": payload.context,
            "event_time": event_time,
            "extracted_claims": [],
            "claim_index": 0,
            "current_claim": None,
            "candidates": [],
            "decision": None,
            "last_invalidated_ids": [],
            "last_result": None,
            "results": [],
        }
    )

    results = final_state["results"]
    return IngestResponse(
        raw_input=payload.text,
        source_name=payload.source_name,
        extracted_count=len(results),
        results=results,
    )


def preview_ingest_text(
    db: Session,
    vector_store: MemoryVectorStore,
    payload: IngestRequest,
    extractor: ClaimExtractorFn,
    classifier: ConflictClassifierFn,
    workspace_id: str = "default",
) -> PreviewIngestResponse:
    extracted = extractor(payload.text, payload.context)
    previews: list[PreviewClaimImpact] = []

    for claim in extracted:
        merged_ctx = {**payload.context, **claim.context}
        normalized_claim = claim.model_copy(
            update={
                "subject": normalize_key(claim.subject),
                "predicate": normalize_key(claim.predicate),
                "context": {k: str(v) for k, v in merged_ctx.items()},
            }
        )
        candidates = collect_candidates_for_claim(
            db=db,
            vector_store=vector_store,
            claim=normalized_claim,
            workspace_id=workspace_id,
        )

        if not candidates:
            decision = ConflictDecision(
                action="COEXIST",
                target_memory_id=None,
                reasoning="No conflicting or related active memories found.",
                confidence=round(
                    min(max((normalized_claim.confidence + payload.source_reliability) / 2.0, 0.0), 1.0),
                    3,
                ),
                is_contradiction=False,
            )
            action_taken = ProvenanceAction.CREATED.value
        else:
            decision = classifier(
                normalized_claim,
                payload.source_name,
                payload.source_reliability,
                candidates,
            )
            action_taken = decision.action

        candidate_ids = {c["id"] for c in candidates}
        target_id = decision.target_memory_id if decision.target_memory_id in candidate_ids else None
        target = db.get(Memory, target_id) if target_id else None

        if action_taken in ("REPLACE", "MODIFY", "REJECT") and target is None:
            action_taken = "COEXIST"

        predicted_status = MemoryStatus.ACTIVE.value
        invalidated_ids: list[str] = []

        if action_taken == "REJECT":
            predicted_status = MemoryStatus.REJECTED.value
        elif action_taken in ("REPLACE", "MODIFY") and target is not None:
            invalidated_ids.append(target.id)
        elif action_taken == "COEXIST" and target is not None:
            if decision.is_contradiction and contexts_overlap(normalized_claim.context, target.context):
                predicted_status = MemoryStatus.DISPUTED.value
                if target.status == MemoryStatus.ACTIVE.value:
                    invalidated_ids.append(target.id)

        dependents = find_dependent_memories(db, invalidated_ids) if invalidated_ids else []

        previews.append(
            PreviewClaimImpact(
                claim=normalized_claim,
                action_taken=action_taken,
                predicted_status=predicted_status,
                reasoning=decision.reasoning,
                target_memory_id=target.id if target else None,
                target_claim_text=target.claim_text if target else None,
                will_flag_dependent_ids=[dep.id for dep in dependents],
                will_flag_claims=[dep.claim_text for dep in dependents],
            )
        )

    return PreviewIngestResponse(
        raw_input=payload.text,
        source_name=payload.source_name,
        extracted_count=len(previews),
        previews=previews,
    )
