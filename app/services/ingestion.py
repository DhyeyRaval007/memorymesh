from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.schemas.memory import IngestRequest, IngestResponse
from app.services.conflict_graph import (
    ClaimExtractorFn,
    ConflictClassifierFn,
    build_ingestion_graph,
    ensure_utc,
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
