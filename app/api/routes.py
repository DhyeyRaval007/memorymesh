from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select, text
from sqlalchemy.orm import Session, selectinload

from app.config import get_settings
from app.db.models import Memory
from app.db.session import get_db
from app.schemas.memory import (
    IngestRequest,
    IngestResponse,
    MemoryDetailResponse,
    MemoryGraphResponse,
    MemoryProvenanceHistoryResponse,
    MemoryResponse,
    ResolveDependencyRequest,
)
from app.services.conflict_graph import ClaimExtractorFn, ConflictClassifierFn
from app.services.graph_service import (
    get_memory_graph,
    get_memory_provenance,
    query_memories,
    resolve_dependency_flag,
)
from app.services.ingestion import ingest_text
from app.services.llm import classify_conflict, extract_claims, get_embeddings
from app.services.vector_store import MemoryVectorStore

router = APIRouter()


def get_vector_store() -> MemoryVectorStore:
    return MemoryVectorStore(embeddings=get_embeddings())


def get_claim_extractor() -> ClaimExtractorFn:
    return extract_claims


def get_conflict_classifier() -> ConflictClassifierFn:
    return classify_conflict


@router.get("/health")
def health_check(db: Session = Depends(get_db)) -> dict:
    settings = get_settings()
    db.execute(text("SELECT 1"))
    return {
        "status": "ok",
        "app": settings.app_name,
        "llm_provider": settings.llm_provider,
        "database_dialect": db.bind.dialect.name if db.bind else "unknown",
    }


@router.post("/memories/ingest", response_model=IngestResponse)
def ingest_memory(
    payload: IngestRequest,
    db: Session = Depends(get_db),
    vector_store: MemoryVectorStore = Depends(get_vector_store),
    extractor: ClaimExtractorFn = Depends(get_claim_extractor),
    classifier: ConflictClassifierFn = Depends(get_conflict_classifier),
) -> IngestResponse:
    try:
        return ingest_text(
            db=db,
            vector_store=vector_store,
            payload=payload,
            extractor=extractor,
            classifier=classifier,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/memories", response_model=list[MemoryResponse])
def list_memories(
    status: str | None = Query(default=None),
    subject: str | None = Query(default=None),
    as_of: datetime | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[MemoryResponse]:
    return query_memories(db=db, status=status, subject=subject, as_of=as_of, limit=limit)


@router.get("/memories/graph", response_model=MemoryGraphResponse)
def read_memory_graph(
    as_of: datetime | None = Query(default=None),
    include_rejected: bool = Query(default=False),
    subject: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> MemoryGraphResponse:
    return get_memory_graph(
        db=db,
        as_of=as_of,
        include_rejected=include_rejected,
        subject=subject,
    )


@router.get("/memories/{memory_id}", response_model=MemoryDetailResponse)
def get_memory_detail(memory_id: str, db: Session = Depends(get_db)) -> MemoryDetailResponse:
    stmt = (
        select(Memory)
        .where(Memory.id == memory_id)
        .options(
            selectinload(Memory.provenance_logs),
            selectinload(Memory.outgoing_edges),
            selectinload(Memory.incoming_edges),
        )
    )
    memory = db.scalar(stmt)
    if memory is None:
        raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
    return MemoryDetailResponse.model_validate(memory)


@router.get("/memories/{memory_id}/provenance", response_model=MemoryProvenanceHistoryResponse)
def read_memory_provenance(
    memory_id: str,
    db: Session = Depends(get_db),
) -> MemoryProvenanceHistoryResponse:
    history = get_memory_provenance(db=db, memory_id=memory_id)
    if history is None:
        raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
    return history


@router.post("/memories/{memory_id}/resolve-dependency", response_model=MemoryResponse)
def resolve_dependency(
    memory_id: str,
    payload: ResolveDependencyRequest,
    db: Session = Depends(get_db),
    vector_store: MemoryVectorStore = Depends(get_vector_store),
) -> MemoryResponse:
    updated = resolve_dependency_flag(
        db=db,
        vector_store=vector_store,
        memory_id=memory_id,
        payload=payload,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
    return updated
