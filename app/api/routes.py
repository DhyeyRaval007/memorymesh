"""FastAPI routes for Day 1: health, memory ingestion, and memory inspection."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select, text
from sqlalchemy.orm import Session, selectinload

from app.config import get_settings
from app.db.models import Memory
from app.db.session import get_db
from app.schemas.memory import IngestRequest, IngestResponse, MemoryDetailResponse, MemoryResponse
from app.services.ingestion import ClaimExtractorFn, ingest_text
from app.services.llm import extract_claims, get_embeddings
from app.services.vector_store import MemoryVectorStore

router = APIRouter()


def get_vector_store() -> MemoryVectorStore:
    """Dependency providing the persistent Chroma memory vector store."""
    return MemoryVectorStore(embeddings=get_embeddings())


def get_claim_extractor() -> ClaimExtractorFn:
    """Dependency providing the LLM claim extraction function."""
    return extract_claims


@router.get("/health")
def health_check(db: Session = Depends(get_db)) -> dict:
    """Check database connectivity and active LLM provider configuration."""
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
) -> IngestResponse:
    """Extract atomic claims from raw text and store them with provenance."""
    try:
        return ingest_text(db=db, vector_store=vector_store, payload=payload, extractor=extractor)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/memories", response_model=list[MemoryResponse])
def list_memories(
    status: str | None = Query(default=None, description="Filter by status, e.g. active or historical."),
    subject: str | None = Query(default=None, description="Filter by normalized subject."),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[MemoryResponse]:
    """List stored memories with optional status and subject filters."""
    stmt = select(Memory).order_by(Memory.created_at.desc()).limit(limit)
    if status:
        stmt = stmt.where(Memory.status == status)
    if subject:
        stmt = stmt.where(Memory.subject == "_".join(subject.strip().lower().split()))
    rows = db.scalars(stmt).all()
    return [MemoryResponse.model_validate(row) for row in rows]


@router.get("/memories/{memory_id}", response_model=MemoryDetailResponse)
def get_memory_detail(memory_id: str, db: Session = Depends(get_db)) -> MemoryDetailResponse:
    """Retrieve a single memory along with its provenance logs and graph edges."""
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
