from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from sqlalchemy import select, text
from sqlalchemy.orm import Session, selectinload

from app.config import get_settings
from app.db.models import Memory
from app.db.session import get_db
from app.schemas.memory import (
    DemoRunRequest,
    DemoRunResponse,
    EvalRunRequest,
    IngestRequest,
    IngestResponse,
    MemoryDetailResponse,
    MemoryGraphResponse,
    MemoryProvenanceHistoryResponse,
    MemoryResponse,
    PreviewIngestResponse,
    QueryCompareResponse,
    QueryRequest,
    QueryResponse,
    ResolveConflictRequest,
    ResolveDependencyRequest,
)
from app.services.conflict_graph import ClaimExtractorFn, ConflictClassifierFn
from app.services.graph_service import (
    adjudicate_dispute,
    export_workspace_audit,
    format_audit_markdown,
    get_memory_graph,
    get_memory_provenance,
    query_memories,
    resolve_dependency_flag,
)
from app.services.ingestion import ingest_text, preview_ingest_text
from app.services.llm import (
    classify_conflict,
    extract_claims,
    get_embeddings,
    has_configured_llm_key,
    synthesize_answer,
)
from app.services.retrieval_graph import AnswerSynthesizerFn, compare_retrieval, query_memorymesh
from app.services.security import LLMOverride, enforce_rate_limit, get_llm_override, get_workspace_id
from app.services.vector_store import MemoryVectorStore
from demo.conflict_scenario import get_scenario_steps, reset_memory_store, run_conflict_demo
from eval.run_eval import REPORT_PATH, run_evaluation

router = APIRouter()
STATIC_INDEX = Path(__file__).resolve().parent.parent / "static" / "index.html"


def get_vector_store(llm_override: LLMOverride = Depends(get_llm_override)) -> MemoryVectorStore:
    settings = get_settings()
    collection_name = settings.chroma_collection
    if llm_override.provider and llm_override.provider != settings.llm_provider:
        collection_name = f"{settings.chroma_collection}_{llm_override.provider}"
    embeddings = get_embeddings(llm_override.provider, llm_override.api_key)
    return MemoryVectorStore(embeddings=embeddings, collection_name=collection_name)


def get_claim_extractor(llm_override: LLMOverride = Depends(get_llm_override)) -> ClaimExtractorFn:
    if llm_override.provider or llm_override.api_key:
        return lambda text, ctx: extract_claims(
            text,
            ctx,
            provider_override=llm_override.provider,
            api_key_override=llm_override.api_key,
        )
    return extract_claims


def get_conflict_classifier(
    llm_override: LLMOverride = Depends(get_llm_override),
) -> ConflictClassifierFn:
    if llm_override.provider or llm_override.api_key:
        return lambda claim, src, rel, cand: classify_conflict(
            claim,
            src,
            rel,
            cand,
            provider_override=llm_override.provider,
            api_key_override=llm_override.api_key,
        )
    return classify_conflict


def get_answer_synthesizer(
    llm_override: LLMOverride = Depends(get_llm_override),
) -> AnswerSynthesizerFn:
    if llm_override.provider or llm_override.api_key:
        return lambda q, ev, as_of: synthesize_answer(
            q,
            ev,
            as_of=as_of,
            provider_override=llm_override.provider,
            api_key_override=llm_override.api_key,
        )
    return synthesize_answer


@router.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@router.get("/health")
def health_check(
    db: Session = Depends(get_db),
    llm_override: LLMOverride = Depends(get_llm_override),
) -> dict:
    settings = get_settings()
    db.execute(text("SELECT 1"))
    return {
        "status": "ok",
        "app": settings.app_name,
        "env": settings.app_env,
        "llm_provider": llm_override.provider or settings.llm_provider,
        "llm_key_configured": has_configured_llm_key(llm_override.provider, llm_override.api_key),
        "database_dialect": db.bind.dialect.name if db.bind else "unknown",
    }


@router.post(
    "/memories/preview",
    response_model=PreviewIngestResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
def preview_ingest_memory(
    payload: IngestRequest,
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
    vector_store: MemoryVectorStore = Depends(get_vector_store),
    extractor: ClaimExtractorFn = Depends(get_claim_extractor),
    classifier: ConflictClassifierFn = Depends(get_conflict_classifier),
) -> PreviewIngestResponse:
    try:
        return preview_ingest_text(
            db=db,
            vector_store=vector_store,
            payload=payload,
            extractor=extractor,
            classifier=classifier,
            workspace_id=workspace_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/memories/ingest",
    response_model=IngestResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
def ingest_memory(
    payload: IngestRequest,
    workspace_id: str = Depends(get_workspace_id),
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
            workspace_id=workspace_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/memories", response_model=list[MemoryResponse])
def list_memories(
    status: str | None = Query(default=None),
    subject: str | None = Query(default=None),
    as_of: datetime | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
) -> list[MemoryResponse]:
    return query_memories(
        db=db,
        status=status,
        subject=subject,
        as_of=as_of,
        limit=limit,
        workspace_id=workspace_id,
    )


@router.get("/memories/graph", response_model=MemoryGraphResponse)
def read_memory_graph(
    as_of: datetime | None = Query(default=None),
    include_rejected: bool = Query(default=False),
    subject: str | None = Query(default=None),
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
) -> MemoryGraphResponse:
    return get_memory_graph(
        db=db,
        as_of=as_of,
        include_rejected=include_rejected,
        subject=subject,
        workspace_id=workspace_id,
    )


@router.get("/memories/export")
def export_memories_endpoint(
    format: Literal["json", "markdown"] = Query(default="json"),
    as_of: datetime | None = Query(default=None),
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
):
    audit = export_workspace_audit(db=db, workspace_id=workspace_id, as_of=as_of)
    if format == "markdown":
        md = format_audit_markdown(audit)
        return PlainTextResponse(
            content=md,
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="memorymesh_{workspace_id}.md"'},
        )
    return JSONResponse(
        content=audit,
        headers={"Content-Disposition": f'attachment; filename="memorymesh_{workspace_id}.json"'},
    )


@router.get("/memories/{memory_id}", response_model=MemoryDetailResponse)
def get_memory_detail(
    memory_id: str,
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
) -> MemoryDetailResponse:
    stmt = (
        select(Memory)
        .where(Memory.id == memory_id, Memory.workspace_id == workspace_id)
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
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
) -> MemoryProvenanceHistoryResponse:
    history = get_memory_provenance(db=db, memory_id=memory_id, workspace_id=workspace_id)
    if history is None:
        raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
    return history


@router.post("/memories/{memory_id}/resolve-dependency", response_model=MemoryResponse)
def resolve_dependency(
    memory_id: str,
    payload: ResolveDependencyRequest,
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
    vector_store: MemoryVectorStore = Depends(get_vector_store),
) -> MemoryResponse:
    updated = resolve_dependency_flag(
        db=db,
        vector_store=vector_store,
        memory_id=memory_id,
        payload=payload,
        workspace_id=workspace_id,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
    return updated


@router.post("/memories/{memory_id}/adjudicate", response_model=MemoryResponse)
def adjudicate_dispute_endpoint(
    memory_id: str,
    payload: ResolveConflictRequest,
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
    vector_store: MemoryVectorStore = Depends(get_vector_store),
) -> MemoryResponse:
    updated = adjudicate_dispute(
        db=db,
        vector_store=vector_store,
        memory_id=memory_id,
        payload=payload,
        workspace_id=workspace_id,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
    return updated


@router.post(
    "/query",
    response_model=QueryResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
def query_memories_endpoint(
    payload: QueryRequest,
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
    vector_store: MemoryVectorStore = Depends(get_vector_store),
    synthesizer: AnswerSynthesizerFn = Depends(get_answer_synthesizer),
) -> QueryResponse:
    try:
        return query_memorymesh(
            db=db,
            vector_store=vector_store,
            payload=payload,
            synthesizer=synthesizer,
            workspace_id=workspace_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/query/compare",
    response_model=QueryCompareResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
def compare_query_endpoint(
    payload: QueryRequest,
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
    vector_store: MemoryVectorStore = Depends(get_vector_store),
    synthesizer: AnswerSynthesizerFn = Depends(get_answer_synthesizer),
) -> QueryCompareResponse:
    try:
        return compare_retrieval(
            db=db,
            vector_store=vector_store,
            payload=payload,
            synthesizer=synthesizer,
            workspace_id=workspace_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/demo/steps")
def get_demo_steps(
    scenario: Literal["payment_gateway", "company_policy", "personal_assistant"] = Query(
        default="payment_gateway"
    ),
) -> list[dict]:
    steps = get_scenario_steps(scenario)
    return [
        {
            "step": idx,
            "text": item["text"],
            "source_name": item["source_name"],
            "source_reliability": item["source_reliability"],
            "context": item["context"],
            "timestamp": item["timestamp"].isoformat(),
        }
        for idx, item in enumerate(steps, start=1)
    ]


@router.post(
    "/demo/run",
    response_model=DemoRunResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
def run_demo_endpoint(
    payload: DemoRunRequest,
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
    vector_store: MemoryVectorStore = Depends(get_vector_store),
) -> DemoRunResponse:
    try:
        return run_conflict_demo(
            db=db,
            vector_store=vector_store,
            payload=payload,
            workspace_id=workspace_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/demo/reset")
def reset_demo_endpoint(
    workspace_id: str = Depends(get_workspace_id),
    db: Session = Depends(get_db),
    vector_store: MemoryVectorStore = Depends(get_vector_store),
) -> dict:
    reset_memory_store(db=db, vector_store=vector_store, workspace_id=workspace_id)
    return {
        "status": "reset",
        "workspace_id": workspace_id,
        "message": "Workspace memories, edges, provenance logs, and vectors cleared.",
    }


@router.get("/eval/latest")
def get_latest_eval(run_if_missing: bool = Query(default=True)) -> dict:
    if REPORT_PATH.exists():
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    if run_if_missing:
        return run_evaluation(use_live_llm=False)
    raise HTTPException(status_code=404, detail="No evaluation report generated yet.")


@router.post("/eval/run", dependencies=[Depends(enforce_rate_limit)])
def run_eval_endpoint(payload: EvalRunRequest) -> dict:
    try:
        return run_evaluation(use_live_llm=payload.use_live_llm)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
