from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db.models import Memory, MemoryEdge, MemoryStatus, ProvenanceAction, ProvenanceLog
from app.schemas.memory import (
    GraphNodeResponse,
    MemoryEdgeResponse,
    MemoryGraphResponse,
    MemoryProvenanceHistoryResponse,
    MemoryResponse,
    ProvenanceResponse,
    ResolveDependencyRequest,
)
from app.services.conflict_graph import ensure_utc, normalize_key
from app.services.vector_store import MemoryVectorStore


def is_valid_at(memory: Memory, as_of: datetime) -> bool:
    if memory.status == MemoryStatus.REJECTED.value:
        return False
    ref = ensure_utc(as_of)
    valid_from = ensure_utc(memory.valid_from)
    if valid_from > ref:
        return False
    if memory.valid_to is not None and ensure_utc(memory.valid_to) <= ref:
        return False
    return True


def query_memories(
    db: Session,
    status: str | None = None,
    subject: str | None = None,
    as_of: datetime | None = None,
    limit: int = 50,
    workspace_id: str = "default",
) -> list[MemoryResponse]:
    stmt = (
        select(Memory)
        .where(Memory.workspace_id == workspace_id)
        .order_by(Memory.created_at.desc())
    )
    if subject:
        stmt = stmt.where(Memory.subject == normalize_key(subject))
    if status and as_of is None:
        stmt = stmt.where(Memory.status == status)

    rows = db.scalars(stmt).all()
    if as_of is not None:
        rows = [row for row in rows if is_valid_at(row, as_of)]
        if status:
            rows = [row for row in rows if status == MemoryStatus.ACTIVE.value]

    return [MemoryResponse.model_validate(row) for row in rows[:limit]]


def get_memory_graph(
    db: Session,
    as_of: datetime | None = None,
    include_rejected: bool = False,
    subject: str | None = None,
    workspace_id: str = "default",
) -> MemoryGraphResponse:
    stmt = (
        select(Memory)
        .where(Memory.workspace_id == workspace_id)
        .order_by(Memory.created_at.asc())
    )
    if subject:
        stmt = stmt.where(Memory.subject == normalize_key(subject))

    memories = db.scalars(stmt).all()
    nodes: list[GraphNodeResponse] = []
    visible_ids: set[str] = set()

    for mem in memories:
        if not include_rejected and mem.status == MemoryStatus.REJECTED.value:
            continue

        node_status = mem.status
        if as_of is not None:
            ref = ensure_utc(as_of)
            if ensure_utc(mem.created_at) > ref and ensure_utc(mem.valid_from) > ref:
                continue
            if is_valid_at(mem, ref):
                node_status = MemoryStatus.ACTIVE.value
            elif mem.status != MemoryStatus.REJECTED.value:
                node_status = MemoryStatus.HISTORICAL.value

        visible_ids.add(mem.id)
        nodes.append(
            GraphNodeResponse(
                id=mem.id,
                subject=mem.subject,
                predicate=mem.predicate,
                object_value=mem.object_value,
                claim_text=mem.claim_text,
                context=mem.context,
                status=node_status,
                confidence=mem.confidence,
                valid_from=mem.valid_from,
                valid_to=mem.valid_to,
                dependency_flag=mem.dependency_flag,
            )
        )

    visible_edges: list[MemoryEdgeResponse] = []
    if visible_ids:
        edge_stmt = (
            select(MemoryEdge)
            .where(MemoryEdge.source_id.in_(visible_ids), MemoryEdge.target_id.in_(visible_ids))
            .order_by(MemoryEdge.created_at.asc())
        )
        for edge in db.scalars(edge_stmt).all():
            if as_of is not None and ensure_utc(edge.created_at) > ensure_utc(as_of):
                continue
            visible_edges.append(MemoryEdgeResponse.model_validate(edge))

    return MemoryGraphResponse(
        node_count=len(nodes),
        edge_count=len(visible_edges),
        as_of=as_of,
        nodes=nodes,
        edges=visible_edges,
    )


def get_memory_provenance(
    db: Session,
    memory_id: str,
    workspace_id: str = "default",
) -> MemoryProvenanceHistoryResponse | None:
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
        return None

    return MemoryProvenanceHistoryResponse(
        memory=MemoryResponse.model_validate(memory),
        provenance_logs=[ProvenanceResponse.model_validate(log) for log in memory.provenance_logs],
        outgoing_edges=[MemoryEdgeResponse.model_validate(e) for e in memory.outgoing_edges],
        incoming_edges=[MemoryEdgeResponse.model_validate(e) for e in memory.incoming_edges],
    )


def resolve_dependency_flag(
    db: Session,
    vector_store: MemoryVectorStore,
    memory_id: str,
    payload: ResolveDependencyRequest,
    workspace_id: str = "default",
) -> MemoryResponse | None:
    memory = db.scalar(
        select(Memory).where(Memory.id == memory_id, Memory.workspace_id == workspace_id)
    )
    if memory is None:
        return None

    now = datetime.now(timezone.utc)
    memory.dependency_flag = False
    memory.status = payload.new_status
    memory.updated_at = now
    if payload.new_status == MemoryStatus.HISTORICAL.value:
        memory.valid_to = now

    db.add(
        ProvenanceLog(
            memory_id=memory.id,
            source_name=payload.source_name,
            source_reliability=1.0,
            raw_input=payload.reason,
            action_taken=ProvenanceAction.RESOLVED.value,
            reasoning=payload.reason,
            timestamp=now,
        )
    )
    db.commit()
    db.refresh(memory)
    vector_store.update_status(memory.id, memory.status, memory.confidence)
    return MemoryResponse.model_validate(memory)


def sync_vector_store_from_db(db: Session, vector_store: MemoryVectorStore) -> int:
    existing = vector_store.existing_ids()
    rows = db.scalars(
        select(Memory).where(Memory.status != MemoryStatus.REJECTED.value)
    ).all()
    synced = 0
    for mem in rows:
        if mem.id in existing:
            continue
        vector_store.upsert_memory(
            memory_id=mem.id,
            claim_text=mem.claim_text,
            subject=mem.subject,
            predicate=mem.predicate,
            status=mem.status,
            confidence=mem.confidence,
            workspace_id=mem.workspace_id,
            context=mem.context,
        )
        synced += 1
    return synced
