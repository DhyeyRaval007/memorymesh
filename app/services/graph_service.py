from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.orm import Session, selectinload

from app.db.models import EdgeType, Memory, MemoryEdge, MemoryStatus, ProvenanceAction, ProvenanceLog
from app.schemas.memory import (
    GraphNodeResponse,
    MemoryEdgeResponse,
    MemoryGraphResponse,
    MemoryProvenanceHistoryResponse,
    MemoryResponse,
    ProvenanceResponse,
    ResolveConflictRequest,
    ResolveDependencyRequest,
)
from app.services.conflict_graph import ensure_utc, normalize_key, propagate_dependency_flags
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


def adjudicate_dispute(
    db: Session,
    vector_store: MemoryVectorStore,
    memory_id: str,
    payload: ResolveConflictRequest,
    workspace_id: str = "default",
) -> MemoryResponse | None:
    memory = db.scalar(
        select(Memory).where(Memory.id == memory_id, Memory.workspace_id == workspace_id)
    )
    if memory is None:
        return None

    now = datetime.now(timezone.utc)
    contradict_edges = db.scalars(
        select(MemoryEdge).where(
            MemoryEdge.relation_type == EdgeType.CONTRADICTS.value,
            or_(MemoryEdge.source_id == memory.id, MemoryEdge.target_id == memory.id),
        )
    ).all()

    rival_ids = {
        edge.target_id if edge.source_id == memory.id else edge.source_id
        for edge in contradict_edges
    }
    rivals = (
        db.scalars(
            select(Memory).where(
                Memory.workspace_id == workspace_id,
                Memory.id.in_(rival_ids),
            )
        ).all()
        if rival_ids
        else []
    )

    if payload.decision == "accept":
        memory.status = MemoryStatus.ACTIVE.value
        memory.valid_to = None
        memory.updated_at = now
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
        vector_store.update_status(memory.id, MemoryStatus.ACTIVE.value, memory.confidence)

        invalidated_rivals: list[str] = []
        for rival in rivals:
            if rival.status not in (MemoryStatus.DISPUTED.value, MemoryStatus.ACTIVE.value):
                continue
            rival.status = MemoryStatus.HISTORICAL.value
            rival_from = ensure_utc(rival.valid_from)
            rival.valid_to = now if now >= rival_from else rival_from
            rival.updated_at = now
            db.add(
                MemoryEdge(
                    source_id=memory.id,
                    target_id=rival.id,
                    relation_type=EdgeType.SUPERSEDES.value,
                    reason=payload.reason,
                    confidence=1.0,
                    created_at=now,
                )
            )
            db.add(
                ProvenanceLog(
                    memory_id=rival.id,
                    source_name=payload.source_name,
                    source_reliability=1.0,
                    raw_input=payload.reason,
                    action_taken=ProvenanceAction.REPLACED.value,
                    reasoning=f"Superseded during dispute resolution by {memory.id}: {payload.reason}",
                    timestamp=now,
                )
            )
            vector_store.update_status(rival.id, MemoryStatus.HISTORICAL.value, rival.confidence)
            invalidated_rivals.append(rival.id)

        if invalidated_rivals:
            propagate_dependency_flags(
                db=db,
                vector_store=vector_store,
                root_memory_ids=invalidated_rivals,
                event_time=now,
            )
    else:
        memory.status = MemoryStatus.REJECTED.value
        memory.valid_to = now
        memory.updated_at = now
        db.add(
            ProvenanceLog(
                memory_id=memory.id,
                source_name=payload.source_name,
                source_reliability=1.0,
                raw_input=payload.reason,
                action_taken=ProvenanceAction.REJECTED.value,
                reasoning=payload.reason,
                timestamp=now,
            )
        )
        vector_store.update_status(memory.id, MemoryStatus.REJECTED.value, memory.confidence)

        for rival in rivals:
            if rival.status != MemoryStatus.DISPUTED.value:
                continue
            other_edges = db.scalars(
                select(MemoryEdge).where(
                    MemoryEdge.relation_type == EdgeType.CONTRADICTS.value,
                    or_(MemoryEdge.source_id == rival.id, MemoryEdge.target_id == rival.id),
                )
            ).all()
            other_disputed = False
            for edge in other_edges:
                peer_id = edge.target_id if edge.source_id == rival.id else edge.source_id
                if peer_id == memory.id:
                    continue
                peer = db.get(Memory, peer_id)
                if peer and peer.status in (MemoryStatus.DISPUTED.value, MemoryStatus.ACTIVE.value):
                    other_disputed = True
                    break
            if not other_disputed:
                rival.status = MemoryStatus.ACTIVE.value
                rival.updated_at = now
                db.add(
                    ProvenanceLog(
                        memory_id=rival.id,
                        source_name=payload.source_name,
                        source_reliability=1.0,
                        raw_input=payload.reason,
                        action_taken=ProvenanceAction.RESOLVED.value,
                        reasoning=f"Restored to active after rival {memory.id} was rejected.",
                        timestamp=now,
                    )
                )
                vector_store.update_status(rival.id, MemoryStatus.ACTIVE.value, rival.confidence)

    db.commit()
    db.refresh(memory)
    return MemoryResponse.model_validate(memory)


def export_workspace_audit(
    db: Session,
    workspace_id: str = "default",
    as_of: datetime | None = None,
) -> dict[str, Any]:
    graph = get_memory_graph(
        db=db,
        as_of=as_of,
        include_rejected=True,
        workspace_id=workspace_id,
    )
    mem_ids = [node.id for node in graph.nodes]
    logs_by_memory: dict[str, list[dict[str, Any]]] = {mid: [] for mid in mem_ids}
    if mem_ids:
        logs = db.scalars(
            select(ProvenanceLog)
            .where(ProvenanceLog.memory_id.in_(mem_ids))
            .order_by(ProvenanceLog.timestamp.asc())
        ).all()
        for log in logs:
            if as_of is not None and ensure_utc(log.timestamp) > ensure_utc(as_of):
                continue
            logs_by_memory[log.memory_id].append(
                ProvenanceResponse.model_validate(log).model_dump(mode="json")
            )

    return {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "workspace_id": workspace_id,
        "as_of": as_of.isoformat() if as_of else None,
        "node_count": graph.node_count,
        "edge_count": graph.edge_count,
        "memories": [
            {
                **node.model_dump(mode="json"),
                "provenance_logs": logs_by_memory.get(node.id, []),
            }
            for node in graph.nodes
        ],
        "edges": [edge.model_dump(mode="json") for edge in graph.edges],
    }


def format_audit_markdown(audit: dict[str, Any]) -> str:
    lines = [
        f"# MemoryMesh Audit Report (`{audit['workspace_id']}`)",
        "",
        f"- **Exported At:** `{audit['exported_at']}`",
        f"- **Temporal Snapshot (`as_of`):** `{audit['as_of'] or 'Current State'}`",
        f"- **Nodes:** `{audit['node_count']}` | **Edges:** `{audit['edge_count']}`",
        "",
        "## Memories & Provenance",
        "",
    ]
    for mem in audit["memories"]:
        lines.append(f"### [{mem['status'].upper()}] `{mem['subject']}.{mem['predicate']}`")
        lines.append(f"- **Claim:** {mem['claim_text']}")
        lines.append(f"- **ID:** `{mem['id']}` | **Confidence:** `{mem['confidence']}` | **Context:** `{mem['context']}`")
        lines.append(f"- **Valid:** `{mem['valid_from']}` to `{mem['valid_to'] or 'Active'}`")
        if mem["provenance_logs"]:
            lines.append("- **Provenance:**")
            for log in mem["provenance_logs"]:
                lines.append(
                    f"  - `{log['timestamp']}` · **{log['action_taken']}** by `{log['source_name']}` (rel={log['source_reliability']}): {log['reasoning'] or ''}"
                )
        lines.append("")

    if audit["edges"]:
        lines.append("## Graph Edges")
        lines.append("")
        for edge in audit["edges"]:
            lines.append(
                f"- `{edge['source_id']}` **--[{edge['relation_type']}]-->** `{edge['target_id']}` (conf={edge['confidence']}): {edge['reason'] or ''}"
            )
        lines.append("")
    return "\n".join(lines)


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
