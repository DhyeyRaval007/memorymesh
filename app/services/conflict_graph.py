from __future__ import annotations

from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import EdgeType, Memory, MemoryEdge, MemoryStatus, ProvenanceAction, ProvenanceLog
from app.schemas.memory import ConflictDecision, ExtractedClaim, IngestedClaimResult, MemoryResponse
from app.services.vector_store import MemoryVectorStore

ClaimExtractorFn = Callable[[str, dict[str, Any]], list[ExtractedClaim]]
ConflictClassifierFn = Callable[[ExtractedClaim, str, float, list[dict[str, Any]]], ConflictDecision]


class IngestionGraphState(TypedDict):
    workspace_id: str
    raw_input: str
    source_name: str
    source_reliability: float
    default_context: dict[str, Any]
    event_time: datetime
    extracted_claims: list[ExtractedClaim]
    claim_index: int
    current_claim: ExtractedClaim | None
    candidates: list[dict[str, Any]]
    decision: ConflictDecision | None
    last_invalidated_ids: list[str]
    last_result: IngestedClaimResult | None
    results: list[IngestedClaimResult]


def normalize_key(value: str) -> str:
    return "_".join(value.strip().lower().split())


def ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def contexts_overlap(ctx_a: dict[str, Any], ctx_b: dict[str, Any]) -> bool:
    if not ctx_a or not ctx_b:
        return True
    shared_keys = set(ctx_a.keys()) & set(ctx_b.keys())
    if not shared_keys:
        return True
    return all(str(ctx_a[k]).strip().lower() == str(ctx_b[k]).strip().lower() for k in shared_keys)


def collect_candidates_for_claim(
    db: Session,
    vector_store: MemoryVectorStore,
    claim: ExtractedClaim,
    workspace_id: str,
) -> list[dict[str, Any]]:
    candidate_ids: list[str] = []
    seen: set[str] = set()

    for match in vector_store.search(
        query_text=claim.claim_text,
        top_k=5,
        status=MemoryStatus.ACTIVE.value,
        workspace_id=workspace_id,
    ):
        if match.memory_id not in seen:
            seen.add(match.memory_id)
            candidate_ids.append(match.memory_id)

    subject_rows = db.scalars(
        select(Memory).where(
            Memory.workspace_id == workspace_id,
            Memory.subject == claim.subject,
            Memory.status.in_(
                [
                    MemoryStatus.ACTIVE.value,
                    MemoryStatus.DISPUTED.value,
                    MemoryStatus.NEEDS_REVIEW.value,
                ]
            ),
        )
    ).all()
    for row in subject_rows:
        if row.id not in seen:
            seen.add(row.id)
            candidate_ids.append(row.id)

    candidates: list[dict[str, Any]] = []
    if candidate_ids:
        rows = db.scalars(
            select(Memory).where(
                Memory.workspace_id == workspace_id,
                Memory.id.in_(candidate_ids),
            )
        ).all()
        for row in rows:
            if row.status in (
                MemoryStatus.ACTIVE.value,
                MemoryStatus.DISPUTED.value,
                MemoryStatus.NEEDS_REVIEW.value,
            ):
                candidates.append(
                    {
                        "id": row.id,
                        "subject": row.subject,
                        "predicate": row.predicate,
                        "object_value": row.object_value,
                        "claim_text": row.claim_text,
                        "context": row.context,
                        "status": row.status,
                        "confidence": row.confidence,
                        "valid_from": ensure_utc(row.valid_from).isoformat(),
                    }
                )
    return candidates


def find_dependent_memories(db: Session, root_memory_ids: list[str]) -> list[Memory]:
    dependents: list[Memory] = []
    visited: set[str] = set(root_memory_ids)
    queue: deque[str] = deque(root_memory_ids)

    while queue:
        target_id = queue.popleft()
        dep_edges = db.scalars(
            select(MemoryEdge).where(
                MemoryEdge.target_id == target_id,
                MemoryEdge.relation_type == EdgeType.DEPENDS_ON.value,
            )
        ).all()

        for edge in dep_edges:
            if edge.source_id in visited:
                continue
            visited.add(edge.source_id)
            dependent = db.get(Memory, edge.source_id)
            if dependent is None or dependent.status not in (
                MemoryStatus.ACTIVE.value,
                MemoryStatus.DISPUTED.value,
            ):
                continue
            dependents.append(dependent)
            queue.append(dependent.id)

    return dependents


def propagate_dependency_flags(
    db: Session,
    vector_store: MemoryVectorStore,
    root_memory_ids: list[str],
    event_time: datetime,
) -> list[str]:
    flagged_ids: list[str] = []
    for dependent in find_dependent_memories(db, root_memory_ids):
        dependent.dependency_flag = True
        dependent.status = MemoryStatus.NEEDS_REVIEW.value
        dependent.updated_at = event_time
        db.add(
            ProvenanceLog(
                memory_id=dependent.id,
                source_name="dependency_propagator",
                source_reliability=1.0,
                raw_input="Upstream memory transitioned.",
                action_taken=ProvenanceAction.FLAGGED.value,
                reasoning="Flagged for review because an upstream dependency was updated or invalidated.",
                timestamp=event_time,
            )
        )
        vector_store.update_status(dependent.id, MemoryStatus.NEEDS_REVIEW.value)
        flagged_ids.append(dependent.id)

    return flagged_ids


def _link_extracted_dependencies(
    db: Session,
    memory: Memory,
    depends_on_subjects: list[str],
    workspace_id: str,
) -> None:
    for dep_subject in depends_on_subjects:
        norm_dep = normalize_key(dep_subject)
        if not norm_dep or norm_dep == memory.subject:
            continue
        target = db.scalar(
            select(Memory)
            .where(
                Memory.workspace_id == workspace_id,
                Memory.subject == norm_dep,
                Memory.status == MemoryStatus.ACTIVE.value,
            )
            .order_by(Memory.created_at.desc())
        )
        if target is not None:
            db.add(
                MemoryEdge(
                    source_id=memory.id,
                    target_id=target.id,
                    relation_type=EdgeType.DEPENDS_ON.value,
                    reason=f"Dependency from '{memory.subject}' to '{norm_dep}'.",
                    confidence=memory.confidence,
                    created_at=memory.valid_from,
                )
            )


def build_ingestion_graph(
    db: Session,
    vector_store: MemoryVectorStore,
    extractor: ClaimExtractorFn,
    classifier: ConflictClassifierFn,
):
    def extract_node(state: IngestionGraphState) -> dict[str, Any]:
        claims = extractor(state["raw_input"], state["default_context"])
        return {
            "extracted_claims": claims,
            "claim_index": 0,
            "results": [],
        }

    def prepare_claim_node(state: IngestionGraphState) -> dict[str, Any]:
        idx = state["claim_index"]
        claim = state["extracted_claims"][idx]
        merged_ctx = {**state["default_context"], **claim.context}
        normalized_claim = claim.model_copy(
            update={
                "subject": normalize_key(claim.subject),
                "predicate": normalize_key(claim.predicate),
                "context": {k: str(v) for k, v in merged_ctx.items()},
            }
        )
        return {
            "current_claim": normalized_claim,
            "candidates": [],
            "decision": None,
            "last_invalidated_ids": [],
            "last_result": None,
        }

    def retrieve_candidates_node(state: IngestionGraphState) -> dict[str, Any]:
        claim = state["current_claim"]
        assert claim is not None
        candidates = collect_candidates_for_claim(
            db=db,
            vector_store=vector_store,
            claim=claim,
            workspace_id=state["workspace_id"],
        )
        return {"candidates": candidates}

    def classify_conflict_node(state: IngestionGraphState) -> dict[str, Any]:
        claim = state["current_claim"]
        assert claim is not None
        candidates = state["candidates"]

        if not candidates:
            decision = ConflictDecision(
                action="COEXIST",
                target_memory_id=None,
                reasoning="No conflicting or related active memories found.",
                confidence=round(
                    min(max((claim.confidence + state["source_reliability"]) / 2.0, 0.0), 1.0),
                    3,
                ),
                is_contradiction=False,
            )
        else:
            decision = classifier(
                claim,
                state["source_name"],
                state["source_reliability"],
                candidates,
            )
        return {"decision": decision}

    def apply_resolution_node(state: IngestionGraphState) -> dict[str, Any]:
        claim = state["current_claim"]
        decision = state["decision"]
        workspace_id = state["workspace_id"]
        assert claim is not None and decision is not None

        event_time = state["event_time"]
        candidate_ids = {c["id"] for c in state["candidates"]}
        target_id = decision.target_memory_id if decision.target_memory_id in candidate_ids else None
        target = db.get(Memory, target_id) if target_id else None

        action = decision.action
        if action in ("REPLACE", "MODIFY", "REJECT") and target is None:
            action = "COEXIST"

        blended_confidence = round(
            min(
                max(
                    (claim.confidence + state["source_reliability"] + decision.confidence) / 3.0,
                    0.0,
                ),
                1.0,
            ),
            3,
        )

        affected_ids: list[str] = []
        invalidated_ids: list[str] = []

        if action == "REPLACE":
            assert target is not None
            target.status = MemoryStatus.HISTORICAL.value
            target_valid_from = ensure_utc(target.valid_from)
            target.valid_to = event_time if event_time >= target_valid_from else target_valid_from
            target.updated_at = event_time
            db.add(
                ProvenanceLog(
                    memory_id=target.id,
                    source_name=state["source_name"],
                    source_reliability=state["source_reliability"],
                    raw_input=state["raw_input"],
                    action_taken=ProvenanceAction.REPLACED.value,
                    reasoning=decision.reasoning,
                    timestamp=event_time,
                )
            )
            vector_store.update_status(target.id, MemoryStatus.HISTORICAL.value)
            affected_ids.append(target.id)
            invalidated_ids.append(target.id)

            new_memory = Memory(
                workspace_id=workspace_id,
                subject=claim.subject,
                predicate=claim.predicate,
                object_value=claim.object_value.strip(),
                claim_text=claim.claim_text.strip(),
                context=claim.context,
                status=MemoryStatus.ACTIVE.value,
                confidence=blended_confidence,
                valid_from=event_time,
                valid_to=None,
                dependency_flag=False,
                created_at=event_time,
                updated_at=event_time,
            )
            db.add(new_memory)
            db.flush()

            db.add(
                MemoryEdge(
                    source_id=new_memory.id,
                    target_id=target.id,
                    relation_type=EdgeType.SUPERSEDES.value,
                    reason=decision.reasoning,
                    confidence=blended_confidence,
                    created_at=event_time,
                )
            )
            if decision.is_contradiction:
                db.add(
                    MemoryEdge(
                        source_id=new_memory.id,
                        target_id=target.id,
                        relation_type=EdgeType.CONTRADICTS.value,
                        reason=decision.reasoning,
                        confidence=blended_confidence,
                        created_at=event_time,
                    )
                )
            provenance_action = ProvenanceAction.CREATED.value

        elif action == "MODIFY":
            assert target is not None
            target.status = MemoryStatus.HISTORICAL.value
            target_valid_from = ensure_utc(target.valid_from)
            target.valid_to = event_time if event_time >= target_valid_from else target_valid_from
            target.updated_at = event_time
            db.add(
                ProvenanceLog(
                    memory_id=target.id,
                    source_name=state["source_name"],
                    source_reliability=state["source_reliability"],
                    raw_input=state["raw_input"],
                    action_taken=ProvenanceAction.MODIFIED.value,
                    reasoning=decision.reasoning,
                    timestamp=event_time,
                )
            )
            vector_store.update_status(target.id, MemoryStatus.HISTORICAL.value)
            affected_ids.append(target.id)
            invalidated_ids.append(target.id)

            new_memory = Memory(
                workspace_id=workspace_id,
                subject=claim.subject,
                predicate=claim.predicate,
                object_value=(decision.refined_object_value or claim.object_value).strip(),
                claim_text=(decision.refined_claim_text or claim.claim_text).strip(),
                context={**target.context, **claim.context},
                status=MemoryStatus.ACTIVE.value,
                confidence=blended_confidence,
                valid_from=event_time,
                valid_to=None,
                dependency_flag=False,
                created_at=event_time,
                updated_at=event_time,
            )
            db.add(new_memory)
            db.flush()

            db.add(
                MemoryEdge(
                    source_id=new_memory.id,
                    target_id=target.id,
                    relation_type=EdgeType.MODIFIES.value,
                    reason=decision.reasoning,
                    confidence=blended_confidence,
                    created_at=event_time,
                )
            )
            provenance_action = ProvenanceAction.MODIFIED.value

        elif action == "REJECT":
            assert target is not None
            new_memory = Memory(
                workspace_id=workspace_id,
                subject=claim.subject,
                predicate=claim.predicate,
                object_value=claim.object_value.strip(),
                claim_text=claim.claim_text.strip(),
                context=claim.context,
                status=MemoryStatus.REJECTED.value,
                confidence=blended_confidence,
                valid_from=event_time,
                valid_to=event_time,
                dependency_flag=False,
                created_at=event_time,
                updated_at=event_time,
            )
            db.add(new_memory)
            db.flush()

            edge_type = (
                EdgeType.CONTRADICTS.value
                if decision.is_contradiction
                else EdgeType.CORROBORATES.value
            )
            db.add(
                MemoryEdge(
                    source_id=new_memory.id,
                    target_id=target.id,
                    relation_type=edge_type,
                    reason=decision.reasoning,
                    confidence=blended_confidence,
                    created_at=event_time,
                )
            )
            if not decision.is_contradiction:
                target.confidence = round(min(target.confidence + 0.05, 1.0), 3)
                target.updated_at = event_time
                vector_store.update_status(target.id, target.status, target.confidence)
            affected_ids.append(target.id)
            provenance_action = ProvenanceAction.REJECTED.value

        else:
            is_disputed = (
                decision.is_contradiction
                and target is not None
                and contexts_overlap(claim.context, target.context)
            )
            new_status = MemoryStatus.DISPUTED.value if is_disputed else MemoryStatus.ACTIVE.value
            new_memory = Memory(
                workspace_id=workspace_id,
                subject=claim.subject,
                predicate=claim.predicate,
                object_value=claim.object_value.strip(),
                claim_text=claim.claim_text.strip(),
                context=claim.context,
                status=new_status,
                confidence=blended_confidence,
                valid_from=event_time,
                valid_to=None,
                dependency_flag=False,
                created_at=event_time,
                updated_at=event_time,
            )
            db.add(new_memory)
            db.flush()

            if target is not None and decision.is_contradiction:
                db.add(
                    MemoryEdge(
                        source_id=new_memory.id,
                        target_id=target.id,
                        relation_type=EdgeType.CONTRADICTS.value,
                        reason=decision.reasoning,
                        confidence=blended_confidence,
                        created_at=event_time,
                    )
                )
                if is_disputed and target.status == MemoryStatus.ACTIVE.value:
                    target.status = MemoryStatus.DISPUTED.value
                    target.updated_at = event_time
                    vector_store.update_status(target.id, MemoryStatus.DISPUTED.value)
                    invalidated_ids.append(target.id)
                affected_ids.append(target.id)

            provenance_action = (
                ProvenanceAction.COEXISTED.value if state["candidates"] else ProvenanceAction.CREATED.value
            )

        if new_memory.status != MemoryStatus.REJECTED.value:
            _link_extracted_dependencies(db, new_memory, claim.depends_on_subjects, workspace_id)

        db.add(
            ProvenanceLog(
                memory_id=new_memory.id,
                source_name=state["source_name"],
                source_reliability=state["source_reliability"],
                raw_input=state["raw_input"],
                action_taken=provenance_action,
                reasoning=decision.reasoning,
                timestamp=event_time,
            )
        )
        db.commit()
        db.refresh(new_memory)

        if new_memory.status != MemoryStatus.REJECTED.value:
            vector_store.upsert_memory(
                memory_id=new_memory.id,
                claim_text=new_memory.claim_text,
                subject=new_memory.subject,
                predicate=new_memory.predicate,
                status=new_memory.status,
                confidence=new_memory.confidence,
                workspace_id=workspace_id,
                context=new_memory.context,
            )

        return {
            "last_invalidated_ids": invalidated_ids,
            "last_result": IngestedClaimResult(
                memory=MemoryResponse.model_validate(new_memory),
                action_taken=action if state["candidates"] else ProvenanceAction.CREATED.value,
                reasoning=decision.reasoning,
                affected_memory_ids=affected_ids,
                flagged_dependent_ids=[],
            ),
        }

    def propagate_dependencies_node(state: IngestionGraphState) -> dict[str, Any]:
        invalidated = state["last_invalidated_ids"]
        last_result = state["last_result"]
        assert last_result is not None

        flagged_ids: list[str] = []
        if invalidated:
            flagged_ids = propagate_dependency_flags(
                db=db,
                vector_store=vector_store,
                root_memory_ids=invalidated,
                event_time=state["event_time"],
            )
            db.commit()

        updated_result = last_result.model_copy(update={"flagged_dependent_ids": flagged_ids})
        return {
            "results": [*state["results"], updated_result],
            "claim_index": state["claim_index"] + 1,
        }

    def route_next_claim(state: IngestionGraphState) -> str:
        if state["claim_index"] < len(state["extracted_claims"]):
            return "prepare_claim"
        return END

    graph = StateGraph(IngestionGraphState)
    graph.add_node("extract", extract_node)
    graph.add_node("prepare_claim", prepare_claim_node)
    graph.add_node("retrieve_candidates", retrieve_candidates_node)
    graph.add_node("classify_conflict", classify_conflict_node)
    graph.add_node("apply_resolution", apply_resolution_node)
    graph.add_node("propagate_dependencies", propagate_dependencies_node)

    graph.add_edge(START, "extract")
    graph.add_conditional_edges(
        "extract",
        route_next_claim,
        {"prepare_claim": "prepare_claim", END: END},
    )
    graph.add_edge("prepare_claim", "retrieve_candidates")
    graph.add_edge("retrieve_candidates", "classify_conflict")
    graph.add_edge("classify_conflict", "apply_resolution")
    graph.add_edge("apply_resolution", "propagate_dependencies")
    graph.add_conditional_edges(
        "propagate_dependencies",
        route_next_claim,
        {"prepare_claim": "prepare_claim", END: END},
    )

    return graph.compile()
