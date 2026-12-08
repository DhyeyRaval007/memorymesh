from __future__ import annotations

import re
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db.models import EdgeType, Memory, MemoryStatus
from app.schemas.memory import (
    MemoryResponse,
    NaiveQueryResult,
    QueryCompareResponse,
    QueryRequest,
    QueryResponse,
    RetrievedMemoryItem,
)
from app.services.graph_service import is_valid_at
from app.services.vector_store import MemoryVectorStore

AnswerSynthesizerFn = Callable[[str, list[dict[str, Any]], str | None], str]


class RetrievalGraphState(TypedDict):
    workspace_id: str
    question: str
    context_filter: dict[str, Any]
    as_of: datetime | None
    top_k: int
    include_disputed: bool
    candidates: list[RetrievedMemoryItem]
    conflicts_detected: list[str]
    answer: str


def _infer_context_from_question(question: str, explicit_context: dict[str, Any]) -> dict[str, Any]:
    merged = {str(k).lower(): str(v).lower() for k, v in explicit_context.items() if v is not None}
    lowered = question.lower()
    if "env" not in merged:
        if re.search(r"\bstaging\b", lowered):
            merged["env"] = "staging"
        elif re.search(r"\b(production|prod)\b", lowered):
            merged["env"] = "production"
        elif re.search(r"\b(development|dev)\b", lowered):
            merged["env"] = "development"
    if "region" not in merged:
        region_match = re.search(r"\b(us-east|us-west|eu-west|eu-central|ap-south)\b", lowered)
        if region_match:
            merged["region"] = region_match.group(1)
    if "team" not in merged:
        team_match = re.search(r"\b(platform|general)\b", lowered)
        if team_match:
            merged["team"] = team_match.group(1)
    if "mode" not in merged:
        mode_match = re.search(r"\b(travel|daily)\b", lowered)
        if mode_match:
            merged["mode"] = mode_match.group(1)
    return merged


def _context_relation(mem_context: dict[str, Any], target_context: dict[str, Any]) -> tuple[bool, bool]:
    if not target_context:
        return True, True
    norm_mem = {str(k).lower(): str(v).lower() for k, v in (mem_context or {}).items()}
    shared = set(norm_mem.keys()) & set(target_context.keys())
    if not shared:
        return True, False
    exact = all(norm_mem[k] == target_context[k] for k in shared)
    return exact, exact


def _keyword_overlap_score(question: str, mem: Memory) -> float:
    q_tokens = {tok for tok in re.findall(r"[a-z0-9_.]+", question.lower()) if len(tok) > 2}
    if not q_tokens:
        return 0.0
    mem_text = f"{mem.subject} {mem.predicate} {mem.claim_text}".lower()
    m_tokens = set(re.findall(r"[a-z0-9_.]+", mem_text))
    overlap = len(q_tokens & m_tokens)
    return min(overlap / max(len(q_tokens), 1), 1.0) * 0.15


def build_retrieval_graph(
    db: Session,
    vector_store: MemoryVectorStore,
    synthesizer: AnswerSynthesizerFn,
):
    def parse_query_node(state: RetrievalGraphState) -> dict[str, Any]:
        inferred_ctx = _infer_context_from_question(state["question"], state["context_filter"])
        return {"context_filter": inferred_ctx}

    def retrieve_and_rank_node(state: RetrievalGraphState) -> dict[str, Any]:
        workspace_id = state["workspace_id"]
        question = state["question"]
        ctx_filter = state["context_filter"]
        as_of = state["as_of"]
        top_k = state["top_k"]
        include_disputed = state["include_disputed"]

        vector_hits = vector_store.search(
            query_text=question,
            top_k=max(top_k * 3, 15),
            workspace_id=workspace_id,
        )
        distance_by_id = {hit.memory_id: hit.distance for hit in vector_hits}

        all_memories = db.scalars(
            select(Memory)
            .where(Memory.workspace_id == workspace_id)
            .options(
                selectinload(Memory.outgoing_edges),
                selectinload(Memory.incoming_edges),
            )
        ).all()
        mem_by_id = {m.id: m for m in all_memories}

        ranked: list[RetrievedMemoryItem] = []
        conflicts_detected: list[str] = []

        for mem in all_memories:
            if mem.status == MemoryStatus.REJECTED.value:
                continue

            if as_of is not None:
                if not is_valid_at(mem, as_of):
                    continue
                effective_status = MemoryStatus.ACTIVE.value
            else:
                allowed = {MemoryStatus.ACTIVE.value, MemoryStatus.NEEDS_REVIEW.value}
                if include_disputed:
                    allowed.add(MemoryStatus.DISPUTED.value)
                if mem.status not in allowed:
                    continue
                effective_status = mem.status

            compatible, exact_ctx = _context_relation(mem.context, ctx_filter)
            if not compatible:
                continue

            distance = distance_by_id.get(mem.id)
            semantic_sim = max(0.0, 1.0 - distance) if distance is not None else 0.4
            kw_bonus = _keyword_overlap_score(question, mem)
            if distance is None and kw_bonus == 0.0:
                continue

            status_weight = {
                MemoryStatus.ACTIVE.value: 0.15,
                MemoryStatus.NEEDS_REVIEW.value: 0.05,
                MemoryStatus.DISPUTED.value: -0.05,
            }.get(effective_status, 0.0)

            ctx_bonus = 0.25 if (ctx_filter and exact_ctx) else 0.0
            score = round(
                semantic_sim + kw_bonus + ctx_bonus + (0.2 * mem.confidence) + status_weight,
                4,
            )

            related_notes: list[str] = []
            for edge in mem.outgoing_edges:
                target = mem_by_id.get(edge.target_id)
                if edge.relation_type == EdgeType.SUPERSEDES.value and target:
                    related_notes.append(f"Supersedes historical claim: '{target.claim_text}'")
                elif edge.relation_type == EdgeType.MODIFIES.value and target:
                    related_notes.append(f"Refines earlier claim: '{target.claim_text}'")
                elif edge.relation_type == EdgeType.DEPENDS_ON.value and target:
                    related_notes.append(f"Depends on '{target.claim_text}' ({target.status})")
                elif edge.relation_type == EdgeType.CONTRADICTS.value and target:
                    note = f"Contradicts '{target.claim_text}' ({target.status})"
                    related_notes.append(note)
                    conflicts_detected.append(note)

            for edge in mem.incoming_edges:
                source = mem_by_id.get(edge.source_id)
                if edge.relation_type == EdgeType.CONTRADICTS.value and source:
                    if source.status != MemoryStatus.REJECTED.value:
                        note = f"Disputed by '{source.claim_text}'"
                        related_notes.append(note)
                        conflicts_detected.append(note)

            if effective_status == MemoryStatus.NEEDS_REVIEW.value or mem.dependency_flag:
                note = f"Dependency review required on '{mem.claim_text}'"
                related_notes.append(note)
                conflicts_detected.append(note)

            mem_response = MemoryResponse.model_validate(mem)
            if as_of is not None:
                mem_response = mem_response.model_copy(update={"status": MemoryStatus.ACTIVE.value})

            ranked.append(
                RetrievedMemoryItem(
                    memory=mem_response,
                    relevance_score=score,
                    context_match=exact_ctx,
                    related_notes=related_notes,
                )
            )

        ranked.sort(key=lambda item: item.relevance_score, reverse=True)
        deduped_conflicts = list(dict.fromkeys(conflicts_detected))
        return {
            "candidates": ranked[:top_k],
            "conflicts_detected": deduped_conflicts,
        }

    def synthesize_answer_node(state: RetrievalGraphState) -> dict[str, Any]:
        evidence = [
            {
                "id": item.memory.id,
                "claim_text": item.memory.claim_text,
                "status": item.memory.status,
                "context": item.memory.context,
                "confidence": item.memory.confidence,
                "valid_from": item.memory.valid_from.isoformat(),
                "valid_to": item.memory.valid_to.isoformat() if item.memory.valid_to else None,
                "related_notes": item.related_notes,
            }
            for item in state["candidates"]
        ]
        as_of_iso = state["as_of"].isoformat() if state["as_of"] else None
        answer = synthesizer(state["question"], evidence, as_of_iso)
        return {"answer": answer}

    graph = StateGraph(RetrievalGraphState)
    graph.add_node("parse_query", parse_query_node)
    graph.add_node("retrieve_and_rank", retrieve_and_rank_node)
    graph.add_node("synthesize_answer", synthesize_answer_node)

    graph.add_edge(START, "parse_query")
    graph.add_edge("parse_query", "retrieve_and_rank")
    graph.add_edge("retrieve_and_rank", "synthesize_answer")
    graph.add_edge("synthesize_answer", END)

    return graph.compile()


def query_memorymesh(
    db: Session,
    vector_store: MemoryVectorStore,
    payload: QueryRequest,
    synthesizer: AnswerSynthesizerFn,
    workspace_id: str = "default",
) -> QueryResponse:
    started = time.perf_counter()
    workflow = build_retrieval_graph(
        db=db,
        vector_store=vector_store,
        synthesizer=synthesizer,
    )
    final_state = workflow.invoke(
        {
            "workspace_id": workspace_id,
            "question": payload.question,
            "context_filter": payload.context,
            "as_of": payload.as_of,
            "top_k": payload.top_k,
            "include_disputed": payload.include_disputed,
            "candidates": [],
            "conflicts_detected": [],
            "answer": "",
        }
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return QueryResponse(
        question=payload.question,
        answer=final_state["answer"],
        as_of=payload.as_of,
        context_filter=final_state["context_filter"],
        retrieved_memories=final_state["candidates"],
        conflicts_detected=final_state["conflicts_detected"],
        latency_ms=elapsed_ms,
    )


def run_naive_rag(
    vector_store: MemoryVectorStore,
    question: str,
    top_k: int,
    synthesizer: AnswerSynthesizerFn,
    workspace_id: str = "default",
) -> NaiveQueryResult:
    started = time.perf_counter()
    hits = vector_store.search(query_text=question, top_k=top_k, workspace_id=workspace_id)
    evidence = [
        {
            "id": hit.memory_id,
            "claim_text": hit.claim_text,
            "status": "unfiltered",
            "context": {},
            "confidence": 1.0,
            "related_notes": [],
        }
        for hit in hits
    ]
    answer = synthesizer(question, evidence, None)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return NaiveQueryResult(
        answer=answer,
        retrieved_claims=[hit.claim_text for hit in hits],
        latency_ms=elapsed_ms,
    )


def compare_retrieval(
    db: Session,
    vector_store: MemoryVectorStore,
    payload: QueryRequest,
    synthesizer: AnswerSynthesizerFn,
    workspace_id: str = "default",
) -> QueryCompareResponse:
    mm_result = query_memorymesh(
        db=db,
        vector_store=vector_store,
        payload=payload,
        synthesizer=synthesizer,
        workspace_id=workspace_id,
    )
    naive_result = run_naive_rag(
        vector_store=vector_store,
        question=payload.question,
        top_k=payload.top_k,
        synthesizer=synthesizer,
        workspace_id=workspace_id,
    )
    return QueryCompareResponse(
        question=payload.question,
        memorymesh=mm_result,
        naive_rag=naive_result,
    )
