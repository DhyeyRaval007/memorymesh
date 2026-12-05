from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session

from app.db.models import Memory, MemoryEdge, ProvenanceLog
from app.schemas.memory import (
    ConflictDecision,
    DemoRunRequest,
    DemoRunResponse,
    DemoStepResult,
    ExtractedClaim,
    IngestRequest,
)
from app.services.graph_service import get_memory_graph
from app.services.ingestion import ingest_text
from app.services.llm import classify_conflict, extract_claims
from app.services.vector_store import MemoryVectorStore

_BASE_TIME = datetime(2026, 1, 10, 10, 0, tzinfo=timezone.utc)

CONFLICT_DEMO_STEPS: list[dict[str, Any]] = [
    {
        "text": "Payment gateway uses Stripe v2 in us-east.",
        "source_name": "payments_registry",
        "source_reliability": 0.95,
        "context": {"region": "us-east", "domain": "billing"},
        "timestamp": _BASE_TIME,
    },
    {
        "text": "Checkout service depends on payment gateway integration.",
        "source_name": "service_catalog",
        "source_reliability": 0.90,
        "context": {"region": "us-east", "domain": "checkout"},
        "timestamp": _BASE_TIME + timedelta(days=2),
    },
    {
        "text": "Payment gateway uses Adyen SEPA in eu-west.",
        "source_name": "eu_ops_bot",
        "source_reliability": 0.92,
        "context": {"region": "eu-west", "domain": "billing"},
        "timestamp": _BASE_TIME + timedelta(days=5),
    },
    {
        "text": "Payment gateway migrated to Stripe v3 in us-east.",
        "source_name": "release_pipeline",
        "source_reliability": 0.97,
        "context": {"region": "us-east", "domain": "billing"},
        "timestamp": _BASE_TIME + timedelta(days=12),
    },
    {
        "text": "Payment gateway runs Stripe v3 with 3DS2 enforced in us-east.",
        "source_name": "security_review",
        "source_reliability": 0.93,
        "context": {"region": "us-east", "domain": "billing"},
        "timestamp": _BASE_TIME + timedelta(days=14),
    },
    {
        "text": "Payment gateway uses PayPal Legacy in us-east.",
        "source_name": "anonymous_chat_rumor",
        "source_reliability": 0.20,
        "context": {"region": "us-east", "domain": "billing"},
        "timestamp": _BASE_TIME + timedelta(days=15),
    },
    {
        "text": "Payment gateway uses Braintree Sandbox in us-east.",
        "source_name": "manual_oncall_note",
        "source_reliability": 0.88,
        "context": {"region": "us-east", "domain": "billing"},
        "timestamp": _BASE_TIME + timedelta(days=16),
    },
]


def demo_extractor(text: str, default_context: dict[str, Any]) -> list[ExtractedClaim]:
    lowered = text.lower()
    ctx = {k: str(v) for k, v in default_context.items()}

    if "stripe v2" in lowered:
        return [
            ExtractedClaim(
                subject="payment_gateway",
                predicate="provider",
                object_value="Stripe v2",
                claim_text="Payment gateway uses Stripe v2 in us-east.",
                context=ctx,
                confidence=0.95,
            )
        ]
    if "checkout service" in lowered:
        return [
            ExtractedClaim(
                subject="checkout_service",
                predicate="payment_dependency",
                object_value="Payment Gateway",
                claim_text="Checkout service depends on payment gateway integration.",
                context=ctx,
                confidence=0.90,
                depends_on_subjects=["payment_gateway"],
            )
        ]
    if "adyen sepa" in lowered:
        return [
            ExtractedClaim(
                subject="payment_gateway",
                predicate="provider",
                object_value="Adyen SEPA",
                claim_text="Payment gateway uses Adyen SEPA in eu-west.",
                context=ctx,
                confidence=0.92,
            )
        ]
    if "migrated to stripe v3" in lowered:
        return [
            ExtractedClaim(
                subject="payment_gateway",
                predicate="provider",
                object_value="Stripe v3",
                claim_text="Payment gateway migrated to Stripe v3 in us-east.",
                context=ctx,
                temporal_hint="migrated",
                confidence=0.97,
            )
        ]
    if "3ds2" in lowered:
        return [
            ExtractedClaim(
                subject="payment_gateway",
                predicate="provider",
                object_value="Stripe v3 + 3DS2",
                claim_text="Payment gateway runs Stripe v3 with 3DS2 enforced in us-east.",
                context=ctx,
                confidence=0.93,
            )
        ]
    if "paypal legacy" in lowered:
        return [
            ExtractedClaim(
                subject="payment_gateway",
                predicate="provider",
                object_value="PayPal Legacy",
                claim_text="Payment gateway uses PayPal Legacy in us-east.",
                context=ctx,
                confidence=0.35,
            )
        ]
    if "braintree sandbox" in lowered:
        return [
            ExtractedClaim(
                subject="payment_gateway",
                predicate="provider",
                object_value="Braintree Sandbox",
                claim_text="Payment gateway uses Braintree Sandbox in us-east.",
                context=ctx,
                confidence=0.88,
            )
        ]
    return [
        ExtractedClaim(
            subject="general",
            predicate="fact",
            object_value=text,
            claim_text=text,
            context=ctx,
            confidence=0.85,
        )
    ]


def demo_classifier(
    new_claim: ExtractedClaim,
    source_name: str,
    source_reliability: float,
    candidates: list[dict[str, Any]],
) -> ConflictDecision:
    same_sp = [
        c
        for c in candidates
        if c["subject"] == new_claim.subject and c["predicate"] == new_claim.predicate
    ]
    if not same_sp:
        return ConflictDecision(
            action="COEXIST",
            target_memory_id=None,
            reasoning="Distinct subject/predicate coexists cleanly.",
            confidence=0.92,
            is_contradiction=False,
        )

    new_ctx = new_claim.context or {}
    scope_key = "region" if "region" in new_ctx else ("env" if "env" in new_ctx else None)
    overlapping = [
        c
        for c in same_sp
        if not scope_key
        or not (c.get("context") or {}).get(scope_key)
        or new_ctx[scope_key] == (c.get("context") or {}).get(scope_key)
    ]
    if not overlapping:
        return ConflictDecision(
            action="COEXIST",
            target_memory_id=same_sp[0]["id"],
            reasoning=f"Scoped to {scope_key}='{new_ctx.get(scope_key)}', isolated from existing contexts.",
            confidence=0.93,
            is_contradiction=False,
        )

    target = overlapping[0]
    lowered = new_claim.claim_text.lower()

    if "migrated to stripe v3" in lowered:
        return ConflictDecision(
            action="REPLACE",
            target_memory_id=target["id"],
            reasoning="Gateway migration supersedes Stripe v2 as historical truth.",
            confidence=0.97,
            is_contradiction=False,
        )
    if "3ds2" in lowered:
        return ConflictDecision(
            action="MODIFY",
            target_memory_id=target["id"],
            reasoning="Adds 3DS2 compliance requirement to active Stripe v3 gateway claim.",
            confidence=0.94,
            refined_claim_text="Payment gateway runs Stripe v3 with 3DS2 enforced in us-east.",
            refined_object_value="Stripe v3 + 3DS2",
            is_contradiction=False,
        )
    if source_reliability < 0.5 or "paypal legacy" in lowered:
        return ConflictDecision(
            action="REJECT",
            target_memory_id=target["id"],
            reasoning="Low-reliability source contradicts verified payment gateway configuration.",
            confidence=0.95,
            is_contradiction=True,
        )
    if "braintree sandbox" in lowered:
        return ConflictDecision(
            action="COEXIST",
            target_memory_id=target["id"],
            reasoning="Comparable-reliability on-call note conflicts with active gateway; marked disputed.",
            confidence=0.84,
            is_contradiction=True,
        )

    return ConflictDecision(
        action="REJECT",
        target_memory_id=target["id"],
        reasoning="Semantic duplicate of active memory.",
        confidence=0.95,
        is_contradiction=False,
    )


def reset_memory_store(
    db: Session,
    vector_store: MemoryVectorStore,
    workspace_id: str = "default",
) -> None:
    mem_ids = db.scalars(select(Memory.id).where(Memory.workspace_id == workspace_id)).all()
    if mem_ids:
        db.execute(delete(ProvenanceLog).where(ProvenanceLog.memory_id.in_(mem_ids)))
        db.execute(
            delete(MemoryEdge).where(
                or_(MemoryEdge.source_id.in_(mem_ids), MemoryEdge.target_id.in_(mem_ids))
            )
        )
        db.execute(delete(Memory).where(Memory.workspace_id == workspace_id))
        db.commit()
    vector_store.delete_workspace(workspace_id)


def run_conflict_demo(
    db: Session,
    vector_store: MemoryVectorStore,
    payload: DemoRunRequest,
    workspace_id: str = "default",
) -> DemoRunResponse:
    if payload.reset_first:
        reset_memory_store(db, vector_store, workspace_id=workspace_id)

    extractor = extract_claims if payload.use_live_llm else demo_extractor
    classifier = classify_conflict if payload.use_live_llm else demo_classifier

    steps: list[DemoStepResult] = []
    for idx, item in enumerate(CONFLICT_DEMO_STEPS, start=1):
        ingest_req = IngestRequest(
            text=item["text"],
            source_name=item["source_name"],
            source_reliability=item["source_reliability"],
            context=item["context"],
            timestamp=item["timestamp"],
        )
        res = ingest_text(
            db=db,
            vector_store=vector_store,
            payload=ingest_req,
            extractor=extractor,
            classifier=classifier,
            workspace_id=workspace_id,
        )
        steps.append(
            DemoStepResult(
                step=idx,
                raw_input=item["text"],
                source_name=item["source_name"],
                source_reliability=item["source_reliability"],
                context=item["context"],
                timestamp=item["timestamp"],
                ingest_result=res,
            )
        )

    graph = get_memory_graph(db=db, include_rejected=True, workspace_id=workspace_id)
    return DemoRunResponse(
        steps_executed=len(steps),
        mode="live_llm" if payload.use_live_llm else "deterministic",
        steps=steps,
        graph=graph,
    )
