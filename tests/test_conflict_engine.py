from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.api.routes import get_claim_extractor, get_conflict_classifier, get_vector_store
from app.db.models import EdgeType, MemoryStatus, ProvenanceAction
from app.db.session import Base, create_db_engine, get_db
from app.main import create_app
from app.schemas.memory import ConflictDecision, ExtractedClaim
from app.services.vector_store import MemoryVectorStore
from tests.test_ingestion import DeterministicTestEmbeddings


def scenario_extractor(text: str, default_context: dict) -> list[ExtractedClaim]:
    lowered = text.lower()
    ctx = {k: str(v) for k, v in default_context.items()}

    if "python 3.10" in lowered:
        return [
            ExtractedClaim(
                subject="server_a",
                predicate="python_version",
                object_value="Python 3.10",
                claim_text="Server A uses Python 3.10.",
                context=ctx,
                confidence=0.9,
            )
        ]
    if "migrated to python 3.12" in lowered:
        return [
            ExtractedClaim(
                subject="server_a",
                predicate="python_version",
                object_value="Python 3.12",
                claim_text="Server A migrated to Python 3.12.",
                context=ctx,
                temporal_hint="migrated",
                confidence=0.95,
            )
        ]
    if "billing service" in lowered:
        return [
            ExtractedClaim(
                subject="billing_service",
                predicate="runtime_host",
                object_value="Server A",
                claim_text="Billing service depends on Server A.",
                context=ctx,
                confidence=0.9,
                depends_on_subjects=["server_a"],
            )
        ]
    if "uvloop" in lowered:
        return [
            ExtractedClaim(
                subject="server_a",
                predicate="python_version",
                object_value="Python 3.12 with uvloop",
                claim_text="Server A runs Python 3.12 with uvloop enabled.",
                context=ctx,
                confidence=0.92,
            )
        ]
    if "python 3.11" in lowered and ctx.get("env") == "staging":
        return [
            ExtractedClaim(
                subject="server_a",
                predicate="python_version",
                object_value="Python 3.11",
                claim_text="Server A uses Python 3.11 in staging.",
                context=ctx,
                confidence=0.9,
            )
        ]
    if "python 2.7" in lowered:
        return [
            ExtractedClaim(
                subject="server_a",
                predicate="python_version",
                object_value="Python 2.7",
                claim_text="Server A uses Python 2.7.",
                context=ctx,
                confidence=0.4,
            )
        ]
    if "python 3.9" in lowered:
        return [
            ExtractedClaim(
                subject="server_a",
                predicate="python_version",
                object_value="Python 3.9",
                claim_text="Server A actually uses Python 3.9.",
                context=ctx,
                confidence=0.85,
            )
        ]
    return [
        ExtractedClaim(
            subject="server_a",
            predicate="python_version",
            object_value="Python 3.12",
            claim_text="Server A uses Python 3.12.",
            context=ctx,
            confidence=0.9,
        )
    ]


def scenario_classifier(
    new_claim: ExtractedClaim,
    source_name: str,
    source_reliability: float,
    candidates: list[dict],
) -> ConflictDecision:
    same_subject = [c for c in candidates if c["subject"] == new_claim.subject and c["predicate"] == new_claim.predicate]
    if not same_subject:
        return ConflictDecision(
            action="COEXIST",
            target_memory_id=None,
            reasoning="No conflicting candidate on same subject and predicate.",
            confidence=0.9,
            is_contradiction=False,
        )

    new_ctx = new_claim.context or {}
    overlapping = [
        c
        for c in same_subject
        if not new_ctx.get("env")
        or not (c.get("context") or {}).get("env")
        or new_ctx["env"] == (c.get("context") or {})["env"]
    ]
    if not overlapping:
        return ConflictDecision(
            action="COEXIST",
            target_memory_id=same_subject[0]["id"],
            reasoning="Different environment context allows both facts to coexist.",
            confidence=0.92,
            is_contradiction=False,
        )

    target = overlapping[0]

    if "uvloop" in new_claim.claim_text.lower():
        return ConflictDecision(
            action="MODIFY",
            target_memory_id=target["id"],
            reasoning="Adds uvloop runtime detail to existing Python 3.12 claim.",
            confidence=0.93,
            refined_claim_text="Server A runs Python 3.12 with uvloop enabled.",
            refined_object_value="Python 3.12 with uvloop",
            is_contradiction=False,
        )

    if "migrated to python 3.12" in new_claim.claim_text.lower():
        return ConflictDecision(
            action="REPLACE",
            target_memory_id=target["id"],
            reasoning="Migration supersedes prior Python 3.10 runtime.",
            confidence=0.96,
            is_contradiction=False,
        )

    if "python 2.7" in new_claim.claim_text.lower() or source_reliability < 0.5:
        return ConflictDecision(
            action="REJECT",
            target_memory_id=target["id"],
            reasoning="Low-reliability source contradicts verified active memory.",
            confidence=0.91,
            is_contradiction=True,
        )

    if "python 3.9" in new_claim.claim_text.lower():
        return ConflictDecision(
            action="COEXIST",
            target_memory_id=target["id"],
            reasoning="Comparable sources disagree; mark disputed.",
            confidence=0.75,
            is_contradiction=True,
        )

    return ConflictDecision(
        action="REJECT",
        target_memory_id=target["id"],
        reasoning="Semantic duplicate of existing active memory.",
        confidence=0.95,
        is_contradiction=False,
    )


@pytest.fixture()
def client(tmp_path: Path) -> Generator[TestClient, None, None]:
    db_path = tmp_path / "conflict_test.db"
    engine = create_db_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    vector_store = MemoryVectorStore(
        embeddings=DeterministicTestEmbeddings(),
        persist_dir=str(tmp_path / "chroma_conflict"),
        collection_name="conflict_claims",
    )

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app = create_app()
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_claim_extractor] = lambda: scenario_extractor
    app.dependency_overrides[get_conflict_classifier] = lambda: scenario_classifier

    with TestClient(app) as test_client:
        yield test_client


def test_replace_supersedes_propagates_dependency_and_supports_as_of(client: TestClient) -> None:
    t1 = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc).isoformat()
    t2 = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc).isoformat()
    t3 = datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc).isoformat()
    mid_time = datetime(2026, 1, 20, 12, 0, tzinfo=timezone.utc).isoformat()
    after_time = datetime(2026, 2, 5, 12, 0, tzinfo=timezone.utc).isoformat()

    m1 = client.post(
        "/memories/ingest",
        json={
            "text": "Server A uses Python 3.10.",
            "source_name": "inventory",
            "source_reliability": 0.9,
            "context": {"env": "production"},
            "timestamp": t1,
        },
    ).json()["results"][0]["memory"]

    dep = client.post(
        "/memories/ingest",
        json={
            "text": "Billing service depends on Server A.",
            "source_name": "arch_doc",
            "source_reliability": 0.9,
            "context": {"env": "production"},
            "timestamp": t2,
        },
    ).json()["results"][0]["memory"]

    migration = client.post(
        "/memories/ingest",
        json={
            "text": "Server A migrated to Python 3.12.",
            "source_name": "deploy_bot",
            "source_reliability": 0.95,
            "context": {"env": "production"},
            "timestamp": t3,
        },
    )
    assert migration.status_code == 200
    mig_result = migration.json()["results"][0]
    assert mig_result["action_taken"] == "REPLACE"
    assert m1["id"] in mig_result["affected_memory_ids"]
    assert dep["id"] in mig_result["flagged_dependent_ids"]

    old_detail = client.get(f"/memories/{m1['id']}").json()
    assert old_detail["status"] == MemoryStatus.HISTORICAL.value
    assert old_detail["valid_to"] is not None

    dep_detail = client.get(f"/memories/{dep['id']}").json()
    assert dep_detail["status"] == MemoryStatus.NEEDS_REVIEW.value
    assert dep_detail["dependency_flag"] is True
    assert any(log["action_taken"] == ProvenanceAction.FLAGGED.value for log in dep_detail["provenance_logs"])

    resolved = client.post(
        f"/memories/{dep['id']}/resolve-dependency",
        json={"new_status": "active", "reason": "Verified Billing works on 3.12", "source_name": "sre"},
    )
    assert resolved.status_code == 200
    assert resolved.json()["dependency_flag"] is False
    assert resolved.json()["status"] == MemoryStatus.ACTIVE.value

    past_graph = client.get("/memories/graph", params={"as_of": mid_time}).json()
    past_statuses = {n["object_value"]: n["status"] for n in past_graph["nodes"]}
    assert past_statuses["Python 3.10"] == MemoryStatus.ACTIVE.value
    assert "Python 3.12" not in past_statuses

    current_graph = client.get("/memories/graph", params={"as_of": after_time}).json()
    curr_statuses = {n["object_value"]: n["status"] for n in current_graph["nodes"]}
    assert curr_statuses["Python 3.10"] == MemoryStatus.HISTORICAL.value
    assert curr_statuses["Python 3.12"] == MemoryStatus.ACTIVE.value
    assert any(e["relation_type"] == EdgeType.SUPERSEDES.value for e in current_graph["edges"])

    prov = client.get(f"/memories/{m1['id']}/provenance")
    assert prov.status_code == 200
    actions = [log["action_taken"] for log in prov.json()["provenance_logs"]]
    assert actions == [ProvenanceAction.CREATED.value, ProvenanceAction.REPLACED.value]


def test_modify_coexist_and_reject_policies(client: TestClient) -> None:
    base = client.post(
        "/memories/ingest",
        json={
            "text": "Server A migrated to Python 3.12.",
            "source_name": "deploy_bot",
            "source_reliability": 0.95,
            "context": {"env": "production"},
        },
    ).json()["results"][0]["memory"]

    modified = client.post(
        "/memories/ingest",
        json={
            "text": "Server A runs Python 3.12 with uvloop enabled.",
            "source_name": "perf_report",
            "source_reliability": 0.92,
            "context": {"env": "production"},
        },
    ).json()["results"][0]
    assert modified["action_taken"] == "MODIFY"
    assert modified["memory"]["object_value"] == "Python 3.12 with uvloop"

    staging = client.post(
        "/memories/ingest",
        json={
            "text": "Server A uses Python 3.11 in staging.",
            "source_name": "staging_bot",
            "source_reliability": 0.9,
            "context": {"env": "staging"},
        },
    ).json()["results"][0]
    assert staging["action_taken"] == "COEXIST"
    assert staging["memory"]["status"] == MemoryStatus.ACTIVE.value

    low_trust_reject = client.post(
        "/memories/ingest",
        json={
            "text": "Server A uses Python 2.7.",
            "source_name": "unverified_rumor",
            "source_reliability": 0.2,
            "context": {"env": "production"},
        },
    ).json()["results"][0]
    assert low_trust_reject["action_taken"] == "REJECT"
    assert low_trust_reject["memory"]["status"] == MemoryStatus.REJECTED.value

    disputed = client.post(
        "/memories/ingest",
        json={
            "text": "Server A actually uses Python 3.9.",
            "source_name": "legacy_audit",
            "source_reliability": 0.85,
            "context": {"env": "production"},
        },
    ).json()["results"][0]
    assert disputed["action_taken"] == "COEXIST"
    assert disputed["memory"]["status"] == MemoryStatus.DISPUTED.value

    graph = client.get("/memories/graph", params={"include_rejected": True}).json()
    edge_types = {e["relation_type"] for e in graph["edges"]}
    assert EdgeType.MODIFIES.value in edge_types
    assert EdgeType.CONTRADICTS.value in edge_types
    assert base["id"] in {n["id"] for n in graph["nodes"]}
