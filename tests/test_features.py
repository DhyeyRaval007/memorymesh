from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.api.routes import (
    get_answer_synthesizer,
    get_claim_extractor,
    get_conflict_classifier,
    get_vector_store,
)
from app.db.models import EdgeType, MemoryStatus
from app.db.session import Base, create_db_engine, get_db
from app.main import create_app
from app.services.security import rate_limiter
from app.services.vector_store import MemoryVectorStore
from demo.conflict_scenario import demo_classifier, demo_extractor
from tests.test_ingestion import DeterministicTestEmbeddings
from tests.test_retrieval_and_demo import fake_synthesizer


@pytest.fixture()
def client(tmp_path: Path) -> Generator[TestClient, None, None]:
    rate_limiter.reset()
    db_path = tmp_path / "features_test.db"
    engine = create_db_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    vector_store = MemoryVectorStore(
        embeddings=DeterministicTestEmbeddings(),
        persist_dir=str(tmp_path / "chroma_features"),
        collection_name="features_claims",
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
    app.dependency_overrides[get_claim_extractor] = lambda: demo_extractor
    app.dependency_overrides[get_conflict_classifier] = lambda: demo_classifier
    app.dependency_overrides[get_answer_synthesizer] = lambda: fake_synthesizer

    with TestClient(app) as test_client:
        yield test_client

    rate_limiter.reset()
    engine.dispose()


def test_dry_run_preview_does_not_mutate_store(client: TestClient) -> None:
    client.post(
        "/memories/ingest",
        json={
            "text": "Payment gateway uses Stripe v2 in us-east.",
            "source_name": "registry",
            "source_reliability": 0.95,
            "context": {"region": "us-east"},
        },
    )
    client.post(
        "/memories/ingest",
        json={
            "text": "Checkout service depends on payment gateway integration.",
            "source_name": "catalog",
            "source_reliability": 0.9,
            "context": {"region": "us-east"},
        },
    )

    preview = client.post(
        "/memories/preview",
        json={
            "text": "Payment gateway migrated to Stripe v3 in us-east.",
            "source_name": "release_bot",
            "source_reliability": 0.97,
            "context": {"region": "us-east"},
        },
    )
    assert preview.status_code == 200
    body = preview.json()
    assert body["extracted_count"] == 1
    item = body["previews"][0]
    assert item["action_taken"] == "REPLACE"
    assert "Stripe v2" in (item["target_claim_text"] or "")
    assert len(item["will_flag_dependent_ids"]) == 1

    graph_after_preview = client.get("/memories/graph").json()
    assert graph_after_preview["node_count"] == 2
    assert all(n["status"] == MemoryStatus.ACTIVE.value for n in graph_after_preview["nodes"])


def test_adjudicate_dispute_accept_and_reject(client: TestClient) -> None:
    demo = client.post(
        "/demo/run",
        json={"scenario": "payment_gateway", "reset_first": True, "use_live_llm": False},
    ).json()
    disputed_nodes = [n for n in demo["graph"]["nodes"] if n["status"] == MemoryStatus.DISPUTED.value]
    assert len(disputed_nodes) == 2

    braintree = next(n for n in disputed_nodes if "Braintree" in n["object_value"])
    accept_res = client.post(
        f"/memories/{braintree['id']}/adjudicate",
        json={"decision": "accept", "reason": "Confirmed Braintree rollout.", "source_name": "lead_sre"},
    )
    assert accept_res.status_code == 200
    assert accept_res.json()["status"] == MemoryStatus.ACTIVE.value

    graph = client.get("/memories/graph", params={"include_rejected": True}).json()
    assert not any(n["status"] == MemoryStatus.DISPUTED.value for n in graph["nodes"])
    assert any(e["relation_type"] == EdgeType.SUPERSEDES.value and e["source_id"] == braintree["id"] for e in graph["edges"])

    demo2 = client.post(
        "/demo/run",
        json={"scenario": "company_policy", "reset_first": True, "use_live_llm": False},
    ).json()
    assert demo2["scenario"] == "company_policy"
    disputed_policy = [n for n in demo2["graph"]["nodes"] if n["status"] == MemoryStatus.DISPUTED.value]
    assert len(disputed_policy) == 2
    draft = next(n for n in disputed_policy if "3 days" in n["object_value"])

    reject_res = client.post(
        f"/memories/{draft['id']}/adjudicate",
        json={"decision": "reject", "reason": "Draft superseded by exec memo.", "source_name": "hr_dir"},
    )
    assert reject_res.status_code == 200
    assert reject_res.json()["status"] == MemoryStatus.REJECTED.value
    graph2 = client.get("/memories/graph").json()
    assert not any(n["status"] == MemoryStatus.DISPUTED.value for n in graph2["nodes"])


def test_multi_scenarios_export_and_eval_run(client: TestClient) -> None:
    for scenario_name in ("payment_gateway", "company_policy", "personal_assistant"):
        steps = client.get("/demo/steps", params={"scenario": scenario_name})
        assert steps.status_code == 200
        assert len(steps.json()) == 7

    client.post(
        "/demo/run",
        json={"scenario": "personal_assistant", "reset_first": True, "use_live_llm": False},
    )

    json_export = client.get("/memories/export", params={"format": "json"})
    assert json_export.status_code == 200
    export_data = json_export.json()
    assert export_data["node_count"] == 7
    assert any(len(m["provenance_logs"]) > 0 for m in export_data["memories"])

    md_export = client.get("/memories/export", params={"format": "markdown"})
    assert md_export.status_code == 200
    assert "# MemoryMesh Audit Report" in md_export.text
    assert "## Memories & Provenance" in md_export.text

    eval_res = client.post("/eval/run", json={"use_live_llm": False})
    assert eval_res.status_code == 200
    assert eval_res.json()["summary"]["conflict_decision_accuracy"] == 1.0
    assert len(eval_res.json()["cases"]) == 16
