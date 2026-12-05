from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timezone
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
from app.db.session import Base, create_db_engine, get_db
from app.main import create_app
from app.services.vector_store import MemoryVectorStore
from demo.conflict_scenario import demo_classifier, demo_extractor
from eval.run_eval import run_evaluation
from tests.test_ingestion import DeterministicTestEmbeddings


def fake_synthesizer(question: str, evidence: list[dict], as_of: str | None) -> str:
    if not evidence:
        return "No matching memories found."
    return " | ".join(item["claim_text"] for item in evidence)


@pytest.fixture()
def client(tmp_path: Path) -> Generator[TestClient, None, None]:
    db_path = tmp_path / "retrieval_test.db"
    engine = create_db_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    vector_store = MemoryVectorStore(
        embeddings=DeterministicTestEmbeddings(),
        persist_dir=str(tmp_path / "chroma_retrieval"),
        collection_name="retrieval_claims",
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


def test_dashboard_served(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "MemoryMesh" in res.text


def test_demo_run_compare_query_and_temporal_retrieval(client: TestClient) -> None:
    steps_res = client.get("/demo/steps")
    assert steps_res.status_code == 200
    assert len(steps_res.json()) == 7

    demo_res = client.post("/demo/run", json={"reset_first": True, "use_live_llm": False})
    assert demo_res.status_code == 200
    demo_data = demo_res.json()
    assert demo_data["steps_executed"] == 7
    assert demo_data["graph"]["node_count"] == 7

    us_compare = client.post(
        "/query/compare",
        json={
            "question": "Which payment gateway does us-east use?",
            "context": {"region": "us-east"},
            "top_k": 5,
        },
    )
    assert us_compare.status_code == 200
    cmp_data = us_compare.json()
    mm_claims = [m["memory"]["claim_text"] for m in cmp_data["memorymesh"]["retrieved_memories"]]
    assert any("3DS2" in c for c in mm_claims)
    assert all("Stripe v2" not in c for c in mm_claims)
    assert all("Adyen SEPA" not in c for c in mm_claims)
    assert any("Stripe v2" in c or "Adyen SEPA" in c for c in cmp_data["naive_rag"]["retrieved_claims"])
    assert len(cmp_data["memorymesh"]["conflicts_detected"]) > 0

    eu_res = client.post(
        "/query",
        json={
            "question": "Which payment gateway does eu-west use?",
            "context": {"region": "eu-west"},
        },
    )
    assert eu_res.status_code == 200
    eu_claims = [m["memory"]["claim_text"] for m in eu_res.json()["retrieved_memories"]]
    assert any("Adyen SEPA" in c for c in eu_claims)
    assert all("Stripe v3" not in c for c in eu_claims)

    historical_time = datetime(2026, 1, 13, 0, 0, tzinfo=timezone.utc).isoformat()
    hist_res = client.post(
        "/query",
        json={
            "question": "Which payment gateway did us-east use?",
            "context": {"region": "us-east"},
            "as_of": historical_time,
        },
    )
    assert hist_res.status_code == 200
    hist_claims = [m["memory"]["claim_text"] for m in hist_res.json()["retrieved_memories"]]
    assert any("Stripe v2" in c for c in hist_claims)
    assert all("Stripe v3" not in c for c in hist_claims)

    reset_res = client.post("/demo/reset")
    assert reset_res.status_code == 200
    graph_after = client.get("/memories/graph").json()
    assert graph_after["node_count"] == 0


def test_evaluation_harness_metrics(client: TestClient) -> None:
    report = run_evaluation(use_live_llm=False)
    summary = report["summary"]
    assert summary["conflict_decision_accuracy"] == 1.0
    assert summary["retrieval_accuracy"] == 1.0
    assert summary["temporal_accuracy"] == 1.0
    assert summary["query_latency_p50_ms"] >= 0.0

    eval_res = client.get("/eval/latest")
    assert eval_res.status_code == 200
    assert eval_res.json()["summary"]["conflict_decision_accuracy"] == 1.0
