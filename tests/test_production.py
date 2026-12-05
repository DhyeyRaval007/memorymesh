from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session, sessionmaker

from app.api.routes import (
    get_answer_synthesizer,
    get_claim_extractor,
    get_conflict_classifier,
    get_vector_store,
)
from app.db.session import Base, create_db_engine, get_db, init_db, normalize_database_url
from app.main import create_app
from app.services.graph_service import sync_vector_store_from_db
from app.services.security import rate_limiter
from app.services.vector_store import MemoryVectorStore
from demo.conflict_scenario import demo_classifier, demo_extractor
from tests.test_ingestion import DeterministicTestEmbeddings
from tests.test_retrieval_and_demo import fake_synthesizer


@pytest.fixture()
def prod_env(tmp_path: Path) -> Generator[tuple[TestClient, sessionmaker, MemoryVectorStore], None, None]:
    rate_limiter.reset()
    db_path = tmp_path / "prod_test.db"
    engine = create_db_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    vector_store = MemoryVectorStore(
        embeddings=DeterministicTestEmbeddings(),
        persist_dir=str(tmp_path / "chroma_prod"),
        collection_name="prod_claims",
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
        yield test_client, TestingSessionLocal, vector_store

    rate_limiter.reset()
    engine.dispose()


def test_workspace_isolation_and_scoped_reset(
    prod_env: tuple[TestClient, sessionmaker, MemoryVectorStore],
) -> None:
    client, _, _ = prod_env

    res_a = client.post(
        "/demo/run",
        headers={"X-Workspace-Id": "ws-alpha"},
        json={"reset_first": True, "use_live_llm": False},
    )
    assert res_a.status_code == 200
    assert res_a.json()["graph"]["node_count"] == 7

    res_b = client.post(
        "/memories/ingest",
        headers={"X-Workspace-Id": "ws-beta"},
        json={
            "text": "Payment gateway uses Stripe v2 in us-east.",
            "source_name": "beta_ops",
            "source_reliability": 0.9,
            "context": {"region": "us-east"},
        },
    )
    assert res_b.status_code == 200

    graph_a = client.get("/memories/graph", headers={"X-Workspace-Id": "ws-alpha"}).json()
    graph_b = client.get("/memories/graph", headers={"X-Workspace-Id": "ws-beta"}).json()
    assert graph_a["node_count"] == 6
    assert graph_b["node_count"] == 1

    client.post("/demo/reset", headers={"X-Workspace-Id": "ws-alpha"})
    assert client.get("/memories/graph", headers={"X-Workspace-Id": "ws-alpha"}).json()["node_count"] == 0
    assert client.get("/memories/graph", headers={"X-Workspace-Id": "ws-beta"}).json()["node_count"] == 1


def test_chroma_sync_from_db_after_ephemeral_wipe(
    prod_env: tuple[TestClient, sessionmaker, MemoryVectorStore],
) -> None:
    client, SessionLocal, vector_store = prod_env

    client.post(
        "/demo/run",
        headers={"X-Workspace-Id": "ws-sync"},
        json={"reset_first": True, "use_live_llm": False},
    )
    assert vector_store.count() > 0

    vector_store.reset()
    assert vector_store.count() == 0

    db = SessionLocal()
    try:
        restored = sync_vector_store_from_db(db=db, vector_store=vector_store)
    finally:
        db.close()

    assert restored == 6
    assert vector_store.count() == 6

    q_res = client.post(
        "/query",
        headers={"X-Workspace-Id": "ws-sync"},
        json={"question": "Which payment gateway does us-east use?", "context": {"region": "us-east"}},
    )
    assert q_res.status_code == 200
    assert any("3DS2" in item["memory"]["claim_text"] for item in q_res.json()["retrieved_memories"])


def test_normalize_database_url_and_legacy_migration(tmp_path: Path) -> None:
    assert normalize_database_url("postgres://u:p@h:5432/db") == "postgresql+psycopg://u:p@h:5432/db"
    assert normalize_database_url("postgresql://u:p@h:5432/db") == "postgresql+psycopg://u:p@h:5432/db"
    assert normalize_database_url("sqlite:///./a.db") == "sqlite:///./a.db"

    legacy_db = tmp_path / "legacy.db"
    engine = create_db_engine(f"sqlite:///{legacy_db}")
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE memories (id VARCHAR(36) PRIMARY KEY, subject VARCHAR(255), predicate VARCHAR(255), object_value TEXT, claim_text TEXT, context JSON, status VARCHAR(32), confidence FLOAT, valid_from DATETIME, valid_to DATETIME, dependency_flag BOOLEAN, created_at DATETIME, updated_at DATETIME)"
            )
        )
    init_db(engine)
    cols = {c["name"] for c in inspect(engine).get_columns("memories")}
    assert "workspace_id" in cols
    engine.dispose()


def test_rate_limiter_enforces_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    rate_limiter.reset()
    assert rate_limiter.check("127.0.0.1", 2) is True
    assert rate_limiter.check("127.0.0.1", 2) is True
    assert rate_limiter.check("127.0.0.1", 2) is False
    rate_limiter.reset()
