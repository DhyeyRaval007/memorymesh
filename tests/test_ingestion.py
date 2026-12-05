from __future__ import annotations

import hashlib
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from sqlalchemy.orm import Session, sessionmaker

from app.api.routes import get_claim_extractor, get_conflict_classifier, get_vector_store
from app.db.models import EdgeType, MemoryStatus, ProvenanceAction
from app.db.session import Base, create_db_engine, get_db
from app.main import create_app
from app.schemas.memory import ConflictDecision, ExtractedClaim
from app.services.vector_store import MemoryVectorStore


class DeterministicTestEmbeddings(Embeddings):
    def __init__(self, dim: int = 32) -> None:
        self._dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = digest[0] % self._dim
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def fake_extractor(text: str, default_context: dict) -> list[ExtractedClaim]:
    lowered = text.lower()
    if "python 3.10" in lowered:
        return [
            ExtractedClaim(
                subject="server_a",
                predicate="python_version",
                object_value="Python 3.10",
                claim_text="Server A uses Python 3.10.",
                context={k: str(v) for k, v in default_context.items()},
                confidence=0.9,
            )
        ]
    if "billing service" in lowered:
        return [
            ExtractedClaim(
                subject="billing_service",
                predicate="runtime_dependency",
                object_value="Server A",
                claim_text="Billing service runs on Server A.",
                context={k: str(v) for k, v in default_context.items()},
                confidence=0.88,
                depends_on_subjects=["server_a"],
            )
        ]
    return [
        ExtractedClaim(
            subject="general_fact",
            predicate="statement",
            object_value=text,
            claim_text=text,
            context={k: str(v) for k, v in default_context.items()},
            confidence=0.8,
        )
    ]


def fake_coexist_classifier(
    new_claim: ExtractedClaim,
    source_name: str,
    source_reliability: float,
    candidates: list[dict],
) -> ConflictDecision:
    return ConflictDecision(
        action="COEXIST",
        target_memory_id=None,
        reasoning="Distinct entities coexist.",
        confidence=0.9,
        is_contradiction=False,
    )


@pytest.fixture()
def client(tmp_path: Path) -> Generator[TestClient, None, None]:
    db_path = tmp_path / "test_memorymesh.db"
    engine = create_db_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    vector_store = MemoryVectorStore(
        embeddings=DeterministicTestEmbeddings(),
        persist_dir=str(tmp_path / "chroma"),
        collection_name="test_claims",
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
    app.dependency_overrides[get_claim_extractor] = lambda: fake_extractor
    app.dependency_overrides[get_conflict_classifier] = lambda: fake_coexist_classifier

    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["app"] == "MemoryMesh"


def test_ingest_and_list_memories_with_dependency_edge(client: TestClient) -> None:
    first = client.post(
        "/memories/ingest",
        json={
            "text": "Server A uses Python 3.10.",
            "source_name": "infra_inventory",
            "source_reliability": 0.95,
            "context": {"env": "production"},
        },
    )
    assert first.status_code == 200
    first_body = first.json()
    assert first_body["extracted_count"] == 1
    first_mem = first_body["results"][0]["memory"]
    assert first_mem["subject"] == "server_a"
    assert first_mem["status"] == MemoryStatus.ACTIVE.value

    second = client.post(
        "/memories/ingest",
        json={
            "text": "Billing service depends on Server A.",
            "source_name": "architecture_doc",
            "source_reliability": 0.9,
            "context": {"env": "production"},
        },
    )
    assert second.status_code == 200
    second_id = second.json()["results"][0]["memory"]["id"]

    listing = client.get("/memories", params={"status": "active"})
    assert listing.status_code == 200
    assert len(listing.json()) == 2

    detail = client.get(f"/memories/{second_id}")
    assert detail.status_code == 200
    detail_data = detail.json()
    assert len(detail_data["provenance_logs"]) == 1
    assert detail_data["provenance_logs"][0]["action_taken"] == ProvenanceAction.COEXISTED.value
    assert len(detail_data["outgoing_edges"]) == 1
    assert detail_data["outgoing_edges"][0]["relation_type"] == EdgeType.DEPENDS_ON.value
    assert detail_data["outgoing_edges"][0]["target_id"] == first_mem["id"]


def test_vector_store_filtering_and_status_update(tmp_path: Path) -> None:
    store = MemoryVectorStore(
        embeddings=DeterministicTestEmbeddings(),
        persist_dir=str(tmp_path / "chroma_unit"),
        collection_name="unit_claims",
    )
    store.upsert_memory(
        memory_id="m1",
        claim_text="Server A uses Python 3.10.",
        subject="server_a",
        predicate="python_version",
        status=MemoryStatus.ACTIVE.value,
        confidence=0.9,
        context={"env": "production"},
    )
    store.upsert_memory(
        memory_id="m2",
        claim_text="Server A uses Python 3.12 in staging.",
        subject="server_a",
        predicate="python_version",
        status=MemoryStatus.ACTIVE.value,
        confidence=0.92,
        context={"env": "staging"},
    )

    prod_hits = store.search(
        query_text="Server A Python",
        top_k=5,
        status=MemoryStatus.ACTIVE.value,
        context_filter={"env": "production"},
    )
    assert [h.memory_id for h in prod_hits] == ["m1"]

    store.update_status("m1", MemoryStatus.HISTORICAL.value)
    active_hits = store.search(
        query_text="Server A Python",
        top_k=5,
        status=MemoryStatus.ACTIVE.value,
    )
    assert [h.memory_id for h in active_hits] == ["m2"]
