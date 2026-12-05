from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy.orm import sessionmaker

from app.db.session import Base, create_db_engine
from app.schemas.memory import ConflictDecision, ExtractedClaim, IngestRequest, QueryRequest
from app.services.ingestion import ingest_text
from app.services.llm import classify_conflict, extract_claims, get_embeddings, synthesize_answer
from app.services.retrieval_graph import query_memorymesh
from app.services.vector_store import MemoryVectorStore
from demo.conflict_scenario import demo_classifier, demo_extractor

DATASET_PATH = Path(__file__).parent / "dataset.json"
REPORT_PATH = Path(__file__).parent / "latest_report.json"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def _eval_extractor(text: str, default_context: dict[str, Any]) -> list[ExtractedClaim]:
    lowered = text.lower()
    ctx = {k: str(v) for k, v in default_context.items()}
    if "postgresql 14" in lowered:
        return [
            ExtractedClaim(
                subject="primary_database",
                predicate="engine_version",
                object_value="PostgreSQL 14",
                claim_text="Primary database runs PostgreSQL 14 in production.",
                context=ctx,
                confidence=0.94,
            )
        ]
    if "upgraded to postgresql 16" in lowered:
        return [
            ExtractedClaim(
                subject="primary_database",
                predicate="engine_version",
                object_value="PostgreSQL 16",
                claim_text="Primary database upgraded to PostgreSQL 16 in production.",
                context=ctx,
                temporal_hint="upgraded",
                confidence=0.98,
            )
        ]
    if "postgresql 16" in lowered:
        return [
            ExtractedClaim(
                subject="primary_database",
                predicate="engine_version",
                object_value="PostgreSQL 16",
                claim_text="Primary database runs PostgreSQL 16 in production.",
                context=ctx,
                confidence=0.91,
            )
        ]
    if "redis 7" in lowered:
        return [
            ExtractedClaim(
                subject="analytics_worker",
                predicate="cache_engine",
                object_value="Redis 7",
                claim_text="Analytics worker uses Redis 7 in production.",
                context=ctx,
                confidence=0.9,
            )
        ]
    return demo_extractor(text, default_context)


def _eval_classifier(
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
    if same_sp and "upgraded to postgresql 16" in new_claim.claim_text.lower():
        return ConflictDecision(
            action="REPLACE",
            target_memory_id=same_sp[0]["id"],
            reasoning="Upgrade supersedes PostgreSQL 14.",
            confidence=0.97,
            is_contradiction=False,
        )
    if same_sp and "runs postgresql 16" in new_claim.claim_text.lower():
        return ConflictDecision(
            action="REJECT",
            target_memory_id=same_sp[0]["id"],
            reasoning="Duplicate confirmation of active PostgreSQL 16 fact.",
            confidence=0.95,
            is_contradiction=False,
        )
    return demo_classifier(new_claim, source_name, source_reliability, candidates)


def _eval_synthesizer(question: str, evidence: list[dict[str, Any]], as_of: str | None) -> str:
    if not evidence:
        return "No matching memories found."
    return " | ".join(item["claim_text"] for item in evidence)


def run_evaluation(use_live_llm: bool = False) -> dict[str, Any]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    if use_live_llm:
        embeddings = get_embeddings()
        extractor = extract_claims
        classifier = classify_conflict
        synthesizer = synthesize_answer
    else:
        from tests.test_ingestion import DeterministicTestEmbeddings

        embeddings = DeterministicTestEmbeddings()
        extractor = _eval_extractor
        classifier = _eval_classifier
        synthesizer = _eval_synthesizer

    conflict_total = 0
    conflict_correct = 0
    retrieval_total = 0
    retrieval_passed = 0
    temporal_total = 0
    temporal_passed = 0
    ingest_latencies: list[float] = []
    query_latencies: list[float] = []
    case_details: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp_path = Path(tmpdir)
        for ep_idx, episode in enumerate(dataset["episodes"]):
            engine = create_db_engine(f"sqlite:///{tmp_path / f'eval_{ep_idx}.db'}")
            Base.metadata.create_all(bind=engine)
            SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
            vector_store = MemoryVectorStore(
                embeddings=embeddings,
                persist_dir=str(tmp_path / f"chroma_{ep_idx}"),
                collection_name=f"eval_{ep_idx}",
            )

            db = SessionLocal()
            try:
                for step in episode["ingests"]:
                    t0 = time.perf_counter()
                    res = ingest_text(
                        db=db,
                        vector_store=vector_store,
                        payload=IngestRequest(
                            text=step["text"],
                            source_name=step["source_name"],
                            source_reliability=step["source_reliability"],
                            context=step["context"],
                            timestamp=datetime.fromisoformat(step["timestamp"]),
                        ),
                        extractor=extractor,
                        classifier=classifier,
                    )
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                    ingest_latencies.append(elapsed)

                    actual_action = res.results[0].action_taken if res.results else "NONE"
                    actual_status = res.results[0].memory.status if res.results else "none"
                    ok = actual_action == step["expected_action"] and actual_status == step["expected_status"]
                    conflict_total += 1
                    if ok:
                        conflict_correct += 1
                    case_details.append(
                        {
                            "episode": episode["name"],
                            "type": "ingest",
                            "input": step["text"],
                            "expected": f"{step['expected_action']}:{step['expected_status']}",
                            "actual": f"{actual_action}:{actual_status}",
                            "passed": ok,
                            "latency_ms": elapsed,
                        }
                    )

                for q in episode["queries"]:
                    as_of_dt = datetime.fromisoformat(q["as_of"]) if q.get("as_of") else None
                    q_res = query_memorymesh(
                        db=db,
                        vector_store=vector_store,
                        payload=QueryRequest(
                            question=q["question"],
                            context=q.get("context", {}),
                            as_of=as_of_dt,
                            top_k=5,
                        ),
                        synthesizer=synthesizer,
                    )
                    query_latencies.append(q_res.latency_ms)
                    combined = " ".join(item.memory.claim_text for item in q_res.retrieved_memories)
                    has_all = all(term in combined for term in q.get("must_contain", []))
                    has_none_bad = all(term not in combined for term in q.get("must_not_contain", []))
                    passed = has_all and has_none_bad

                    retrieval_total += 1
                    if passed:
                        retrieval_passed += 1
                    if as_of_dt is not None:
                        temporal_total += 1
                        if passed:
                            temporal_passed += 1

                    case_details.append(
                        {
                            "episode": episode["name"],
                            "type": "temporal_query" if as_of_dt else "query",
                            "input": q["question"],
                            "expected": q.get("must_contain", []),
                            "actual": [item.memory.claim_text for item in q_res.retrieved_memories],
                            "passed": passed,
                            "latency_ms": q_res.latency_ms,
                        }
                    )
            finally:
                db.close()
                engine.dispose()

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "live_llm" if use_live_llm else "deterministic",
        "summary": {
            "conflict_decision_accuracy": round(conflict_correct / max(conflict_total, 1), 4),
            "conflict_correct": conflict_correct,
            "conflict_total": conflict_total,
            "retrieval_accuracy": round(retrieval_passed / max(retrieval_total, 1), 4),
            "retrieval_passed": retrieval_passed,
            "retrieval_total": retrieval_total,
            "temporal_accuracy": round(temporal_passed / max(temporal_total, 1), 4),
            "temporal_passed": temporal_passed,
            "temporal_total": temporal_total,
            "ingest_latency_p50_ms": _percentile(ingest_latencies, 50),
            "ingest_latency_p95_ms": _percentile(ingest_latencies, 95),
            "query_latency_p50_ms": _percentile(query_latencies, 50),
            "query_latency_p95_ms": _percentile(query_latencies, 95),
        },
        "cases": case_details,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    report = run_evaluation(use_live_llm=args.live)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
