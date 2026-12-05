from __future__ import annotations

import argparse

from app.db.session import SessionLocal, init_db
from app.schemas.memory import DemoRunRequest, QueryRequest
from app.services.llm import get_embeddings, synthesize_answer
from app.services.retrieval_graph import compare_retrieval
from app.services.vector_store import MemoryVectorStore
from demo.conflict_scenario import run_conflict_demo


def _offline_synthesizer(question: str, evidence: list[dict], as_of: str | None) -> str:
    if not evidence:
        return "No matching memories found."
    claims = [f"[{item['status']}] {item['claim_text']}" for item in evidence]
    return " | ".join(claims)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()

    init_db()
    db = SessionLocal()
    try:
        if args.live:
            embeddings = get_embeddings()
            synthesizer = synthesize_answer
        else:
            from tests.test_ingestion import DeterministicTestEmbeddings

            embeddings = DeterministicTestEmbeddings()
            synthesizer = _offline_synthesizer

        vector_store = MemoryVectorStore(embeddings=embeddings)
        demo_out = run_conflict_demo(
            db=db,
            vector_store=vector_store,
            payload=DemoRunRequest(reset_first=True, use_live_llm=args.live),
        )
        print(f"Executed {demo_out.steps_executed} intentional conflict steps ({demo_out.mode}):")
        for step in demo_out.steps:
            for r in step.ingest_result.results:
                print(
                    f"  Step {step.step}: [{r.action_taken}] {r.memory.claim_text} "
                    f"(status={r.memory.status}, flagged_deps={len(r.flagged_dependent_ids)})"
                )

        comparison = compare_retrieval(
            db=db,
            vector_store=vector_store,
            payload=QueryRequest(
                question="Which payment gateway does checkout use in us-east?",
                context={"region": "us-east"},
            ),
            synthesizer=synthesizer,
        )
        print("\nComparison Query: Which payment gateway does checkout use in us-east?")
        print("  Standard Vector Retrieval:", comparison.naive_rag.retrieved_claims)
        print("  MemoryMesh:", [item.memory.claim_text for item in comparison.memorymesh.retrieved_memories])
        print("  Conflicts Surfaced:", comparison.memorymesh.conflicts_detected)
    finally:
        db.close()


if __name__ == "__main__":
    main()
