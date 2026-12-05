from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import chromadb
from langchain_core.embeddings import Embeddings

from app.config import get_settings


@dataclass(frozen=True)
class VectorMatch:
    memory_id: str
    claim_text: str
    distance: float
    metadata: dict[str, Any]


def _flatten_metadata(
    subject: str,
    predicate: str,
    status: str,
    confidence: float,
    workspace_id: str = "default",
    context: dict[str, Any] | None = None,
) -> dict[str, str | float | int | bool]:
    meta: dict[str, str | float | int | bool] = {
        "workspace_id": workspace_id,
        "subject": subject.lower(),
        "predicate": predicate.lower(),
        "status": status,
        "confidence": float(confidence),
    }
    if context:
        for key, value in context.items():
            if value is not None:
                meta[f"ctx_{key}"] = str(value).lower()
    return meta


class MemoryVectorStore:
    def __init__(
        self,
        embeddings: Embeddings,
        persist_dir: str | None = None,
        collection_name: str | None = None,
    ) -> None:
        settings = get_settings()
        self._embeddings = embeddings
        self._persist_dir = persist_dir or settings.chroma_persist_dir
        self._collection_name = collection_name or settings.chroma_collection
        self._client = chromadb.PersistentClient(path=self._persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_memory(
        self,
        memory_id: str,
        claim_text: str,
        subject: str,
        predicate: str,
        status: str,
        confidence: float,
        workspace_id: str = "default",
        context: dict[str, Any] | None = None,
    ) -> None:
        vector = self._embeddings.embed_query(claim_text)
        metadata = _flatten_metadata(
            subject,
            predicate,
            status,
            confidence,
            workspace_id=workspace_id,
            context=context,
        )
        self._collection.upsert(
            ids=[memory_id],
            embeddings=[vector],
            documents=[claim_text],
            metadatas=[metadata],
        )

    def update_status(self, memory_id: str, status: str, confidence: float | None = None) -> None:
        existing = self._collection.get(ids=[memory_id], include=["metadatas"])
        metadatas = existing.get("metadatas") or []
        if not metadatas:
            return
        updated = dict(metadatas[0])
        updated["status"] = status
        if confidence is not None:
            updated["confidence"] = float(confidence)
        self._collection.update(ids=[memory_id], metadatas=[updated])

    def search(
        self,
        query_text: str,
        top_k: int = 5,
        status: str | None = None,
        subject: str | None = None,
        workspace_id: str = "default",
        context_filter: dict[str, Any] | None = None,
    ) -> list[VectorMatch]:
        total = self._collection.count()
        if total == 0:
            return []

        clauses: list[dict[str, Any]] = [{"workspace_id": workspace_id}]
        if status:
            clauses.append({"status": status})
        if subject:
            clauses.append({"subject": subject.lower()})
        if context_filter:
            for key, value in context_filter.items():
                if value is not None:
                    clauses.append({f"ctx_{key}": str(value).lower()})

        where: dict[str, Any] = clauses[0] if len(clauses) == 1 else {"$and": clauses}

        query_vec = self._embeddings.embed_query(query_text)
        result = self._collection.query(
            query_embeddings=[query_vec],
            n_results=min(top_k, total),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]

        return [
            VectorMatch(
                memory_id=mem_id,
                claim_text=doc,
                distance=float(dist),
                metadata=dict(meta or {}),
            )
            for mem_id, doc, meta, dist in zip(ids, docs, metas, dists)
        ]

    def existing_ids(self) -> set[str]:
        if self._collection.count() == 0:
            return set()
        result = self._collection.get(include=[])
        return set(result.get("ids") or [])

    def delete_workspace(self, workspace_id: str) -> None:
        if self._collection.count() == 0:
            return
        self._collection.delete(where={"workspace_id": workspace_id})

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        self._client.delete_collection(name=self._collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )
