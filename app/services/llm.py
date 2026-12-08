from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import get_settings
from app.schemas.memory import ConflictDecision, ExtractedClaim, ExtractedClaimsBatch

_EXTRACTION_SYSTEM_PROMPT = """You are the Memory Extraction engine for MemoryMesh, a conflict-aware AI memory system.
Given raw text and optional default context metadata, extract a list of atomic, standalone factual claims.

Guidelines:
1. Each claim must express ONE clear fact as a normalized triple (subject, predicate, object_value) plus a standalone claim_text sentence.
2. Normalize `subject` and `predicate` to lowercase snake_case (e.g. subject="payment_gateway", predicate="provider", object_value="Stripe v3").
3. Extract any scope/environment/region/team/user cues into `context` (e.g. {"region": "us-east"}).
4. Extract temporal cues into `temporal_hint` if present (e.g. "migrated", "currently", "as of Q4").
5. If a claim logically relies on another entity/subject mentioned in the text, list that normalized subject in `depends_on_subjects`.
6. If the input contains multiple sentences or transcript lines, extract every distinct factual claim separately.
7. Ignore empty filler or purely conversational greetings with no factual content."""

_CONFLICT_SYSTEM_PROMPT = """You are the Contradiction & Resolution Engine for MemoryMesh.
Compare ONE incoming atomic claim against existing candidate memories and choose exactly one action:

1. REPLACE:
   - The new claim updates, supersedes, or replaces an existing active memory on the same subject/predicate and overlapping context (for example, a version upgrade, policy update, preference change, or corrected fact from an authoritative source).
   - Set `target_memory_id` to the superseded memory's id.
   - Set `is_contradiction=True` if the new claim directly contradicts the old state rather than being a routine update, or `False` for normal chronological state transitions like migrations.

2. MODIFY:
   - The new claim refines, narrows, or enriches an existing active memory without completely invalidating the core fact.
   - Set `target_memory_id`, `refined_claim_text`, and `refined_object_value`.

3. COEXIST:
   - Use when the new claim applies to a different context/scope (e.g. region=eu-west vs region=us-east) and no candidate in an overlapping context conflicts with it, OR when it describes a separate non-conflicting attribute, OR represents an unresolved conflicting report from a comparable-reliability source that must remain visible as a disputed claim.
   - Always compare against candidates sharing the same context first before deciding two memories have different contexts.
   - Set `is_contradiction=True` and `target_memory_id` ONLY when it genuinely contradicts an active candidate in overlapping context; otherwise `is_contradiction=False`.

4. REJECT:
   - Use when the new claim is an exact or semantic duplicate of an existing active memory with no new information (`is_contradiction=False`), OR when a low-reliability source contradicts a well-established high-reliability memory (`is_contradiction=True`).
   - Set `target_memory_id` to the existing memory it duplicates or contradicts."""

_SYNTHESIS_SYSTEM_PROMPT = """You are MemoryMesh's grounded question-answering assistant.
Answer the user's question strictly using the provided retrieved memories and graph notes.
Rules:
1. Prioritize `active` memories matching the requested context.
2. If any retrieved memory is `disputed` or `needs_review` (flagged dependency), explicitly mention that caveat.
3. Never present superseded historical facts as current truth unless answering an `as_of` historical query.
4. Be concise, accurate, and cite memory IDs or sources when helpful. If no relevant memories exist, say so clearly."""


class LocalHashEmbeddings(Embeddings):
    def __init__(self, dim: int = 128) -> None:
        self._dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self._dim
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def has_configured_llm_key(
    provider_override: str | None = None,
    api_key_override: str | None = None,
) -> bool:
    if api_key_override:
        return True
    settings = get_settings()
    provider = provider_override or settings.llm_provider
    if provider == "gemini":
        return bool(settings.gemini_api_key and settings.gemini_api_key != "your_gemini_api_key_here")
    return bool(settings.openai_api_key)


@lru_cache(maxsize=1)
def _default_chat_model() -> BaseChatModel:
    settings = get_settings()
    return _build_chat_model(settings.llm_provider, None)


def _build_chat_model(provider: str, api_key: str | None) -> BaseChatModel:
    settings = get_settings()
    if provider == "gemini":
        key = api_key or settings.gemini_api_key
        if not key or key == "your_gemini_api_key_here":
            raise ValueError("GEMINI_API_KEY is not configured.")
        return ChatGoogleGenerativeAI(
            model=settings.gemini_chat_model,
            google_api_key=key,
            temperature=0.0,
        )

    key = api_key or settings.openai_api_key
    if not key:
        raise ValueError("OPENAI_API_KEY is not configured.")
    return ChatOpenAI(
        model=settings.openai_chat_model,
        api_key=key,
        temperature=0.0,
    )


def get_chat_model(
    provider_override: str | None = None,
    api_key_override: str | None = None,
) -> BaseChatModel:
    if provider_override or api_key_override:
        settings = get_settings()
        return _build_chat_model(provider_override or settings.llm_provider, api_key_override)
    return _default_chat_model()


@lru_cache(maxsize=1)
def _default_embeddings() -> Embeddings:
    settings = get_settings()
    return _build_embeddings(settings.llm_provider, None)


def _build_embeddings(provider: str, api_key: str | None) -> Embeddings:
    settings = get_settings()
    if provider == "gemini":
        key = api_key or settings.gemini_api_key
        if key and key != "your_gemini_api_key_here":
            return GoogleGenerativeAIEmbeddings(
                model=settings.gemini_embed_model,
                google_api_key=key,
            )
        return LocalHashEmbeddings()

    key = api_key or settings.openai_api_key
    if key:
        return OpenAIEmbeddings(
            model=settings.openai_embed_model,
            api_key=key,
        )
    return LocalHashEmbeddings()


def get_embeddings(
    provider_override: str | None = None,
    api_key_override: str | None = None,
) -> Embeddings:
    if provider_override or api_key_override:
        settings = get_settings()
        return _build_embeddings(provider_override or settings.llm_provider, api_key_override)
    return _default_embeddings()


def extract_claims(
    text: str,
    default_context: dict[str, Any] | None = None,
    provider_override: str | None = None,
    api_key_override: str | None = None,
) -> list[ExtractedClaim]:
    llm = get_chat_model(provider_override, api_key_override).with_structured_output(ExtractedClaimsBatch)
    context_json = json.dumps(default_context or {}, ensure_ascii=True)
    result = llm.invoke(
        [
            SystemMessage(content=_EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(content=f"Default context: {context_json}\n\nInput text:\n{text}"),
        ]
    )
    if isinstance(result, ExtractedClaimsBatch):
        return result.claims
    return ExtractedClaimsBatch.model_validate(result).claims


def classify_conflict(
    new_claim: ExtractedClaim,
    source_name: str,
    source_reliability: float,
    candidates: list[dict[str, Any]],
    provider_override: str | None = None,
    api_key_override: str | None = None,
) -> ConflictDecision:
    llm = get_chat_model(provider_override, api_key_override).with_structured_output(ConflictDecision)
    payload = {
        "new_claim": new_claim.model_dump(),
        "source_name": source_name,
        "source_reliability": source_reliability,
        "existing_candidates": candidates,
    }
    result = llm.invoke(
        [
            SystemMessage(content=_CONFLICT_SYSTEM_PROMPT),
            HumanMessage(content=json.dumps(payload, ensure_ascii=True, default=str)),
        ]
    )
    if isinstance(result, ConflictDecision):
        return result
    return ConflictDecision.model_validate(result)


def _deterministic_synthesis(evidence: list[dict[str, Any]]) -> str:
    parts = [f"[{item['status']}] {item['claim_text']}" for item in evidence]
    return " | ".join(parts)


def synthesize_answer(
    question: str,
    evidence: list[dict[str, Any]],
    as_of: str | None = None,
    provider_override: str | None = None,
    api_key_override: str | None = None,
) -> str:
    if not evidence:
        return "No matching memories were found for that query and context."
    if not has_configured_llm_key(provider_override, api_key_override):
        return _deterministic_synthesis(evidence)
    try:
        llm = get_chat_model(provider_override, api_key_override)
        payload = {
            "question": question,
            "as_of": as_of,
            "memories": evidence,
        }
        response = llm.invoke(
            [
                SystemMessage(content=_SYNTHESIS_SYSTEM_PROMPT),
                HumanMessage(content=json.dumps(payload, ensure_ascii=True, default=str)),
            ]
        )
        content = getattr(response, "content", response)
        if isinstance(content, list):
            return " ".join(str(part) for part in content).strip()
        return str(content).strip()
    except Exception:
        return _deterministic_synthesis(evidence)
