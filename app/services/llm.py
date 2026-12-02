"""LLM and embedding provider factory plus structured atomic claim extraction."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import get_settings
from app.schemas.memory import ExtractedClaim, ExtractedClaimsBatch

_EXTRACTION_SYSTEM_PROMPT = """You are the Memory Extraction engine for MemoryMesh, a conflict-aware AI memory system.
Given raw text and optional default context metadata, extract a list of atomic, standalone factual claims.

Guidelines:
1. Each claim must express ONE clear fact as a normalized triple (subject, predicate, object_value) plus a standalone claim_text sentence.
2. Normalize `subject` and `predicate` to lowercase snake_case (e.g. subject="server_a", predicate="python_version", object_value="Python 3.12").
3. Extract any scope/environment/user/team cues into `context` (e.g. {"env": "production"}).
4. Extract temporal cues into `temporal_hint` if present (e.g. "migrated", "currently", "as of Q4").
5. If a claim logically relies on another entity/subject mentioned in the text, list that normalized subject in `depends_on_subjects`.
6. Ignore empty filler or purely conversational greetings with no factual content."""


@lru_cache(maxsize=1)
def get_chat_model() -> BaseChatModel:
    """Instantiate the configured chat model (Gemini or OpenAI)."""
    settings = get_settings()
    if settings.llm_provider == "gemini":
        if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
            raise ValueError("GEMINI_API_KEY is not configured in .env.")
        return ChatGoogleGenerativeAI(
            model=settings.gemini_chat_model,
            google_api_key=settings.gemini_api_key,
            temperature=0.0,
        )

    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not configured in .env.")
    return ChatOpenAI(
        model=settings.openai_chat_model,
        api_key=settings.openai_api_key,
        temperature=0.0,
    )


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Instantiate the configured embedding model (Gemini or OpenAI)."""
    settings = get_settings()
    if settings.llm_provider == "gemini":
        if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
            raise ValueError("GEMINI_API_KEY is not configured in .env.")
        return GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embed_model,
            google_api_key=settings.gemini_api_key,
        )

    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not configured in .env.")
    return OpenAIEmbeddings(
        model=settings.openai_embed_model,
        api_key=settings.openai_api_key,
    )


def extract_claims(text: str, default_context: dict[str, Any] | None = None) -> list[ExtractedClaim]:
    """Use the configured LLM with structured output to extract atomic claims."""
    llm = get_chat_model().with_structured_output(ExtractedClaimsBatch)
    context_json = json.dumps(default_context or {}, ensure_ascii=True)
    result = llm.invoke(
        [
            SystemMessage(content=_EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(
                content=f"Default context: {context_json}\n\nInput text:\n{text}"
            ),
        ]
    )
    if isinstance(result, ExtractedClaimsBatch):
        return result.claims
    return ExtractedClaimsBatch.model_validate(result).claims
