from __future__ import annotations

import re
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from fastapi import Header, HTTPException, Request

from app.config import get_settings

_WORKSPACE_PATTERN = re.compile(r"[^a-zA-Z0-9_-]")


@dataclass(frozen=True)
class LLMOverride:
    provider: str | None = None
    api_key: str | None = None


def sanitize_workspace_id(raw: str | None) -> str:
    cleaned = _WORKSPACE_PATTERN.sub("", (raw or "").strip())[:64]
    return cleaned or "default"


def get_workspace_id(x_workspace_id: str | None = Header(default="default")) -> str:
    return sanitize_workspace_id(x_workspace_id)


def get_llm_override(
    x_llm_provider: str | None = Header(default=None),
    x_llm_api_key: str | None = Header(default=None),
) -> LLMOverride:
    provider = (x_llm_provider or "").strip().lower() or None
    if provider not in (None, "gemini", "openai"):
        raise HTTPException(status_code=400, detail="Unsupported X-LLM-Provider. Use 'gemini' or 'openai'.")
    api_key = (x_llm_api_key or "").strip() or None
    return LLMOverride(provider=provider, api_key=api_key)


class SlidingWindowRateLimiter:
    def __init__(self, window_seconds: int = 60) -> None:
        self._window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int) -> bool:
        if limit <= 0:
            return True
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= limit:
                return False
            bucket.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = SlidingWindowRateLimiter(window_seconds=60)


def enforce_rate_limit(request: Request) -> None:
    limit = get_settings().rate_limit_per_minute
    client_ip = request.client.host if request.client else "unknown"
    if not rate_limiter.check(client_ip, limit):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please wait a moment before sending more requests.",
        )
