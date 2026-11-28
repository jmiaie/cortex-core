"""Thread-safe TTL cache used by the router for per-brain result memoization.

Keep it small and obvious. Real production deployments will want a shared
out-of-process cache (Redis, etc.) — that fits behind the same `get`/`set`
interface, so swap a backend without touching the router.
"""
from __future__ import annotations

from threading import Lock
from time import monotonic
from typing import Any


class TTLCache:
    def __init__(self, ttl_s: float = 60.0, max_size: int = 1000):
        if ttl_s <= 0:
            raise ValueError("ttl_s must be > 0")
        if max_size <= 0:
            raise ValueError("max_size must be > 0")
        self.ttl_s = ttl_s
        self.max_size = max_size
        self._data: dict[Any, tuple[Any, float]] = {}
        self._lock = Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: Any) -> Any | None:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                self.misses += 1
                return None
            value, expires_at = entry
            if monotonic() > expires_at:
                del self._data[key]
                self.misses += 1
                return None
            self.hits += 1
            return value

    def set(self, key: Any, value: Any) -> None:
        with self._lock:
            if len(self._data) >= self.max_size:
                # Naive eviction: drop one (insertion-ordered) entry.
                self._data.pop(next(iter(self._data)), None)
            self._data[key] = (value, monotonic() + self.ttl_s)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self.hits = self.misses = 0

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "size": len(self._data),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hits / total if total else 0.0,
        }


def normalize_query(query: str) -> str:
    """Cache key normalization. Conservative: collapse whitespace + casefold.

    Real semantic equivalence (paraphrase, synonyms) needs an embedding step
    and is intentionally out of scope here — false-positive cache hits would
    silently degrade correctness.
    """
    return " ".join(query.casefold().split())
