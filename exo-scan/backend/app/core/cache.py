"""Thread-safe bounded TTL cache for NASA archive queries, candidates, and ML metadata."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any


class TTLCache:
    """Bounded LRU+TTL in-memory cache safe across FastAPI worker threads."""

    def __init__(self, *, max_entries: int = 256, default_ttl_sec: float = 600.0) -> None:
        self.max_entries = max(1, max_entries)
        self.default_ttl_sec = max(1.0, default_ttl_sec)
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Any | None:
        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                self._misses += 1
                return None
            expires_at, value = item
            if now >= expires_at:
                del self._store[key]
                self._misses += 1
                return None
            self._store.move_to_end(key)
            self._hits += 1
            return value

    def set(self, key: str, value: Any, *, ttl_sec: float | None = None) -> None:
        ttl = self.default_ttl_sec if ttl_sec is None else max(0.5, ttl_sec)
        expires_at = time.monotonic() + ttl
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (expires_at, value)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def invalidate(self, prefix: str | None = None) -> int:
        with self._lock:
            if prefix is None:
                count = len(self._store)
                self._store.clear()
                return count
            keys = [k for k in self._store if k.startswith(prefix)]
            for k in keys:
                del self._store[k]
            return len(keys)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            expired = [k for k, (exp, _) in self._store.items() if now >= exp]
            for k in expired:
                del self._store[k]
            return {
                "entries": len(self._store),
                "max_entries": self.max_entries,
                "hits": self._hits,
                "misses": self._misses,
            }


_SHARED_CACHE = TTLCache(max_entries=256, default_ttl_sec=900.0)


def get_api_cache() -> TTLCache:
    return _SHARED_CACHE
