"""In-memory vector store with namespaces, TTL and LRU eviction."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class CacheEntry:
    key: str
    namespace: str
    vector: np.ndarray
    payload: dict[str, Any]
    created_at: float
    hits: int = 0


@dataclass
class _Namespace:
    keys: list[str] = field(default_factory=list)
    matrix: np.ndarray | None = None
    dirty: bool = True


class VectorStore:
    """Brute-force cosine search over L2-normalised vectors.

    Exact search over ≤100k 2048-d float32 vectors is a single BLAS matmul (a few ms), which is
    simpler and more accurate than an ANN index at this scale. Entries are partitioned by
    namespace so a lookup never crosses model/system-prompt boundaries.
    """

    def __init__(
        self, max_entries: int, ttl_s: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self._clock = clock
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._namespaces: dict[str, _Namespace] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def _expired(self, entry: CacheEntry) -> bool:
        return self._clock() - entry.created_at > self.ttl_s

    def get(self, key: str) -> CacheEntry | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if self._expired(entry):
            self.delete(key)
            return None
        self._entries.move_to_end(key)
        return entry

    def put(self, key: str, namespace: str, vector: np.ndarray, payload: dict[str, Any]) -> None:
        if key in self._entries:
            self.delete(key)
        self._entries[key] = CacheEntry(key, namespace, vector, payload, self._clock())
        ns = self._namespaces.setdefault(namespace, _Namespace())
        ns.keys.append(key)
        ns.dirty = True
        while len(self._entries) > self.max_entries:
            oldest = next(iter(self._entries))
            self.delete(oldest)

    def delete(self, key: str) -> None:
        entry = self._entries.pop(key, None)
        if entry is None:
            return
        ns = self._namespaces[entry.namespace]
        ns.keys.remove(key)
        ns.dirty = True
        if not ns.keys:
            del self._namespaces[entry.namespace]

    def search(self, namespace: str, query: np.ndarray) -> tuple[CacheEntry, float] | None:
        ns = self._namespaces.get(namespace)
        if ns is None:
            return None
        if ns.dirty or ns.matrix is None:
            ns.matrix = np.stack([self._entries[k].vector for k in ns.keys])
            ns.dirty = False
        scores = ns.matrix @ query
        best = int(np.argmax(scores))
        entry = self._entries[ns.keys[best]]
        if self._expired(entry):
            self.delete(entry.key)
            return self.search(namespace, query)
        self._entries.move_to_end(entry.key)
        return entry, float(scores[best])

    def clear(self) -> None:
        self._entries.clear()
        self._namespaces.clear()
