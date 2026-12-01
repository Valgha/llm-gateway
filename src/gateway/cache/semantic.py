"""Two-tier response cache: exact match first, then embedding similarity."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Literal

from gateway.cache.embedder import Embedder
from gateway.cache.store import VectorStore
from gateway.config import CacheConfig
from gateway.schemas import ChatCompletionRequest, ChatCompletionResponse

_WS = re.compile(r"\s+")


@dataclass
class CacheHit:
    kind: Literal["exact", "semantic"]
    similarity: float
    response: ChatCompletionResponse


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class SemanticCache:
    def __init__(self, cfg: CacheConfig, embedder: Embedder, store: VectorStore) -> None:
        self.cfg = cfg
        self._embedder = embedder
        self.store = store
        self.stats = {"exact": 0, "semantic": 0, "miss": 0, "bypass": 0}

    def is_cacheable(self, req: ChatCompletionRequest) -> bool:
        return (
            self.cfg.enabled
            and req.effective_temperature <= self.cfg.max_temperature
            and (req.n or 1) == 1
            and not req.uses_tools
        )

    @staticmethod
    def namespace(req: ChatCompletionRequest) -> str:
        """Everything that changes the answer but isn't the user's question.

        Two prompts are only compared if they target the same model alias, share the same
        system prompt and sampling parameters. This is what keeps a cached answer for one
        product's system prompt from leaking into another's.
        """
        system = "\n".join(m.text() for m in req.messages if m.role in ("system", "developer"))
        extra = req.model_extra or {}
        params = {
            "model": req.model,
            "system": system,
            "max_tokens": req.max_tokens,
            "top_p": req.top_p,
            "response_format": extra.get("response_format"),
            "stop": extra.get("stop"),
        }
        return _sha(json.dumps(params, sort_keys=True, default=str))[:16]

    @staticmethod
    def conversation_text(req: ChatCompletionRequest) -> str:
        turns = [
            f"{m.role}: {_WS.sub(' ', m.text()).strip()}"
            for m in req.messages
            if m.role not in ("system", "developer")
        ]
        return "\n".join(turns)

    async def lookup(self, req: ChatCompletionRequest) -> CacheHit | None:
        namespace = self.namespace(req)
        text = self.conversation_text(req)
        exact = self.store.get(_sha(namespace + text))
        if exact is not None:
            exact.hits += 1
            self.stats["exact"] += 1
            return CacheHit("exact", 1.0, ChatCompletionResponse.model_validate(exact.payload))

        vector = (await self._embedder.embed([text]))[0]
        found = self.store.search(namespace, vector)
        if found is not None:
            entry, similarity = found
            if similarity >= self.cfg.similarity_threshold:
                entry.hits += 1
                self.stats["semantic"] += 1
                response = ChatCompletionResponse.model_validate(entry.payload)
                return CacheHit("semantic", similarity, response)
        self.stats["miss"] += 1
        return None

    async def put(self, req: ChatCompletionRequest, response: ChatCompletionResponse) -> None:
        namespace = self.namespace(req)
        text = self.conversation_text(req)
        vector = (await self._embedder.embed([text]))[0]
        self.store.put(_sha(namespace + text), namespace, vector, response.model_dump())

    def hit_rate(self) -> float:
        lookups = self.stats["exact"] + self.stats["semantic"] + self.stats["miss"]
        return (self.stats["exact"] + self.stats["semantic"]) / lookups if lookups else 0.0
