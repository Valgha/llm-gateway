"""A deterministic fake LLM with configurable latency and failure rate.

Used by the test-suite, the benchmark and the zero-cost public demo.
"""

from __future__ import annotations

import asyncio
import hashlib
import random
import time
from collections.abc import AsyncIterator

from gateway.config import ProviderConfig
from gateway.providers.base import Provider, ProviderError
from gateway.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    Usage,
)
from gateway.tokens import estimate_prompt_tokens, estimate_text_tokens


class MockProvider(Provider):
    def __init__(self, cfg: ProviderConfig, seed: int | None = None) -> None:
        self.name = cfg.name
        self.latency_s = cfg.latency_ms / 1000
        self.jitter = cfg.latency_jitter
        self.failure_rate = cfg.failure_rate
        self.calls = 0
        self._rng = random.Random(seed)

    def answer(self, req: ChatCompletionRequest, model: str) -> str:
        last_user = next((m.text() for m in reversed(req.messages) if m.role == "user"), "")
        digest = hashlib.sha256(last_user.encode()).hexdigest()[:8]
        return f"[{model}#{digest}] Here is a considered answer to: {last_user[:160]}"

    async def _simulate(self) -> None:
        self.calls += 1
        if self.latency_s:
            spread = self.latency_s * self.jitter
            await asyncio.sleep(max(0.0, self._rng.uniform(-spread, spread) + self.latency_s))
        if self.failure_rate and self._rng.random() < self.failure_rate:
            raise ProviderError(f"{self.name}: simulated upstream failure", status_code=503)

    async def chat(self, req: ChatCompletionRequest, model: str) -> ChatCompletionResponse:
        await self._simulate()
        text = self.answer(req, model)
        prompt, completion = estimate_prompt_tokens(req), estimate_text_tokens(text)
        return ChatCompletionResponse(
            id=f"chatcmpl-mock-{self.calls}",
            created=int(time.time()),
            model=model,
            choices=[Choice(message=ChatMessage(role="assistant", content=text))],
            usage=Usage(
                prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
            ),
        )

    async def stream_chat(self, req: ChatCompletionRequest, model: str) -> AsyncIterator[str]:
        await self._simulate()
        words = self.answer(req, model).split(" ")
        for i, word in enumerate(words):
            yield word if i == 0 else " " + word
            await asyncio.sleep(0)
