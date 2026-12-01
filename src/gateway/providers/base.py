"""Provider interface. Every upstream is adapted to OpenAI-shaped requests and responses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

import httpx

from gateway.schemas import ChatCompletionRequest, ChatCompletionResponse


class ProviderError(Exception):
    """An upstream failure.

    ``retryable`` errors (timeouts, 429, 5xx) count against the circuit breaker and trigger
    retries/fallback. Non-retryable errors (e.g. 401 on one provider) skip straight to the next
    target without tripping the breaker.
    """

    def __init__(self, message: str, *, status_code: int | None = None, retryable: bool = True):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


def raise_for_status(response: httpx.Response, provider: str) -> None:
    if response.status_code < 400:
        return
    retryable = response.status_code == 429 or response.status_code >= 500
    body = response.text[:500]
    raise ProviderError(
        f"{provider} returned HTTP {response.status_code}: {body}",
        status_code=response.status_code,
        retryable=retryable,
    )


class Provider(ABC):
    name: str

    @abstractmethod
    async def chat(self, req: ChatCompletionRequest, model: str) -> ChatCompletionResponse:
        """Return a complete (non-streaming) response."""

    @abstractmethod
    def stream_chat(self, req: ChatCompletionRequest, model: str) -> AsyncIterator[str]:
        """Yield text deltas as they arrive."""

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release network resources."""
