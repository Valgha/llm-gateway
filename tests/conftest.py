from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from gateway.config import GatewayConfig, ProviderConfig
from gateway.main import create_app
from gateway.providers.base import ProviderError
from gateway.providers.mock import MockProvider
from gateway.schemas import ChatCompletionRequest, ChatCompletionResponse

USER_KEY = "test-key"
ADMIN_KEY = "admin-key"


class ScriptedProvider(MockProvider):
    """Mock that fails according to a script: each entry is None (succeed) or a status code."""

    def __init__(self, name: str, script: list[int | None] | None = None) -> None:
        super().__init__(ProviderConfig(name=name, kind="mock", latency_ms=0))
        self.script = list(script or [])

    def _maybe_fail(self) -> None:
        self.calls += 1
        status = self.script.pop(0) if self.script else None
        if status is not None:
            raise ProviderError(
                f"{self.name}: scripted {status}",
                status_code=status,
                retryable=status == 429 or status >= 500,
            )

    async def chat(self, req: ChatCompletionRequest, model: str) -> ChatCompletionResponse:
        self._maybe_fail()
        self.calls -= 1  # super().chat counts the call again
        return await super().chat(req, model)

    async def stream_chat(self, req: ChatCompletionRequest, model: str) -> AsyncIterator[str]:
        self._maybe_fail()
        for word in self.answer(req, model).split(" "):
            yield word + " "


def make_config(**overrides: Any) -> GatewayConfig:
    data: dict[str, Any] = {
        "providers": [
            {"name": "primary", "kind": "mock", "latency_ms": 0},
            {"name": "secondary", "kind": "mock", "latency_ms": 0},
        ],
        "routes": [
            {
                "name": "test-model",
                "targets": [
                    {"provider": "primary", "model": "big"},
                    {"provider": "secondary", "model": "small"},
                ],
            }
        ],
        "pricing": {"big": {"input": 2.5, "output": 10.0}, "small": {"input": 0.15, "output": 0.6}},
        "cache": {"similarity_threshold": 0.8, "max_temperature": 0.5},
        "rate_limit": {"requests_per_minute": 1000, "tokens_per_minute": 1_000_000},
        "resilience": {"max_retries_per_target": 1, "backoff_base_s": 0},
        "tenants": [
            {"name": "user", "api_key": USER_KEY},
            {"name": "ops", "api_key": ADMIN_KEY, "admin": True},
        ],
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            data[key] = {**data[key], **value}
        else:
            data[key] = value
    return GatewayConfig.model_validate(data)


def chat_body(content: str = "What is the capital of France?", **extra: Any) -> dict[str, Any]:
    return {
        "model": "test-model",
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "You are concise."},
            {"role": "user", "content": content},
        ],
        **extra,
    }


@pytest.fixture
def providers() -> dict[str, ScriptedProvider]:
    return {"primary": ScriptedProvider("primary"), "secondary": ScriptedProvider("secondary")}


@pytest.fixture
async def client(providers: dict[str, ScriptedProvider]) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(make_config(), providers=dict(providers))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://gateway",
        headers={"Authorization": f"Bearer {USER_KEY}"},
    ) as c:
        yield c
