"""OpenAI (and any OpenAI-compatible server: vLLM, Ollama, Together, Groq, ...)."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx

from gateway.config import ProviderConfig
from gateway.providers.base import Provider, ProviderError, raise_for_status
from gateway.schemas import ChatCompletionRequest, ChatCompletionResponse


class OpenAIProvider(Provider):
    def __init__(self, cfg: ProviderConfig, client: httpx.AsyncClient | None = None) -> None:
        self.name = cfg.name
        api_key = os.environ.get(cfg.api_key_env or "OPENAI_API_KEY", "")
        self._client = client or httpx.AsyncClient(
            base_url=cfg.base_url or "https://api.openai.com/v1",
            timeout=cfg.timeout_s,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    def _payload(self, req: ChatCompletionRequest, model: str, stream: bool) -> dict[str, Any]:
        body = req.model_dump(exclude_none=True)
        body["model"] = model
        body["stream"] = stream
        return body

    async def chat(self, req: ChatCompletionRequest, model: str) -> ChatCompletionResponse:
        try:
            response = await self._client.post(
                "/chat/completions", json=self._payload(req, model, stream=False)
            )
        except httpx.TransportError as exc:
            raise ProviderError(f"{self.name}: {exc!r}") from exc
        raise_for_status(response, self.name)
        return ChatCompletionResponse.model_validate(response.json())

    async def stream_chat(self, req: ChatCompletionRequest, model: str) -> AsyncIterator[str]:
        try:
            async with self._client.stream(
                "POST", "/chat/completions", json=self._payload(req, model, stream=True)
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise_for_status(response, self.name)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        return
                    for choice in json.loads(data).get("choices", []):
                        delta = (choice.get("delta") or {}).get("content")
                        if delta:
                            yield delta
        except httpx.TransportError as exc:
            raise ProviderError(f"{self.name}: {exc!r}") from exc

    async def embed(self, texts: list[str], model: str) -> list[list[float]]:
        try:
            response = await self._client.post("/embeddings", json={"model": model, "input": texts})
        except httpx.TransportError as exc:
            raise ProviderError(f"{self.name}: {exc!r}") from exc
        raise_for_status(response, self.name)
        rows = sorted(response.json()["data"], key=lambda row: row["index"])
        return [row["embedding"] for row in rows]

    async def aclose(self) -> None:
        await self._client.aclose()
