"""Anthropic Messages API, translated to and from the OpenAI chat schema."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx

from gateway.config import ProviderConfig
from gateway.providers.base import Provider, ProviderError, raise_for_status
from gateway.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    Usage,
)

_DEFAULT_MAX_TOKENS = 1024
_STOP_REASONS = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}


def to_anthropic_payload(req: ChatCompletionRequest, model: str, stream: bool) -> dict[str, Any]:
    system = "\n\n".join(m.text() for m in req.messages if m.role in ("system", "developer"))
    messages: list[dict[str, str]] = []
    for m in req.messages:
        if m.role in ("system", "developer"):
            continue
        role = "assistant" if m.role == "assistant" else "user"
        # Anthropic requires alternating roles; merge consecutive same-role turns.
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] += "\n\n" + m.text()
        else:
            messages.append({"role": role, "content": m.text()})
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": req.max_tokens or _DEFAULT_MAX_TOKENS,
        "stream": stream,
    }
    if system:
        payload["system"] = system
    if req.temperature is not None:
        payload["temperature"] = min(req.temperature, 1.0)
    if req.top_p is not None:
        payload["top_p"] = req.top_p
    return payload


class AnthropicProvider(Provider):
    def __init__(self, cfg: ProviderConfig, client: httpx.AsyncClient | None = None) -> None:
        self.name = cfg.name
        api_key = os.environ.get(cfg.api_key_env or "ANTHROPIC_API_KEY", "")
        self._client = client or httpx.AsyncClient(
            base_url=cfg.base_url or "https://api.anthropic.com/v1",
            timeout=cfg.timeout_s,
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
        )

    async def chat(self, req: ChatCompletionRequest, model: str) -> ChatCompletionResponse:
        try:
            response = await self._client.post(
                "/messages", json=to_anthropic_payload(req, model, stream=False)
            )
        except httpx.TransportError as exc:
            raise ProviderError(f"{self.name}: {exc!r}") from exc
        raise_for_status(response, self.name)
        data = response.json()
        text = "".join(b.get("text", "") for b in data.get("content", []) if b["type"] == "text")
        usage = data.get("usage", {})
        prompt, completion = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        return ChatCompletionResponse(
            id=data.get("id", f"chatcmpl-{uuid.uuid4().hex}"),
            created=int(time.time()),
            model=model,
            choices=[
                Choice(
                    message=ChatMessage(role="assistant", content=text),
                    finish_reason=_STOP_REASONS.get(data.get("stop_reason", ""), "stop"),
                )
            ],
            usage=Usage(
                prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
            ),
        )

    async def stream_chat(self, req: ChatCompletionRequest, model: str) -> AsyncIterator[str]:
        try:
            async with self._client.stream(
                "POST", "/messages", json=to_anthropic_payload(req, model, stream=True)
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise_for_status(response, self.name)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[len("data:") :].strip())
                    if event.get("type") == "content_block_delta":
                        delta = event.get("delta", {})
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            yield delta["text"]
                    elif event.get("type") == "message_stop":
                        return
        except httpx.TransportError as exc:
            raise ProviderError(f"{self.name}: {exc!r}") from exc

    async def aclose(self) -> None:
        await self._client.aclose()
