import json

import httpx
import pytest

from gateway.config import expand_env
from gateway.main import create_app
from gateway.providers.anthropic import to_anthropic_payload
from gateway.schemas import ChatCompletionRequest
from tests.conftest import ADMIN_KEY, ScriptedProvider, chat_body, make_config


async def test_requires_valid_bearer_token(client: httpx.AsyncClient) -> None:
    r = await client.post("/v1/chat/completions", json=chat_body(), headers={"Authorization": ""})
    assert r.status_code == 401
    r = await client.post(
        "/v1/chat/completions", json=chat_body(), headers={"Authorization": "Bearer wrong"}
    )
    assert r.status_code == 401
    assert r.json()["error"]["type"] == "authentication_error"


async def test_unknown_model_is_404_with_openai_error_shape(client: httpx.AsyncClient) -> None:
    r = await client.post("/v1/chat/completions", json={**chat_body(), "model": "gpt-9"})
    assert r.status_code == 404
    assert "test-model" in r.json()["error"]["message"]


async def test_cache_miss_then_exact_then_semantic_hit(
    client: httpx.AsyncClient, providers: dict[str, ScriptedProvider]
) -> None:
    first = await client.post("/v1/chat/completions", json=chat_body())
    assert first.status_code == 200
    assert first.headers["x-gateway-cache"] == "miss"
    assert first.headers["x-gateway-provider"] == "primary"
    answer = first.json()["choices"][0]["message"]["content"]

    second = await client.post("/v1/chat/completions", json=chat_body())
    assert second.headers["x-gateway-cache"] == "hit-exact"
    assert second.json()["choices"][0]["message"]["content"] == answer

    third = await client.post(
        "/v1/chat/completions", json=chat_body("what is the capital of france")
    )
    assert third.headers["x-gateway-cache"] == "hit-semantic"
    assert float(third.headers["x-gateway-similarity"]) >= 0.8
    assert providers["primary"].calls == 1  # only the first request reached the upstream


async def test_bypass_header_and_hot_temperature_skip_cache(client: httpx.AsyncClient) -> None:
    await client.post("/v1/chat/completions", json=chat_body())
    r = await client.post(
        "/v1/chat/completions", json=chat_body(), headers={"x-gateway-cache": "bypass"}
    )
    assert r.headers["x-gateway-cache"] == "bypass"
    r = await client.post("/v1/chat/completions", json=chat_body(temperature=0.9))
    assert r.headers["x-gateway-cache"] == "bypass"


async def test_fallback_is_reported_in_headers(
    client: httpx.AsyncClient, providers: dict[str, ScriptedProvider]
) -> None:
    providers["primary"].script = [503, 503]
    r = await client.post("/v1/chat/completions", json=chat_body("fallback please"))
    assert r.status_code == 200
    assert r.headers["x-gateway-provider"] == "secondary"


async def test_all_upstreams_down_returns_502(
    client: httpx.AsyncClient, providers: dict[str, ScriptedProvider]
) -> None:
    providers["primary"].script = [500, 500]
    providers["secondary"].script = [500, 500]
    r = await client.post("/v1/chat/completions", json=chat_body("doomed"))
    assert r.status_code == 502
    assert r.json()["error"]["type"] == "upstream_error"


async def test_streaming_emits_openai_chunks_and_fills_cache(client: httpx.AsyncClient) -> None:
    body = chat_body("Stream me a haiku", stream=True)
    async with client.stream("POST", "/v1/chat/completions", json=body) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        lines = [line async for line in r.aiter_lines() if line.startswith("data:")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(line[5:]) for line in lines[:-1]]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)

    again = await client.post("/v1/chat/completions", json=chat_body("Stream me a haiku"))
    assert again.headers["x-gateway-cache"] == "hit-exact"
    assert again.json()["choices"][0]["message"]["content"] == streamed


async def test_rate_limit_returns_429_with_retry_after() -> None:
    app = create_app(make_config(rate_limit={"requests_per_minute": 2}))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://gw", headers={"Authorization": "Bearer test-key"}
    ) as c:
        codes = [
            (await c.post("/v1/chat/completions", json=chat_body(f"q{i}"))).status_code
            for i in range(3)
        ]
        assert codes == [200, 200, 429]
        r = await c.post("/v1/chat/completions", json=chat_body("q4"))
        assert int(r.headers["retry-after"]) >= 1
        assert r.json()["error"]["type"] == "rate_limit_error"


async def test_metrics_endpoint_exposes_cache_and_cost(client: httpx.AsyncClient) -> None:
    await client.post("/v1/chat/completions", json=chat_body())
    await client.post("/v1/chat/completions", json=chat_body())
    text = (await client.get("/metrics")).text
    assert 'gateway_cache_lookups_total{result="exact",route="test-model"} 1.0' in text
    assert "gateway_cost_saved_usd_total" in text
    assert 'gateway_requests_total{route="test-model",status="200"} 2.0' in text


async def test_admin_endpoints_require_admin_key(client: httpx.AsyncClient) -> None:
    assert (await client.get("/admin/stats")).status_code == 403
    admin = {"Authorization": f"Bearer {ADMIN_KEY}"}
    await client.post("/v1/chat/completions", json=chat_body())
    stats = (await client.get("/admin/stats", headers=admin)).json()
    assert stats["cache"]["entries"] == 1
    assert (await client.delete("/admin/cache", headers=admin)).json() == {"cleared": 1}


async def test_health_and_models(client: httpx.AsyncClient) -> None:
    assert (await client.get("/healthz")).json()["status"] == "ok"
    assert (await client.get("/readyz")).status_code == 200
    models = (await client.get("/v1/models")).json()
    assert [m["id"] for m in models["data"]] == ["test-model"]


def test_anthropic_translation_merges_system_and_consecutive_turns() -> None:
    req = ChatCompletionRequest.model_validate(
        {
            "model": "x",
            "temperature": 1.5,
            "messages": [
                {"role": "system", "content": "Rule one."},
                {"role": "developer", "content": "Rule two."},
                {"role": "user", "content": "Hi"},
                {"role": "user", "content": "Again"},
                {"role": "assistant", "content": "Hello"},
            ],
        }
    )
    payload = to_anthropic_payload(req, "claude", stream=False)
    assert payload["system"] == "Rule one.\n\nRule two."
    assert payload["messages"] == [
        {"role": "user", "content": "Hi\n\nAgain"},
        {"role": "assistant", "content": "Hello"},
    ]
    assert payload["temperature"] == 1.0  # Anthropic caps temperature at 1
    assert payload["max_tokens"] == 1024


def test_env_expansion_rejects_missing_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRESENT", "s3cret")
    monkeypatch.delenv("ABSENT", raising=False)
    assert expand_env("key: ${PRESENT}") == "key: s3cret"
    assert expand_env("key: ${ABSENT:-fallback}") == "key: fallback"
    with pytest.raises(ValueError, match="ABSENT"):
        expand_env("key: ${ABSENT}")
