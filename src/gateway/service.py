"""The request pipeline: auth -> rate limit -> cache -> route/fallback -> account -> cache fill."""

from __future__ import annotations

import hmac
import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal

from gateway.cache import SemanticCache
from gateway.config import GatewayConfig
from gateway.metrics import Metrics
from gateway.pricing import PriceBook
from gateway.ratelimit import RateDecision, RateLimiter
from gateway.router import AllTargetsFailedError, Router, UnknownModelError
from gateway.schemas import ChatCompletionRequest, ChatCompletionResponse, Usage
from gateway.tokens import estimate_prompt_tokens, estimate_text_tokens

CacheMode = Literal["default", "bypass"]


class GatewayError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: str = "gateway_error",
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.headers = headers or {}


@dataclass(frozen=True)
class Tenant:
    name: str
    rpm: int
    tpm: int
    admin: bool = False


@dataclass
class Outcome:
    cache: str = "bypass"
    similarity: float | None = None
    provider: str | None = None
    decision: RateDecision | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)

    def headers(self) -> dict[str, str]:
        headers = {"x-gateway-cache": self.cache, **self.extra_headers}
        if self.similarity is not None:
            headers["x-gateway-similarity"] = f"{self.similarity:.4f}"
        if self.provider:
            headers["x-gateway-provider"] = self.provider
        if self.decision is not None:
            headers["x-ratelimit-remaining-requests"] = str(
                max(0, self.decision.remaining_requests)
            )
            headers["x-ratelimit-remaining-tokens"] = str(max(0, self.decision.remaining_tokens))
        return headers


def _sse(payload: dict[str, object]) -> str:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


class GatewayService:
    def __init__(
        self,
        cfg: GatewayConfig,
        router: Router,
        cache: SemanticCache | None,
        limiter: RateLimiter | None,
        metrics: Metrics,
    ) -> None:
        self.cfg = cfg
        self.router = router
        self.cache = cache
        self.limiter = limiter
        self.metrics = metrics
        self.prices = PriceBook(cfg.pricing)
        rl = cfg.rate_limit
        self._tenants = [
            (
                t.api_key,
                Tenant(
                    t.name,
                    t.requests_per_minute or rl.requests_per_minute,
                    t.tokens_per_minute or rl.tokens_per_minute,
                    t.admin,
                ),
            )
            for t in cfg.tenants
        ]
        self._anonymous = Tenant("anonymous", rl.requests_per_minute, rl.tokens_per_minute)

    # -- auth ---------------------------------------------------------------------------------

    def authenticate(self, authorization: str | None) -> Tenant:
        if not self.cfg.require_auth:
            return self._anonymous
        if not authorization or not authorization.lower().startswith("bearer "):
            raise GatewayError(401, "missing bearer token", error_type="authentication_error")
        presented = authorization[7:].strip().encode()
        for key, tenant in self._tenants:
            # Constant-time comparison so key prefixes can't be discovered by timing.
            if hmac.compare_digest(presented, key.encode()):
                return tenant
        raise GatewayError(401, "invalid API key", error_type="authentication_error")

    # -- admission ----------------------------------------------------------------------------

    def _estimate(self, req: ChatCompletionRequest) -> int:
        completion = req.max_tokens or self.cfg.rate_limit.default_completion_tokens
        return estimate_prompt_tokens(req) + completion

    async def _admit(self, tenant: Tenant, estimate: int) -> RateDecision | None:
        if self.limiter is None or not self.cfg.rate_limit.enabled:
            return None
        decision = await self.limiter.acquire(tenant.name, tenant.rpm, tenant.tpm, estimate)
        if not decision.allowed:
            self.metrics.rate_limited.labels(tenant.name).inc()
            retry = max(1, round(decision.retry_after_s + 0.5))
            raise GatewayError(
                429,
                f"rate limit exceeded for tenant {tenant.name!r}; retry in {retry}s",
                error_type="rate_limit_error",
                headers={"retry-after": str(retry)},
            )
        return decision

    async def _reconcile(self, tenant: Tenant, estimate: int, actual: int) -> None:
        if self.limiter is not None and self.cfg.rate_limit.enabled:
            await self.limiter.adjust_tokens(tenant.name, tenant.tpm, actual - estimate)

    def _validate(self, req: ChatCompletionRequest) -> None:
        try:
            self.router.targets(req.model)
        except UnknownModelError:
            raise GatewayError(
                404,
                f"unknown model {req.model!r}; available: {', '.join(self.router.aliases)}",
                error_type="invalid_request_error",
            ) from None

    # -- accounting ---------------------------------------------------------------------------

    def _account(self, route: str, model: str, usage: Usage) -> None:
        self.metrics.tokens.labels(route, "prompt").inc(usage.prompt_tokens)
        self.metrics.tokens.labels(route, "completion").inc(usage.completion_tokens)
        self.metrics.cost.labels(route).inc(self.prices.cost_usd(model, usage))

    async def _cache_lookup(
        self, req: ChatCompletionRequest, mode: CacheMode, outcome: Outcome
    ) -> ChatCompletionResponse | None:
        if self.cache is None or mode == "bypass" or not self.cache.is_cacheable(req):
            self.metrics.cache_lookups.labels(req.model, "bypass").inc()
            return None
        hit = await self.cache.lookup(req)
        if hit is None:
            outcome.cache = "miss"
            self.metrics.cache_lookups.labels(req.model, "miss").inc()
            return None
        outcome.cache = f"hit-{hit.kind}"
        outcome.similarity = hit.similarity
        self.metrics.cache_lookups.labels(req.model, hit.kind).inc()
        saved = self.prices.cost_usd(hit.response.model, hit.response.usage)
        self.metrics.cost_saved.labels(req.model).inc(saved)
        return hit.response.model_copy(
            update={"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time())}
        )

    # -- non-streaming ------------------------------------------------------------------------

    async def complete(
        self, req: ChatCompletionRequest, tenant: Tenant, mode: CacheMode = "default"
    ) -> tuple[ChatCompletionResponse, Outcome]:
        started = time.perf_counter()
        self._validate(req)
        estimate = self._estimate(req)
        outcome = Outcome(decision=await self._admit(tenant, estimate))
        try:
            cached = await self._cache_lookup(req, mode, outcome)
            if cached is not None:
                # Cache hits cost no upstream tokens, so refund the token estimate.
                await self._reconcile(tenant, estimate, 0)
                return cached, outcome
            try:
                response, target = await self.router.chat(req)
            except AllTargetsFailedError as exc:
                await self._reconcile(tenant, estimate, 0)
                raise GatewayError(502, str(exc), error_type="upstream_error") from exc
            outcome.provider = target.provider
            usage = response.usage
            if not usage.total_tokens:
                usage = Usage(
                    prompt_tokens=estimate_prompt_tokens(req),
                    completion_tokens=estimate_text_tokens(response.text()),
                )
                usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
            await self._reconcile(tenant, estimate, usage.total_tokens)
            self._account(req.model, target.model, usage)
            if outcome.cache == "miss" and self.cache is not None:
                await self.cache.put(req, response)
                self.metrics.cache_entries.set(len(self.cache.store))
            return response, outcome
        finally:
            self.metrics.request_latency.labels(req.model, outcome.cache).observe(
                time.perf_counter() - started
            )

    # -- streaming ----------------------------------------------------------------------------

    async def stream(
        self, req: ChatCompletionRequest, tenant: Tenant, mode: CacheMode = "default"
    ) -> tuple[AsyncIterator[str], Outcome]:
        started = time.perf_counter()
        self._validate(req)
        estimate = self._estimate(req)
        outcome = Outcome(decision=await self._admit(tenant, estimate))
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        def chunk(delta: dict[str, str], finish: str | None = None) -> str:
            return _sse(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
            )

        cached = await self._cache_lookup(req, mode, outcome)
        if cached is not None:
            await self._reconcile(tenant, estimate, 0)

            async def replay() -> AsyncIterator[str]:
                yield chunk({"role": "assistant", "content": cached.text()})
                yield chunk({}, "stop")
                yield "data: [DONE]\n\n"
                self.metrics.request_latency.labels(req.model, outcome.cache).observe(
                    time.perf_counter() - started
                )

            return replay(), outcome

        try:
            opened = await self.router.open_stream(req)
        except AllTargetsFailedError as exc:
            await self._reconcile(tenant, estimate, 0)
            raise GatewayError(502, str(exc), error_type="upstream_error") from exc
        outcome.provider = opened.target.provider

        async def relay() -> AsyncIterator[str]:
            parts: list[str] = []
            yield chunk({"role": "assistant", "content": ""})
            try:
                async for delta in opened.chunks:
                    parts.append(delta)
                    yield chunk({"content": delta})
            except Exception as exc:  # the client already has a 200; report in-band
                self.metrics.requests.labels(req.model, "stream_error").inc()
                yield _sse({"error": {"message": str(exc), "type": "upstream_error"}})
                await self._reconcile(tenant, estimate, estimate_prompt_tokens(req))
                return
            yield chunk({}, "stop")
            yield "data: [DONE]\n\n"
            text = "".join(parts)
            usage = Usage(
                prompt_tokens=estimate_prompt_tokens(req),
                completion_tokens=estimate_text_tokens(text),
            )
            usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
            await self._reconcile(tenant, estimate, usage.total_tokens)
            self._account(req.model, opened.target.model, usage)
            if outcome.cache == "miss" and self.cache is not None:
                await self.cache.put(
                    req, _as_response(completion_id, created, opened.target.model, text, usage)
                )
                self.metrics.cache_entries.set(len(self.cache.store))
            self.metrics.request_latency.labels(req.model, outcome.cache).observe(
                time.perf_counter() - started
            )

        return relay(), outcome


def _as_response(
    completion_id: str, created: int, model: str, text: str, usage: Usage
) -> ChatCompletionResponse:
    return ChatCompletionResponse.model_validate(
        {
            "id": completion_id,
            "created": created,
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}],
            "usage": usage.model_dump(),
        }
    )
