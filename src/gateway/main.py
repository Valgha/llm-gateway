"""FastAPI application: OpenAI-compatible endpoints plus health, metrics and admin APIs."""

# No `from __future__ import annotations` here: FastAPI must evaluate the dependency
# annotations (which reference closures defined inside create_app) at definition time.
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.asyncio import Redis

from gateway import __version__
from gateway.cache import HashingEmbedder, OpenAIEmbedder, SemanticCache, VectorStore
from gateway.cache.embedder import Embedder
from gateway.config import GatewayConfig, Settings, load_config
from gateway.metrics import Metrics
from gateway.providers import OpenAIProvider, Provider, build_provider
from gateway.ratelimit import MemoryRateLimiter, RateLimiter, RedisRateLimiter
from gateway.router import Router
from gateway.schemas import ChatCompletionRequest
from gateway.service import CacheMode, GatewayError, GatewayService, Tenant

log = logging.getLogger("gateway")


def _error(
    status: int, message: str, error_type: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    body = {"error": {"message": message, "type": error_type, "code": status}}
    return JSONResponse(body, status_code=status, headers=headers)


def create_app(
    cfg: GatewayConfig,
    *,
    settings: Settings | None = None,
    providers: dict[str, Provider] | None = None,
    redis: Redis | None = None,
) -> FastAPI:
    settings = settings or Settings()
    metrics = Metrics()
    providers = providers or {p.name: build_provider(p) for p in cfg.providers}
    router = Router(cfg.routes, providers, cfg.resilience, metrics)

    cache: SemanticCache | None = None
    if cfg.cache.enabled:
        embedder: Embedder
        if cfg.cache.embedder == "openai":
            provider = providers[cfg.cache.embedding_provider or ""]
            if not isinstance(provider, OpenAIProvider):
                raise ValueError("cache.embedding_provider must be an openai-kind provider")
            embedder = OpenAIEmbedder(provider, cfg.cache.embedding_model)
        else:
            embedder = HashingEmbedder()
        cache = SemanticCache(
            cfg.cache, embedder, VectorStore(cfg.cache.max_entries, cfg.cache.ttl_s)
        )

    limiter: RateLimiter | None = None
    if cfg.rate_limit.enabled:
        if cfg.rate_limit.backend == "redis":
            redis = redis or Redis.from_url(settings.redis_url)
            limiter = RedisRateLimiter(redis)
        else:
            limiter = MemoryRateLimiter()

    service = GatewayService(cfg, router, cache, limiter, metrics)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        for provider in providers.values():
            await provider.aclose()
        if redis is not None:
            await redis.aclose()

    app = FastAPI(
        title="LLM Gateway",
        version=__version__,
        description=(
            "OpenAI-compatible gateway with semantic caching, rate limiting and fallback. "
            "Demo: call POST /v1/chat/completions with the header "
            "`authorization: Bearer demo-key` and model `demo-model`. Send the same question "
            "twice to see `x-gateway-cache: hit-exact`; the mock primary fails 30% of the time, "
            "so watch `x-gateway-provider` switch to the fallback. "
            "Source: https://github.com/Valgha/llm-gateway"
        ),
        lifespan=lifespan,
    )
    app.state.service = service

    @app.exception_handler(GatewayError)
    async def _gateway_error(_: Request, exc: GatewayError) -> JSONResponse:
        return _error(exc.status_code, exc.message, exc.error_type, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(400, str(exc.errors()), "invalid_request_error")

    def tenant(authorization: Annotated[str | None, Header()] = None) -> Tenant:
        return service.authenticate(authorization)

    def admin(t: Annotated[Tenant, Depends(tenant)]) -> Tenant:
        if not t.admin and service.cfg.require_auth:
            raise GatewayError(403, "admin key required", error_type="permission_error")
        return t

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        req: ChatCompletionRequest,
        t: Annotated[Tenant, Depends(tenant)],
        x_gateway_cache: Annotated[str | None, Header()] = None,
    ) -> Response:
        mode: CacheMode = "bypass" if (x_gateway_cache or "").lower() == "bypass" else "default"
        try:
            if req.stream:
                body, outcome = await service.stream(req, t, mode)
                metrics.requests.labels(req.model, "200").inc()
                return StreamingResponse(
                    body, media_type="text/event-stream", headers=outcome.headers()
                )
            response, outcome = await service.complete(req, t, mode)
        except GatewayError as exc:
            metrics.requests.labels(req.model, str(exc.status_code)).inc()
            raise
        metrics.requests.labels(req.model, "200").inc()
        return JSONResponse(response.model_dump(exclude_none=True), headers=outcome.headers())

    @app.get("/v1/models")
    async def list_models(_: Annotated[Tenant, Depends(tenant)]) -> dict[str, object]:
        return {
            "object": "list",
            "data": [{"id": a, "object": "model", "owned_by": "gateway"} for a in router.aliases],
        }

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse("docs")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        states = router.breaker_states()
        ready = any(state != "open" for state in states.values())
        return JSONResponse({"ready": ready, "circuits": states}, status_code=200 if ready else 503)

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/admin/stats")
    async def stats(_: Annotated[Tenant, Depends(admin)]) -> dict[str, object]:
        return {
            "circuits": router.breaker_states(),
            "cache": None
            if cache is None
            else {
                "entries": len(cache.store),
                "hit_rate": round(cache.hit_rate(), 4),
                "lookups": cache.stats,
                "similarity_threshold": cache.cfg.similarity_threshold,
            },
        }

    @app.delete("/admin/cache")
    async def clear_cache(_: Annotated[Tenant, Depends(admin)]) -> dict[str, int]:
        if cache is None:
            return {"cleared": 0}
        cleared = len(cache.store)
        cache.store.clear()
        metrics.cache_entries.set(0)
        return {"cleared": cleared}

    return app


def app_from_env() -> FastAPI:
    """Entrypoint for ``uvicorn gateway.main:app_from_env --factory``."""
    settings = Settings()
    logging.basicConfig(level=settings.log_level)
    return create_app(load_config(settings.config_path), settings=settings)
