"""Routes a model alias to an ordered chain of (provider, model) targets with fallback."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field

from gateway.config import ResilienceConfig, RouteConfig, RouteTarget
from gateway.metrics import Metrics
from gateway.providers.base import Provider, ProviderError
from gateway.resilience import BreakerState, CircuitBreaker, backoff_delay
from gateway.schemas import ChatCompletionRequest, ChatCompletionResponse


class UnknownModelError(Exception):
    pass


@dataclass
class AllTargetsFailedError(Exception):
    route: str
    errors: list[str] = field(default_factory=list)
    status_code: int = 502

    def __str__(self) -> str:
        return f"all targets for {self.route!r} failed: " + "; ".join(self.errors)


@dataclass
class OpenStream:
    target: RouteTarget
    chunks: AsyncIterator[str]


@dataclass
class _Attempt:
    target: RouteTarget
    provider: Provider
    breaker: CircuitBreaker
    skip_target: bool = False


class Router:
    def __init__(
        self,
        routes: list[RouteConfig],
        providers: dict[str, Provider],
        resilience: ResilienceConfig,
        metrics: Metrics,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._routes = {r.name: r for r in routes}
        self._providers = providers
        self._cfg = resilience
        self._metrics = metrics
        self._sleep = sleep
        self.breakers = {
            name: CircuitBreaker(resilience.breaker_failure_threshold, resilience.breaker_reset_s)
            for name in providers
        }

    @property
    def aliases(self) -> list[str]:
        return list(self._routes)

    def targets(self, alias: str) -> list[RouteTarget]:
        route = self._routes.get(alias)
        if route is None:
            raise UnknownModelError(alias)
        return route.targets

    async def _attempts(self, alias: str) -> AsyncIterator[_Attempt]:
        """Yield every (target, attempt) the fallback policy allows, sleeping between retries."""
        for index, target in enumerate(self.targets(alias)):
            breaker = self.breakers[target.provider]
            if index > 0:
                self._metrics.fallbacks.labels(alias, target.provider).inc()
            for attempt in range(self._cfg.max_retries_per_target + 1):
                if attempt > 0:
                    await self._sleep(backoff_delay(attempt - 1, self._cfg.backoff_base_s))
                if not breaker.allow():
                    break
                current = _Attempt(target, self._providers[target.provider], breaker)
                yield current
                if current.skip_target:
                    break

    def _record_error(self, attempt: _Attempt, exc: ProviderError, errors: list[str]) -> None:
        errors.append(str(exc))
        if exc.retryable:
            attempt.breaker.record_failure()
        else:
            # Retrying a 4xx on the same target is pointless; move on to the next one.
            attempt.breaker.release_probe()
            attempt.skip_target = True
        status = str(exc.status_code or "network")
        self._metrics.upstream_errors.labels(attempt.target.provider, status).inc()
        self._publish_breaker(attempt.target.provider, attempt.breaker)

    def _publish_breaker(self, provider: str, breaker: CircuitBreaker) -> None:
        self._metrics.breaker_state.labels(provider).set(int(breaker.state))

    async def chat(self, req: ChatCompletionRequest) -> tuple[ChatCompletionResponse, RouteTarget]:
        errors: list[str] = []
        async for attempt in self._attempts(req.model):
            target = attempt.target
            started = time.perf_counter()
            try:
                response = await attempt.provider.chat(req, target.model)
            except ProviderError as exc:
                self._record_error(attempt, exc, errors)
                continue
            self._metrics.upstream_latency.labels(target.provider, target.model).observe(
                time.perf_counter() - started
            )
            attempt.breaker.record_success()
            self._publish_breaker(target.provider, attempt.breaker)
            return response, target
        raise AllTargetsFailedError(req.model, errors or ["no target available (circuits open)"])

    async def open_stream(self, req: ChatCompletionRequest) -> OpenStream:
        """Start a stream, falling back between targets until the *first* chunk arrives.

        After the first byte reaches the client we can no longer switch providers, so any later
        failure is surfaced to the caller as a stream error.
        """
        errors: list[str] = []
        async for attempt in self._attempts(req.model):
            target = attempt.target
            started = time.perf_counter()
            iterator = attempt.provider.stream_chat(req, target.model).__aiter__()
            try:
                first = await iterator.__anext__()
            except StopAsyncIteration:
                first = ""
            except ProviderError as exc:
                self._record_error(attempt, exc, errors)
                continue
            # For streams this is time-to-first-token, the latency users actually feel.
            self._metrics.upstream_latency.labels(target.provider, target.model).observe(
                time.perf_counter() - started
            )
            attempt.breaker.record_success()
            self._publish_breaker(target.provider, attempt.breaker)
            return OpenStream(target, _prepend(first, iterator))
        raise AllTargetsFailedError(req.model, errors or ["no target available (circuits open)"])

    def breaker_states(self) -> dict[str, str]:
        return {name: BreakerState(b.state).name.lower() for name, b in self.breakers.items()}


async def _prepend(first: str, rest: AsyncIterator[str]) -> AsyncIterator[str]:
    if first:
        yield first
    async for chunk in rest:
        yield chunk
