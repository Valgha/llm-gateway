import pytest

from gateway.config import ResilienceConfig, RouteConfig
from gateway.metrics import Metrics
from gateway.resilience import BreakerState
from gateway.router import AllTargetsFailedError, Router, UnknownModelError
from gateway.schemas import ChatCompletionRequest
from tests.conftest import ScriptedProvider

ROUTE = RouteConfig.model_validate(
    {
        "name": "m",
        "targets": [{"provider": "a", "model": "a-1"}, {"provider": "b", "model": "b-1"}],
    }
)
REQ = ChatCompletionRequest.model_validate(
    {"model": "m", "messages": [{"role": "user", "content": "hello"}]}
)


async def _no_sleep(_: float) -> None:
    return None


def make_router(a: ScriptedProvider, b: ScriptedProvider, **resilience: object) -> Router:
    cfg = ResilienceConfig.model_validate(
        {"max_retries_per_target": 1, "backoff_base_s": 0, **resilience}
    )
    return Router([ROUTE], {"a": a, "b": b}, cfg, Metrics(), sleep=_no_sleep)


async def test_retries_then_succeeds_on_primary() -> None:
    a, b = ScriptedProvider("a", [503]), ScriptedProvider("b")
    _, target = await make_router(a, b).chat(REQ)
    assert target.provider == "a" and a.calls == 2 and b.calls == 0


async def test_falls_back_when_primary_keeps_failing() -> None:
    a, b = ScriptedProvider("a", [503, 503]), ScriptedProvider("b")
    response, target = await make_router(a, b).chat(REQ)
    assert target.provider == "b"
    assert response.model == "b-1"


async def test_non_retryable_error_skips_retry_and_does_not_trip_breaker() -> None:
    a, b = ScriptedProvider("a", [401]), ScriptedProvider("b")
    router = make_router(a, b)
    _, target = await router.chat(REQ)
    assert target.provider == "b"
    assert a.calls == 1  # no pointless retry of an auth error
    assert router.breakers["a"].failures == 0


async def test_open_circuit_skips_provider_entirely() -> None:
    a, b = ScriptedProvider("a", [503] * 10), ScriptedProvider("b")
    router = make_router(a, b, breaker_failure_threshold=2, max_retries_per_target=1)
    await router.chat(REQ)
    assert router.breakers["a"].state is BreakerState.OPEN
    calls_before = a.calls
    await router.chat(REQ)
    assert a.calls == calls_before  # primary not even attempted while open


async def test_all_targets_failing_raises() -> None:
    router = make_router(ScriptedProvider("a", [500] * 5), ScriptedProvider("b", [500] * 5))
    with pytest.raises(AllTargetsFailedError) as info:
        await router.chat(REQ)
    assert len(info.value.errors) == 4


async def test_unknown_alias() -> None:
    with pytest.raises(UnknownModelError):
        make_router(ScriptedProvider("a"), ScriptedProvider("b")).targets("nope")


async def test_stream_falls_back_before_first_chunk() -> None:
    a, b = ScriptedProvider("a", [503, 503]), ScriptedProvider("b")
    opened = await make_router(a, b).open_stream(REQ)
    assert opened.target.provider == "b"
    text = "".join([chunk async for chunk in opened.chunks])
    assert text.startswith("[b-1#")
