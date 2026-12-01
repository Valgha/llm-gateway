import fakeredis
import pytest

from gateway.ratelimit import MemoryRateLimiter, RedisRateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


async def test_request_bucket_limits_and_refills() -> None:
    clock = FakeClock()
    limiter = MemoryRateLimiter(clock)
    for _ in range(3):
        assert (await limiter.acquire("t", rpm=3, tpm=10_000, tokens=1)).allowed
    denied = await limiter.acquire("t", rpm=3, tpm=10_000, tokens=1)
    assert not denied.allowed
    assert denied.retry_after_s == pytest.approx(20.0)  # 1 request refills every 60/3 s

    clock.now += 20
    assert (await limiter.acquire("t", rpm=3, tpm=10_000, tokens=1)).allowed


async def test_token_bucket_is_checked_atomically_with_request_bucket() -> None:
    limiter = MemoryRateLimiter(FakeClock())
    assert (await limiter.acquire("t", rpm=100, tpm=1000, tokens=900)).allowed
    denied = await limiter.acquire("t", rpm=100, tpm=1000, tokens=200)
    assert not denied.allowed
    # The rejected request must not have consumed a request slot.
    assert denied.remaining_requests == 99


async def test_reconciliation_creates_debt() -> None:
    clock = FakeClock()
    limiter = MemoryRateLimiter(clock)
    assert (await limiter.acquire("t", rpm=100, tpm=600, tokens=100)).allowed
    await limiter.adjust_tokens("t", 600, delta=550)  # real usage was 650, not 100
    assert not (await limiter.acquire("t", rpm=100, tpm=600, tokens=10)).allowed
    clock.now += 6  # 10 tokens/s refill
    assert (await limiter.acquire("t", rpm=100, tpm=600, tokens=10)).allowed


async def test_tenants_are_isolated() -> None:
    limiter = MemoryRateLimiter(FakeClock())
    assert (await limiter.acquire("a", rpm=1, tpm=100, tokens=1)).allowed
    assert not (await limiter.acquire("a", rpm=1, tpm=100, tokens=1)).allowed
    assert (await limiter.acquire("b", rpm=1, tpm=100, tokens=1)).allowed


async def test_redis_backend_matches_semantics() -> None:
    redis = fakeredis.FakeAsyncRedis()
    limiter = RedisRateLimiter(redis)
    assert (await limiter.acquire("t", rpm=2, tpm=1000, tokens=10)).allowed
    assert (await limiter.acquire("t", rpm=2, tpm=1000, tokens=10)).allowed
    denied = await limiter.acquire("t", rpm=2, tpm=1000, tokens=10)
    assert not denied.allowed
    assert denied.retry_after_s > 0

    await limiter.adjust_tokens("t", 1000, delta=5000)
    balance = float(await redis.hget("gw:rl:t:tok", "tokens"))
    assert balance < 0  # the tenant now carries a token debt
    assert (await limiter.acquire("someone-else", rpm=2, tpm=1000, tokens=10)).allowed
