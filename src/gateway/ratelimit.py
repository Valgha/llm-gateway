"""Per-tenant dual token-bucket rate limiting (requests/min and tokens/min).

Both buckets are checked and debited atomically: a request is admitted only if *both* have
capacity, so a rejected request never consumes from either. Token usage is first debited using
an estimate (prompt + max_tokens) and later reconciled against the real usage the upstream
reports, so a tenant can't game the limiter with a small ``max_tokens``.

Two interchangeable backends: in-process memory (single replica) and Redis with a Lua script
(atomic across any number of gateway replicas).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from redis.asyncio import Redis


@dataclass(frozen=True)
class RateDecision:
    allowed: bool
    retry_after_s: float
    remaining_requests: int
    remaining_tokens: int


class RateLimiter(Protocol):
    async def acquire(self, tenant: str, rpm: int, tpm: int, tokens: int) -> RateDecision: ...

    async def adjust_tokens(self, tenant: str, tpm: int, delta: int) -> None: ...


class TokenBucket:
    def __init__(self, capacity: float, refill_per_s: float, now: float) -> None:
        self.capacity = capacity
        self.refill_per_s = refill_per_s
        self.tokens = capacity
        self.updated = now

    def refill(self, now: float) -> None:
        elapsed = max(0.0, now - self.updated)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_s)
        self.updated = now

    def wait_for(self, amount: float) -> float:
        deficit = amount - self.tokens
        return 0.0 if deficit <= 0 else deficit / self.refill_per_s


class MemoryRateLimiter:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._buckets: dict[tuple[str, str], TokenBucket] = {}

    def _bucket(self, tenant: str, kind: str, per_minute: int, now: float) -> TokenBucket:
        key = (tenant, kind)
        bucket = self._buckets.get(key)
        if bucket is None or bucket.capacity != per_minute:
            bucket = self._buckets[key] = TokenBucket(per_minute, per_minute / 60, now)
        bucket.refill(now)
        return bucket

    async def acquire(self, tenant: str, rpm: int, tpm: int, tokens: int) -> RateDecision:
        # No await between read and write: atomic within the event loop.
        now = self._clock()
        req = self._bucket(tenant, "req", rpm, now)
        tok = self._bucket(tenant, "tok", tpm, now)
        tokens = min(tokens, tpm)  # a single request larger than the bucket could never pass
        if req.tokens >= 1 and tok.tokens >= tokens:
            req.tokens -= 1
            tok.tokens -= tokens
            return RateDecision(True, 0.0, int(req.tokens), int(tok.tokens))
        wait = max(req.wait_for(1), tok.wait_for(tokens))
        return RateDecision(False, wait, int(req.tokens), int(tok.tokens))

    async def adjust_tokens(self, tenant: str, tpm: int, delta: int) -> None:
        bucket = self._bucket(tenant, "tok", tpm, self._clock())
        bucket.tokens -= delta  # may go negative: the tenant carries a debt into the next window


_ACQUIRE_LUA = """
local function refill(key, cap, rate, now)
  local d = redis.call('HMGET', key, 'tokens', 'ts')
  local tokens = tonumber(d[1])
  local ts = tonumber(d[2])
  if tokens == nil then
    tokens = cap
    ts = now
  end
  return math.min(cap, tokens + math.max(0, now - ts) * rate)
end
local now = tonumber(ARGV[1])
local rcap, rrate = tonumber(ARGV[2]), tonumber(ARGV[3])
local tcap, trate = tonumber(ARGV[4]), tonumber(ARGV[5])
local tcost, ttl = tonumber(ARGV[6]), tonumber(ARGV[7])
local r = refill(KEYS[1], rcap, rrate, now)
local t = refill(KEYS[2], tcap, trate, now)
local allowed = 0
local wait = 0
if r >= 1 and t >= tcost then
  r = r - 1
  t = t - tcost
  allowed = 1
else
  if r < 1 then wait = math.max(wait, (1 - r) / rrate) end
  if t < tcost then wait = math.max(wait, (tcost - t) / trate) end
end
redis.call('HSET', KEYS[1], 'tokens', r, 'ts', now)
redis.call('HSET', KEYS[2], 'tokens', t, 'ts', now)
redis.call('EXPIRE', KEYS[1], ttl)
redis.call('EXPIRE', KEYS[2], ttl)
return {allowed, tostring(wait), tostring(r), tostring(t)}
"""


class RedisRateLimiter:
    def __init__(self, redis: Redis, prefix: str = "gw:rl") -> None:
        self._redis = redis
        self._prefix = prefix
        self._script = redis.register_script(_ACQUIRE_LUA)

    def _keys(self, tenant: str) -> list[str]:
        return [f"{self._prefix}:{tenant}:req", f"{self._prefix}:{tenant}:tok"]

    async def acquire(self, tenant: str, rpm: int, tpm: int, tokens: int) -> RateDecision:
        tokens = min(tokens, tpm)
        allowed, wait, req_left, tok_left = await self._script(
            keys=self._keys(tenant),
            args=[time.time(), rpm, rpm / 60, tpm, tpm / 60, tokens, 120],
        )
        return RateDecision(
            bool(int(allowed)), float(wait), int(float(req_left)), int(float(tok_left))
        )

    async def adjust_tokens(self, tenant: str, tpm: int, delta: int) -> None:
        await self._redis.hincrbyfloat(self._keys(tenant)[1], "tokens", -delta)
