from gateway.resilience import BreakerState, CircuitBreaker, backoff_delay


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_breaker_opens_after_threshold_and_recovers_via_half_open() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=3, reset_timeout_s=10, clock=clock)

    for _ in range(2):
        assert breaker.allow()
        breaker.record_failure()
    assert breaker.state is BreakerState.CLOSED

    assert breaker.allow()
    breaker.record_failure()
    assert breaker.state is BreakerState.OPEN
    assert not breaker.allow()

    clock.now = 10.0
    assert breaker.allow()  # the single half-open probe
    assert breaker.state is BreakerState.HALF_OPEN
    assert not breaker.allow()  # concurrent requests are still rejected

    breaker.record_success()
    assert breaker.state is BreakerState.CLOSED
    assert breaker.failures == 0


def test_failed_probe_reopens_breaker() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, reset_timeout_s=5, clock=clock)
    breaker.record_failure()
    clock.now = 5.0
    assert breaker.allow()
    breaker.record_failure()
    assert breaker.state is BreakerState.OPEN
    clock.now = 9.0
    assert not breaker.allow()


def test_success_resets_failure_count() -> None:
    breaker = CircuitBreaker(failure_threshold=2)
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    assert breaker.state is BreakerState.CLOSED


def test_backoff_is_bounded_full_jitter() -> None:
    assert backoff_delay(3, base_s=0) == 0
    for attempt in range(10):
        assert 0 <= backoff_delay(attempt, base_s=0.1, cap_s=1.0) <= 1.0
