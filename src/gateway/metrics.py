"""Prometheus metrics. Each app instance owns its registry so tests stay isolated."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32)


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "gateway_requests_total",
            "Chat requests by route and outcome",
            ["route", "status"],
            registry=r,
        )
        self.request_latency = Histogram(
            "gateway_request_latency_seconds",
            "End-to-end gateway latency",
            ["route", "cache"],
            buckets=_LATENCY_BUCKETS,
            registry=r,
        )
        self.upstream_latency = Histogram(
            "gateway_upstream_latency_seconds",
            "Upstream latency (time-to-first-token for streams)",
            ["provider", "model"],
            buckets=_LATENCY_BUCKETS,
            registry=r,
        )
        self.upstream_errors = Counter(
            "gateway_upstream_errors_total", "Upstream errors", ["provider", "status"], registry=r
        )
        self.cache_lookups = Counter(
            "gateway_cache_lookups_total",
            "Cache lookups by result (exact, semantic, miss, bypass)",
            ["route", "result"],
            registry=r,
        )
        self.tokens = Counter(
            "gateway_tokens_total", "Tokens billed upstream", ["route", "kind"], registry=r
        )
        self.cost = Counter("gateway_cost_usd_total", "Upstream spend (USD)", ["route"], registry=r)
        self.cost_saved = Counter(
            "gateway_cost_saved_usd_total",
            "Spend avoided by cache hits (USD)",
            ["route"],
            registry=r,
        )
        self.fallbacks = Counter(
            "gateway_fallbacks_total",
            "Fallbacks to a secondary target",
            ["route", "to_provider"],
            registry=r,
        )
        self.rate_limited = Counter(
            "gateway_rate_limited_total",
            "Requests rejected by rate limiting",
            ["tenant"],
            registry=r,
        )
        self.breaker_state = Gauge(
            "gateway_circuit_state", "0=closed 1=half_open 2=open", ["provider"], registry=r
        )
        self.cache_entries = Gauge(
            "gateway_cache_entries", "Entries in the semantic cache", registry=r
        )
