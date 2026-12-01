"""Gateway configuration: a YAML file (routes, providers, tenants) plus env-driven settings."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProviderConfig(BaseModel):
    name: str
    kind: Literal["openai", "anthropic", "mock"]
    base_url: str | None = None
    api_key_env: str | None = None
    timeout_s: float = 60.0
    # Only used by the mock provider (benchmarks, tests, offline demos).
    latency_ms: float = 400.0
    latency_jitter: float = 0.25
    failure_rate: float = 0.0


class RouteTarget(BaseModel):
    provider: str
    model: str


class RouteConfig(BaseModel):
    """A model alias exposed to clients, backed by an ordered fallback chain."""

    name: str
    targets: list[RouteTarget] = Field(min_length=1)


class ModelPrice(BaseModel):
    """USD per one million tokens."""

    input: float
    output: float


class CacheConfig(BaseModel):
    enabled: bool = True
    # 0.95 is the highest hit rate with zero wrong answers in bench/RESULTS.md (hashing embedder).
    similarity_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    ttl_s: int = 3600
    max_entries: int = 10_000
    # Sampling at high temperature is meant to be non-deterministic, so it is never cached.
    max_temperature: float = 0.3
    embedder: Literal["hashing", "openai"] = "hashing"
    embedding_model: str = "text-embedding-3-small"
    embedding_provider: str | None = None


class RateLimitConfig(BaseModel):
    enabled: bool = True
    backend: Literal["memory", "redis"] = "memory"
    requests_per_minute: int = 120
    tokens_per_minute: int = 200_000
    default_completion_tokens: int = 256


class TenantConfig(BaseModel):
    name: str
    api_key: str
    requests_per_minute: int | None = None
    tokens_per_minute: int | None = None
    admin: bool = False


class ResilienceConfig(BaseModel):
    max_retries_per_target: int = 1
    backoff_base_s: float = 0.2
    breaker_failure_threshold: int = 5
    breaker_reset_s: float = 30.0


class GatewayConfig(BaseModel):
    providers: list[ProviderConfig]
    routes: list[RouteConfig]
    pricing: dict[str, ModelPrice] = Field(default_factory=dict)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    resilience: ResilienceConfig = Field(default_factory=ResilienceConfig)
    tenants: list[TenantConfig] = Field(default_factory=list)
    require_auth: bool = True

    @model_validator(mode="after")
    def _check_references(self) -> GatewayConfig:
        names = {p.name for p in self.providers}
        if len(names) != len(self.providers):
            raise ValueError("provider names must be unique")
        for route in self.routes:
            for target in route.targets:
                if target.provider not in names:
                    raise ValueError(
                        f"route {route.name!r} references unknown provider {target.provider!r}"
                    )
        if self.cache.embedder == "openai" and self.cache.embedding_provider not in names:
            raise ValueError("cache.embedding_provider must name an openai provider")
        if self.require_auth and not self.tenants:
            raise ValueError("require_auth is true but no tenants are configured")
        return self


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GATEWAY_", env_file=".env", extra="ignore")

    config_path: Path = Path("gateway.yaml")
    redis_url: str = "redis://localhost:6379/0"
    log_level: str = "INFO"


_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(text: str) -> str:
    """Expand ``${VAR}`` and ``${VAR:-default}``.

    Unlike ``os.path.expandvars`` an unset variable without a default is an error: silently
    leaving the literal ``${API_KEY}`` in place would turn it into a guessable credential.
    """

    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        value = os.environ.get(name)
        if value is not None:
            return value
        if default is not None:
            return default
        raise ValueError(f"environment variable {name} is referenced in config but not set")

    return _ENV_REF.sub(replace, text)


def load_config(path: Path) -> GatewayConfig:
    """Load YAML config, expanding ${ENV_VAR} references so secrets stay out of the file."""
    raw = expand_env(path.read_text(encoding="utf-8"))
    return GatewayConfig.model_validate(yaml.safe_load(raw))
