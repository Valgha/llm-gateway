from __future__ import annotations

from gateway.config import ProviderConfig
from gateway.providers.anthropic import AnthropicProvider
from gateway.providers.base import Provider, ProviderError
from gateway.providers.mock import MockProvider
from gateway.providers.openai import OpenAIProvider

__all__ = ["AnthropicProvider", "MockProvider", "OpenAIProvider", "Provider", "ProviderError"]


def build_provider(cfg: ProviderConfig) -> Provider:
    if cfg.kind == "openai":
        return OpenAIProvider(cfg)
    if cfg.kind == "anthropic":
        return AnthropicProvider(cfg)
    return MockProvider(cfg)
