"""Per-model cost accounting."""

from __future__ import annotations

from gateway.config import ModelPrice
from gateway.schemas import Usage


class PriceBook:
    def __init__(self, prices: dict[str, ModelPrice]) -> None:
        self._prices = prices

    def cost_usd(self, model: str, usage: Usage) -> float:
        price = self._prices.get(model)
        if price is None:
            return 0.0
        return (usage.prompt_tokens * price.input + usage.completion_tokens * price.output) / 1e6
