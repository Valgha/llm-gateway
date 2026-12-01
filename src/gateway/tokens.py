"""Cheap token estimation used for rate limiting before the upstream reports real usage."""

from __future__ import annotations

from gateway.schemas import ChatCompletionRequest

# ~4 characters per token is the usual rule of thumb for English with BPE tokenizers.
_CHARS_PER_TOKEN = 4
_PER_MESSAGE_OVERHEAD = 4


def estimate_text_tokens(text: str) -> int:
    return max(1, (len(text) + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN) if text else 0


def estimate_prompt_tokens(req: ChatCompletionRequest) -> int:
    return sum(estimate_text_tokens(m.text()) + _PER_MESSAGE_OVERHEAD for m in req.messages)
