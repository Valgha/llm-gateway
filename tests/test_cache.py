import numpy as np

from gateway.cache import HashingEmbedder, SemanticCache, VectorStore
from gateway.config import CacheConfig
from gateway.schemas import ChatCompletionRequest, ChatCompletionResponse


def req(content: str, system: str = "Be concise.", **extra: object) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {
            "model": "m",
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            **extra,
        }
    )


def resp(text: str) -> ChatCompletionResponse:
    return ChatCompletionResponse.model_validate(
        {
            "id": "x",
            "created": 0,
            "model": "m",
            "choices": [{"message": {"role": "assistant", "content": text}}],
        }
    )


def cos(a: str, b: str) -> float:
    vectors = HashingEmbedder().embed_sync([a, b])
    return float(vectors[0] @ vectors[1])


def test_hashing_embedder_ranks_near_duplicates_above_different_questions() -> None:
    base = "What is the capital of France?"
    assert cos(base, "what is the capital of france") > 0.95
    assert cos(base, "Could you tell me what is the capital of France?") > 0.75
    assert cos(base, "What is the capital of Germany?") < cos(base, "what's the capital of France")
    assert cos(base, "How do I reverse a linked list in Python?") < 0.2


def test_vectors_are_unit_norm() -> None:
    vectors = HashingEmbedder().embed_sync(["hello world", "", "a"])
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms[[0, 2]], 1.0)
    assert norms[1] == 0.0


def test_store_ttl_and_lru_eviction() -> None:
    now = [0.0]
    store = VectorStore(max_entries=2, ttl_s=10, clock=lambda: now[0])
    vec = np.array([1.0, 0.0], dtype=np.float32)
    store.put("a", "ns", vec, {"v": "a"})
    store.put("b", "ns", vec, {"v": "b"})
    assert store.get("a") is not None  # touch "a" so "b" becomes least recently used
    store.put("c", "ns", vec, {"v": "c"})
    assert store.get("b") is None and len(store) == 2

    now[0] = 11
    assert store.get("a") is None
    assert store.search("ns", vec) is None


async def test_exact_then_semantic_hits() -> None:
    cache = SemanticCache(
        CacheConfig(similarity_threshold=0.8), HashingEmbedder(), VectorStore(100, 3600)
    )
    await cache.put(req("What is the capital of France?"), resp("Paris"))

    exact = await cache.lookup(req("What is the capital   of France?"))  # whitespace-normalised
    assert exact is not None and exact.kind == "exact"

    semantic = await cache.lookup(req("what is the capital of france"))
    assert semantic is not None and semantic.kind == "semantic"
    assert semantic.response.text() == "Paris"

    assert await cache.lookup(req("Explain gradient descent")) is None
    assert cache.stats == {"exact": 1, "semantic": 1, "miss": 1, "bypass": 0}


async def test_namespaces_isolate_system_prompts_and_params() -> None:
    cache = SemanticCache(CacheConfig(), HashingEmbedder(), VectorStore(100, 3600))
    await cache.put(req("Summarise this", system="You are a pirate."), resp("Arr"))
    assert await cache.lookup(req("Summarise this", system="You are a lawyer.")) is None
    assert (
        await cache.lookup(req("Summarise this", system="You are a pirate.", max_tokens=5)) is None
    )
    assert await cache.lookup(req("Summarise this", system="You are a pirate.")) is not None


def test_only_deterministic_requests_are_cacheable() -> None:
    cache = SemanticCache(CacheConfig(max_temperature=0.3), HashingEmbedder(), VectorStore(10, 60))
    assert cache.is_cacheable(req("hi"))
    hot = ChatCompletionRequest.model_validate(
        {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    )
    assert not cache.is_cacheable(hot)  # default temperature is 1.0
    assert not cache.is_cacheable(req("hi", n=3))
    assert not cache.is_cacheable(req("hi", tools=[{"type": "function"}]))
