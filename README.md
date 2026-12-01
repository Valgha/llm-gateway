# LLM Gateway

[![CI](https://github.com/Valgha/llm-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Valgha/llm-gateway/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11+-blue)
![mypy](https://img.shields.io/badge/mypy-strict-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

**Live demo:** [llm-gateway-vvfv.onrender.com/docs](https://llm-gateway-vvfv.onrender.com/docs) (mock upstreams, use `Bearer demo-key`; free tier, so the first request after idle takes ~30-60 s to wake up)

An **OpenAI-compatible gateway** that sits between your applications and LLM providers and makes
them cheaper, safer and more reliable to run in production:

- **Two-tier response cache**: exact match, then embedding similarity, partitioned by model and system prompt.
  On a realistic FAQ workload it served **82% of requests from cache with zero wrong answers**, cutting
  upstream calls from 1,500 to 267 and p50 latency from 655 ms to 67 ms ([benchmark](bench/RESULTS.md)).
- **Multi-provider routing with fallback**: retries with full-jitter backoff, per-provider **circuit breakers**,
  and streaming fallback up to the first token.
- **Per-tenant rate limiting** on *both* requests/min and tokens/min, atomic across replicas via a Redis Lua script,
  with post-hoc reconciliation against the real token usage.
- **Cost accounting**: spend and spend-avoided per route, exported as Prometheus metrics, with a Grafana dashboard.

Point any OpenAI SDK at it: no client changes beyond `base_url`.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="demo-key")
reply = client.chat.completions.create(
    model="demo-model",  # a route alias; the gateway picks the upstream
    temperature=0,
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)
```

## Architecture

```mermaid
flowchart LR
    C[Client / OpenAI SDK] -->|/v1/chat/completions| A[Auth<br/>tenant API keys]
    A --> RL[Rate limiter<br/>req/min + tokens/min]
    RL -->|429 + Retry-After| C
    RL --> CA{Cache}
    CA -->|exact hit| C
    CA -->|semantic hit ≥ threshold| C
    CA -->|miss| R[Router]
    R --> B1[[Breaker: provider A]] --> P1[OpenAI]
    R -. fallback .-> B2[[Breaker: provider B]] --> P2[Anthropic]
    P1 & P2 --> ACC[Usage + cost accounting<br/>token reconciliation]
    ACC --> FILL[Cache fill] --> C
    RL & CA & R & ACC -.-> M[(Prometheus /metrics)]
    RL <-.-> RD[(Redis<br/>Lua token buckets)]
```

| Request stage | What happens | Code |
|---|---|---|
| Auth | Bearer key → tenant (constant-time comparison) | [`service.py`](src/gateway/service.py) |
| Admission | Two token buckets (requests, tokens) checked and debited **atomically**; a rejected request consumes neither | [`ratelimit.py`](src/gateway/ratelimit.py) |
| Cache | SHA-256 exact lookup → embedding cosine search within a namespace of *(model alias, system prompt, sampling params)* | [`cache/`](src/gateway/cache) |
| Routing | Ordered fallback chain per alias; retry with backoff; skip providers whose breaker is open | [`router.py`](src/gateway/router.py) |
| Accounting | Real usage reconciles the token bucket (a tenant can't game it with a small `max_tokens`); cost metrics | [`service.py`](src/gateway/service.py) |

## Benchmark: precision matters more than hit rate

A semantic cache that returns the answer for "capital of **Germany**" when asked about **France** is worse
than no cache. The [benchmark](bench/run_benchmark.py) replays 1,500 Zipf-distributed requests over 70
questions, many of them deliberate near-misses, and records both hit rate *and* wrong answers served:

| Threshold | Hit rate | Wrong answers served | Upstream calls | p50 latency |
|---|---|---|---|---|
| no cache | 0% | 0 | 1500 | 655 ms |
| 0.80 | 93.4% | **259** (18.5% of hits) | 99 | 63 ms |
| 0.90 | 87.3% | **80** (6.1% of hits) | 190 | 66 ms |
| **0.95** | **82.2%** | **0** | **267** | **67 ms** |
| 1.00 | 79.9% | 0 | 301 | 69 ms |

So the default is 0.95. The sweep is cheap to rerun (`uv run python bench/run_benchmark.py`) and
should be rerun whenever the embedder or traffic mix changes. Full table: [bench/RESULTS.md](bench/RESULTS.md).

## Quick start

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Valgha/llm-gateway)
deploys the zero-cost demo (mock upstreams, no API keys) on Render's free tier; open `/docs` and use `Bearer demo-key`.

```bash
# Local (Python 3.11+, uv)
uv sync
GATEWAY_CONFIG_PATH=gateway.demo.yaml uv run uvicorn gateway.main:app_from_env --factory --port 8080

# Full stack: gateway + Redis + Prometheus + Grafana (dashboard at :3000)
docker compose up --build
```

`gateway.demo.yaml` uses two **mock upstreams** (the primary fails 30% of the time), so fallback,
circuit breaking and caching are all visible with no API key. For real providers, start from
[`gateway.example.yaml`](gateway.example.yaml).

```bash
curl -s localhost:8080/v1/chat/completions -H 'Authorization: Bearer demo-key' \
  -H 'Content-Type: application/json' -i \
  -d '{"model":"demo-model","temperature":0,"messages":[{"role":"user","content":"hello"}]}'
# x-gateway-cache: miss | hit-exact | hit-semantic | bypass
# x-gateway-provider: primary | secondary
# x-gateway-similarity, x-ratelimit-remaining-requests, x-ratelimit-remaining-tokens
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible, streaming (`"stream": true`) and non-streaming |
| `GET /v1/models` | Route aliases |
| `GET /metrics` | Prometheus metrics |
| `GET /healthz`, `GET /readyz` | Liveness; readiness fails when every circuit is open |
| `GET /admin/stats`, `DELETE /admin/cache` | Cache and breaker state (admin keys only) |

Send `x-gateway-cache: bypass` to skip the cache for a single request.

## Design decisions

- **Only deterministic requests are cached.** `temperature > max_temperature`, `n > 1` and tool calls bypass the cache:
  callers asking for sampling expect different answers.
- **Namespaces, not filters.** The system prompt and sampling parameters are hashed into the cache namespace, so a
  lookup physically cannot return an answer generated under a different system prompt.
- **Brute-force vector search.** One BLAS matmul over ≤100k float32 vectors takes milliseconds and is exact. An ANN
  index (HNSW/FAISS) is the next step past that scale, not before.
- **Two embedders.** The built-in hashing embedder (signed feature hashing of words, bigrams and char n-grams) needs
  no network call and catches near-duplicates. `embedder: openai` adds dense embeddings for true paraphrases at one
  embedding call per lookup.
- **Fallback for streams stops at the first token.** Once bytes reach the client the provider can't change, so
  mid-stream failures are reported in-band as an SSE `error` event.
- **Non-retryable errors don't trip breakers.** A 401 from one provider moves to the next target immediately; only
  429/5xx/network errors count towards opening the circuit.
- **Missing secrets fail fast.** `${VAR}` references in config must resolve; an unset variable never silently becomes
  the literal string `"${VAR}"` (which would be a guessable API key).

## Development

```bash
uv sync
uv run pytest            # 35 tests: cache, rate limiter (memory + Redis/Lua), breaker, router, API, streaming
uv run ruff check . && uv run mypy src   # mypy --strict
```

CI runs lint, strict type-checking, tests, a benchmark smoke run, a Docker build and a container smoke test.

## Roadmap

- Redis-backed shared cache (RediSearch vector index) for multi-replica deployments
- Per-tenant budgets (USD/day) on top of token limits
- OpenTelemetry traces across gateway → provider spans

## License

MIT
