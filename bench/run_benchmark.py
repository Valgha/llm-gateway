"""Replay a synthetic chat workload through the gateway and measure what caching buys.

The workload mimics a support/FAQ assistant: a fixed pool of distinct questions with Zipf-skewed
popularity, each asked in several surface forms (exact repeats, casing/punctuation changes,
polite filler, light rewording). Crucially it also contains *near-miss* questions that share
most words but need a different answer ("capital of France" vs "capital of Germany"), so we
can measure the cache's precision, not just its hit rate.

Everything runs in-process against the mock upstream, so the results are reproducible and free.
Absolute latencies reflect the mock's configured latency; the ratios are the interesting part.

    uv run python bench/run_benchmark.py            # writes bench/RESULTS.md
"""

from __future__ import annotations

import argparse
import asyncio
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from gateway.config import GatewayConfig
from gateway.main import create_app

SUBJECTS = [
    "France",
    "Germany",
    "Japan",
    "Brazil",
    "Canada",
    "India",
    "Kenya",
    "Spain",
    "Italy",
    "Mexico",
    "Egypt",
    "Norway",
]
TEMPLATES = [
    "What is the capital of {s}?",
    "What currency is used in {s}?",
    "What is the official language of {s}?",
    "What is the population of {s}?",
    "Which continent is {s} in?",
]
TECH = [
    "How do I reverse a linked list in Python?",
    "Explain the difference between a process and a thread.",
    "How does consistent hashing work?",
    "What is the time complexity of quicksort?",
    "How do I configure a retry policy with exponential backoff?",
    "What is a bloom filter used for?",
    "How do I reset my account password?",
    "How can I export my invoices as CSV?",
    "Why was my card payment declined?",
    "How do I cancel my subscription?",
]


def surface_variants(question: str) -> list[str]:
    core = question.rstrip("?.")
    lowered = core[0].lower() + core[1:]
    return [
        question,
        question.lower(),
        core,
        f"{question}  ",
        f"Hi, {lowered}?",
        f"Can you tell me: {lowered}?",
        f"{question} Thanks!",
        f"Quick question - {lowered}",
    ]


@dataclass
class Workload:
    requests: list[tuple[int, str]]  # (base question id, text sent)
    n_bases: int


def build_workload(n_requests: int, seed: int) -> Workload:
    rng = random.Random(seed)
    bases = [t.format(s=s) for t in TEMPLATES for s in SUBJECTS] + TECH
    rng.shuffle(bases)
    # Zipf-like popularity: a few questions dominate, with a long tail.
    weights = [1 / (rank + 1) ** 1.1 for rank in range(len(bases))]
    requests = []
    for _ in range(n_requests):
        base_id = rng.choices(range(len(bases)), weights)[0]
        requests.append((base_id, rng.choice(surface_variants(bases[base_id]))))
    return Workload(requests, len(bases))


def config(threshold: float | None, latency_ms: float) -> GatewayConfig:
    return GatewayConfig.model_validate(
        {
            "providers": [{"name": "upstream", "kind": "mock", "latency_ms": latency_ms}],
            "routes": [{"name": "assistant", "targets": [{"provider": "upstream", "model": "m"}]}],
            # Priced like gpt-4o-mini so "cost saved" is in realistic units.
            "pricing": {"m": {"input": 0.15, "output": 0.60}},
            "cache": {
                "enabled": threshold is not None,
                "similarity_threshold": threshold if threshold is not None else 1.0,
            },
            "rate_limit": {"enabled": False},
            "require_auth": False,
        }
    )


@dataclass
class RunResult:
    label: str
    latencies: list[float] = field(default_factory=list)
    exact: int = 0
    semantic: int = 0
    wrong: int = 0
    upstream_calls: int = 0
    cost_usd: float = 0.0
    wall_s: float = 0.0

    @property
    def n(self) -> int:
        return len(self.latencies)

    def pct(self, p: float) -> float:
        ordered = sorted(self.latencies)
        return ordered[min(len(ordered) - 1, int(p * len(ordered)))] * 1000


async def run(
    label: str, threshold: float | None, work: Workload, latency_ms: float, concurrency: int
) -> RunResult:
    app = create_app(config(threshold, latency_ms))
    service = app.state.service
    result = RunResult(label)
    answer_owner: dict[str, int] = {}  # answer text -> base question that produced it
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://bench", timeout=60
    ) as client:

        async def one(base_id: int, text: str) -> None:
            body = {
                "model": "assistant",
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": "You are a helpful support assistant."},
                    {"role": "user", "content": text},
                ],
            }
            async with sem:
                started = time.perf_counter()
                r = await client.post("/v1/chat/completions", json=body)
                result.latencies.append(time.perf_counter() - started)
            r.raise_for_status()
            answer = r.json()["choices"][0]["message"]["content"]
            status = r.headers["x-gateway-cache"]
            if status.startswith("hit"):
                if status == "hit-exact":
                    result.exact += 1
                else:
                    result.semantic += 1
                if answer_owner.get(answer, base_id) != base_id:
                    result.wrong += 1
            else:
                answer_owner.setdefault(answer, base_id)

        started = time.perf_counter()
        # Sequential "waves" keep request order meaningful (later repeats can hit earlier fills)
        # while still exercising concurrency within a wave.
        for i in range(0, len(work.requests), concurrency):
            await asyncio.gather(*(one(b, t) for b, t in work.requests[i : i + concurrency]))
        result.wall_s = time.perf_counter() - started

    registry = service.metrics.registry
    result.upstream_calls = sum(p.calls for p in service.router._providers.values())
    result.cost_usd = (
        registry.get_sample_value("gateway_cost_usd_total", {"route": "assistant"}) or 0.0
    )
    return result


def render(results: list[RunResult], work: Workload, latency_ms: float) -> str:
    baseline = results[0]
    lines = [
        "# Benchmark results",
        "",
        f"Synthetic FAQ workload: **{work_n(work)} requests** over "
        f"**{work.n_bases} distinct questions** "
        "(Zipf popularity, 8 surface variants each, many near-miss pairs such as "
        '"capital of France" vs "capital of Germany"). Mock upstream latency '
        f"{latency_ms:.0f} ms ±25%. Embedder: built-in hashing embedder (no API calls). "
        "Generated by `bench/run_benchmark.py`; rerun to reproduce.",
        "",
        "| Config | Hit rate | Exact / semantic | Wrong answers served | Upstream calls | "
        "p50 latency | p95 latency | Upstream cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        hits = r.exact + r.semantic
        lines.append(
            f"| {r.label} | {hits / r.n:.1%} | {r.exact} / {r.semantic} | "
            f"{r.wrong} ({(r.wrong / hits if hits else 0):.1%} of hits) | {r.upstream_calls} | "
            f"{r.pct(0.5):.0f} ms | {r.pct(0.95):.0f} ms | "
            f"${r.cost_usd / r.n * 1000:.4f} / 1k req ({savings(r, baseline)}) |"
        )
    best = choose(results[1:])
    lines += [
        "",
        f"**Recommended threshold for the hashing embedder: {best.label.split()[-1]}** - the "
        "highest hit rate with zero wrong answers served in this workload.",
        "",
        "Notes",
        "",
        "- *Wrong answers served* counts cache hits whose answer was generated for a different "
        "question. That is the real cost of an aggressive threshold, so it is reported next "
        "to the hit rate.",
        "- The lexical hashing embedder only matches rewordings that share words. Paraphrases with "
        "different vocabulary need `embedder: openai` (dense embeddings), at the cost of one "
        "embedding call per cache lookup.",
        "- Upstream cost is the gateway's own `gateway_cost_usd_total` metric with "
        "gpt-4o-mini-like prices; the percentage is the reduction versus no cache.",
        "- Exact hits include requests whose text differs only by whitespace; semantic hits at "
        "1.0 are variants that differ only in casing/punctuation, which the embedder ignores.",
    ]
    return "\n".join(lines) + "\n"


def savings(r: RunResult, baseline: RunResult) -> str:
    if r is baseline or not baseline.cost_usd:
        return "baseline"
    return f"-{1 - r.cost_usd / baseline.cost_usd:.0%}"


def work_n(work: Workload) -> int:
    return len(work.requests)


def choose(results: list[RunResult]) -> RunResult:
    safe = [r for r in results if r.wrong == 0] or results
    return max(safe, key=lambda r: r.exact + r.semantic)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=1500)
    parser.add_argument("--latency-ms", type=float, default=600)
    parser.add_argument("--concurrency", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("RESULTS.md"))
    args = parser.parse_args()

    work = build_workload(args.requests, args.seed)
    plans: list[tuple[str, float | None]] = [("no cache", None)] + [
        (f"cache @ {t}", t) for t in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0)
    ]
    results = []
    for label, threshold in plans:
        result = await run(label, threshold, work, args.latency_ms, args.concurrency)
        hits = result.exact + result.semantic
        print(
            f"{label:>14}: hit {hits / result.n:6.1%}  wrong {result.wrong:3d}  "
            f"upstream {result.upstream_calls:4d}  p50 {result.pct(0.5):6.0f}ms  "
            f"p95 {result.pct(0.95):6.0f}ms  wall {result.wall_s:5.1f}s"
        )
        results.append(result)
    args.out.write_text(render(results, work, args.latency_ms), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
