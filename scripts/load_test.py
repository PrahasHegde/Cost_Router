"""Measure a running server under a realistic mix of repeated questions.

    python scripts/load_test.py [--url http://localhost:8000] [--requests 200]

Questions follow a Zipf distribution: a few are asked very often, most rarely,
which is what FAQ traffic tends to look like. Start the server with
RATE_LIMIT_PER_MINUTE=0, or most requests will be rejected.
"""

import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

QUESTIONS = Path(__file__).resolve().parent.parent / "data" / "eval" / "questions.json"


def percentile(values: list[float], p: int) -> float:
    ordered = sorted(values)
    return ordered[max(0, -(-len(ordered) * p // 100) - 1)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--api-key", default="")
    args = parser.parse_args()

    questions = [q["question"] for q in json.loads(QUESTIONS.read_text(encoding="utf-8"))]
    rng = random.Random(0)
    rng.shuffle(questions)
    weights = [1 / rank for rank in range(1, len(questions) + 1)]
    workload = rng.choices(questions, weights, k=args.requests)
    client = httpx.Client(
        base_url=args.url, timeout=300, headers={"X-API-Key": args.api_key}
    )

    def ask(question: str) -> tuple[str, float, float, float]:
        start = time.perf_counter()
        response = client.post("/v1/query", json={"query": question})
        elapsed = (time.perf_counter() - start) * 1000
        if response.status_code != 200:
            return f"HTTP {response.status_code}", elapsed, 0, 0
        body = response.json()
        return body["route"], elapsed, body["estimated_cost"], body["cost_saved"]

    start = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(ask, workload))
    duration = time.perf_counter() - start

    failed = [r[0] for r in results if r[0].startswith("HTTP")]
    results = [r for r in results if not r[0].startswith("HTTP")]
    if failed:
        print(f"{len(failed)} requests FAILED: {dict(Counter(failed))}")
    if not results:
        sys.exit(1)
    by_route = defaultdict(list)
    for route, elapsed, _, _ in results:
        by_route[route].append(elapsed)
    by_route["all"] = [r[1] for r in results]
    print(f"{args.requests} requests, {len(set(workload))} distinct, {args.workers} workers")
    print(f"{duration:.1f} s, {args.requests / duration:.1f} requests/s\n")
    print(f"{'route':<10}{'share':>7}{'p50 ms':>9}{'p95 ms':>9}")
    for route, values in sorted(by_route.items(), key=lambda item: -len(item[1])):
        print(
            f"{route:<10}{len(values) / len(results):>7.0%}"
            f"{statistics.median(values):>9.0f}{percentile(values, 95):>9.0f}"
        )
    cost, saved = sum(r[2] for r in results), sum(r[3] for r in results)
    if cost + saved:
        print(f"\ncost ${cost:.6f}, {saved / (cost + saved):.0%} less than large only")
