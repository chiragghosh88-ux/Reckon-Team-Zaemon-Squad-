"""Time concurrent loopback HTTP requests. No mocks, direct engine calls or shared sessions."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
import math
import secrets
import statistics
import time
from urllib.parse import urlsplit

import httpx

CALCULATOR = (
    "3 hotel nights and 4 meal days in Bengaluru, what is my total?",
    "2 hotel nights and 3 meal days in Tier 2, what is my total?",
    "Who approves ₹12,000?",
    "Who approves ₹25,000?",
)
RAG = (
    "What is the ergonomic home-desk setup cap?",
    "What is our monthly broadband reimbursement limit?",
    "What is the annual learning budget?",
    "What is the commute pass limit?",
    "Does the ₹2,000 wellness fitness allowance carry forward?",
)
DISTINCT = tuple(
    query for n in range(1, 21) for query in (
        f"Hotel cap for {n} nights in Delhi?",
        f"Who approves a ₹{n * 1500:,} claim?",
        f"Can I claim ₹{n * 500:,} for my ergonomic home desk?",
        f"Are ₹{n * 2000:,} certification fees eligible for refund?",
        f"Does a ₹{n * 200:,} commute pass require a single bill?",
    )
)
PROFILES = {"rag": RAG, "calculator": CALCULATOR, "retrieval": RAG + CALCULATOR,
            "retrieval-unique": DISTINCT, "mixed": RAG + CALCULATOR}


def percentiles(values):
    """Nearest rank percentiles for successful requests only."""
    ordered = sorted(values)
    return {"count": len(ordered), **{
        f"p{p}": round(ordered[math.ceil(len(ordered) * p / 100) - 1], 3) if ordered else None
        for p in (50, 95, 99)
    }}


def summarize(results, wall_ms, profile, mode):
    valid = [(latency, data) for status, latency, data in results if status == "200"]
    rows = [data for _, data in valid]
    events = Counter()
    for _, _, data in results:
        events.update(data.get("provider_events", {}))
    errors = len(results) - len(valid)
    summary = {
        "profile": profile, "mode": mode if not profile.startswith("retrieval") else None,
        "unique_queries": min(len(results), len(PROFILES[profile])),
        "concurrency": len(results), "completed": len(rows), "errors": errors,
        "error_pct": round(errors * 100 / len(results), 3),
        "statuses": dict(Counter(status for status, _, _ in results)),
        "wall_ms": round(wall_ms, 3),
        "http_ms": percentiles(t for t, _ in valid),
        "retrieval_ms": percentiles(r["retrieval_ms"] for r in rows if r.get("retrieval_ms") is not None),
        "provider_events": dict(events),
    }
    if profile.startswith("retrieval"):
        summary["index"] = sorted(set(r["index"] for r in rows))
    elif rows:
        summary["models"] = dict(Counter(r["model_used"] for r in rows))
        summary["cache_hits"] = sum(r["cache_hit"] for r in rows)
        summary["avg_rate_card_inr"] = round(statistics.mean(r["total_turn_cost_inr"] for r in rows), 8)
        summary["avg_tokens"] = {
            key: statistics.mean(r["tokens"][key] for r in rows)
            for key in ("prompt", "completion", "embed")
        }
        summary["avg_llm_tokens"] = summary["avg_tokens"]["prompt"] + summary["avg_tokens"]["completion"]
        summary["avg_tokens"]["estimated_embed"] = summary["avg_tokens"].pop("embed")
        summary["fallback_turns"] = sum(r["fallback_triggered"] for r in rows)
    return summary


async def run_load_test(url, concurrency=100, profile="rag", mode="optimized", timeout=90.0):
    if concurrency < 1 or urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Use a loopback URL and positive concurrency.")
    queries = PROFILES[profile]
    if profile == "retrieval-unique" and concurrency > len(queries):
        raise ValueError("The distinct query set contains 100 questions.")
    retrieval = profile.startswith("retrieval")
    endpoint = "/profile/retrieval" if retrieval else "/api/chat"
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=url, limits=limits, timeout=timeout, trust_env=False) as client:
        ready = asyncio.Event()

        async def send(i):
            sid = secrets.token_hex(16)
            request = client.build_request(
                "POST", endpoint, headers={"X-Session-ID": sid, "X-Session-Token": secrets.token_hex(32)},
                json={"query": queries[i % len(queries)], "session_id": sid, "mode": mode},
            )
            await ready.wait()
            try:
                response = await client.send(request)
                latency = (time.perf_counter() - start) * 1000
                if response.status_code != 200:
                    try:
                        detail = response.json().get("detail")
                    except ValueError:
                        detail = None
                    return str(response.status_code), latency, detail if isinstance(detail, dict) else {}
                data = response.json()
                ok = (data.get("hit_count", 0) > 0 if retrieval else
                      data.get("session_id") == sid and data.get("mode") == mode and data.get("answer"))
                return "200" if ok else "invalid", latency, data
            except (httpx.HTTPError, ValueError) as exc:
                return type(exc).__name__, None, {}

        tasks = [asyncio.create_task(send(i)) for i in range(concurrency)]
        await asyncio.sleep(0)  # All request bodies and credentials are ready before the clock starts.
        start = time.perf_counter()
        ready.set()
        results = await asyncio.gather(*tasks)
        wall_ms = (time.perf_counter() - start) * 1000
    return summarize(results, wall_ms, profile, mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, default=100)
    parser.add_argument("--profile", choices=PROFILES, default="rag")
    parser.add_argument("--mode", choices=["optimized", "baseline"], default="optimized")
    parser.add_argument("--timeout", type=float, default=90)
    result = asyncio.run(run_load_test(**vars(parser.parse_args())))
    print(json.dumps(result, indent=2))
    raise SystemExit(int(result["errors"] > 0))
