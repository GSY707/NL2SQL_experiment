"""
Rate-limit probing script for all LLM providers.

For each provider, sends N concurrent requests with a minimal prompt and
reports: successes, rate-limit errors, average latency, and recommended
concurrency.

Usage:
    python -m test.test_rate_limits [--levels 1,3,5,8,10,15]
"""

import sys
import os
import time
import argparse
import concurrent.futures
from dataclasses import dataclass

# Ensure project root is on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.common.llm_client import UnifiedLLMClient

# ── Provider configs ──────────────────────────────────────────────────────────
# Each entry: (provider_name, model_name_for_test)
PROVIDERS = [
    ("DeepSeek",      "deepseek-chat"),
    ("LongCat",       "LongCat-Flash-Lite"),
    ("Gemini",        "gemini-2.0-flash-lite"),
    ("VectorEngine",  "gpt-4o-mini"),
]

MINIMAL_PROMPT = "Reply with only the word 'OK'."
DEFAULT_LEVELS = [1, 3, 5, 8, 10, 15]


@dataclass
class ProbeResult:
    concurrency: int
    successes: int
    rate_limited: int
    other_errors: int
    avg_latency_s: float
    error_messages: list


def _single_call(model_name: str) -> tuple[bool, float, str]:
    """Make one LLM call. Returns (success, latency_seconds, error_msg_or_empty)."""
    # Reset class-level disabled state so rate-limit errors are surfaced naturally
    UnifiedLLMClient._permanently_disabled_models = set()
    UnifiedLLMClient._temporarily_disabled_providers = {}
    UnifiedLLMClient._temporarily_disabled_models = {}

    client = UnifiedLLMClient(model_name=model_name)
    t0 = time.perf_counter()
    try:
        resp = client.generate(system_prompt="", user_prompt=MINIMAL_PROMPT, temperature=0.0)
        elapsed = time.perf_counter() - t0
        return (True, elapsed, "")
    except Exception as e:
        elapsed = time.perf_counter() - t0
        return (False, elapsed, str(e))


def _is_rate_limit_error(msg: str) -> bool:
    lower = msg.lower()
    keywords = ["rate limit", "too many requests", "429", "resource exhausted",
                "requests per", "资源耗尽", "rate_limit"]
    return any(k in lower for k in keywords)


def probe_provider(provider_name: str, model_name: str, concurrency: int) -> ProbeResult:
    """Send `concurrency` parallel requests and collect results."""
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_single_call, model_name) for _ in range(concurrency)]
        for f in concurrent.futures.as_completed(futures):
            results.append(f.result())

    successes = sum(1 for ok, _, _ in results if ok)
    rate_limited = sum(1 for ok, _, msg in results if not ok and _is_rate_limit_error(msg))
    other_errors = sum(1 for ok, _, msg in results if not ok and not _is_rate_limit_error(msg))
    latencies = [lat for ok, lat, _ in results if ok]
    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
    error_msgs = list(set(msg[:120] for ok, _, msg in results if not ok and msg))

    return ProbeResult(
        concurrency=concurrency,
        successes=successes,
        rate_limited=rate_limited,
        other_errors=other_errors,
        avg_latency_s=round(avg_lat, 2),
        error_messages=error_msgs,
    )


def run_all(levels: list[int]):
    separator = "=" * 72

    print(separator)
    print("  LLM Provider Rate-Limit Probe")
    print(f"  Concurrency levels to test: {levels}")
    print(separator)

    summary = {}

    for provider_name, model_name in PROVIDERS:
        print(f"\n{'─' * 72}")
        print(f"  Provider: {provider_name}  |  Model: {model_name}")
        print(f"{'─' * 72}")
        print(f"  {'Conc':>5}  {'OK':>4}  {'Rate-Lim':>9}  {'Err':>4}  {'Avg Lat(s)':>11}")
        print(f"  {'─'*5}  {'─'*4}  {'─'*9}  {'─'*4}  {'─'*11}")

        best_concurrency = 0
        hit_limit = False

        for level in levels:
            if hit_limit:
                # Skip higher levels once we've hit rate limits
                break

            # Small pause between levels to avoid cross-level interference
            time.sleep(2)

            result = probe_provider(provider_name, model_name, level)
            tag = ""
            if result.rate_limited > 0:
                tag = "  ← RATE LIMITED"
                hit_limit = True
            elif result.other_errors > 0:
                tag = "  ← ERRORS"
                # Don't break; other errors might be transient

            print(f"  {result.concurrency:>5}  {result.successes:>4}  "
                  f"{result.rate_limited:>9}  {result.other_errors:>4}  "
                  f"{result.avg_latency_s:>11.2f}{tag}")

            if result.error_messages:
                for msg in result.error_messages[:2]:
                    print(f"        └─ {msg}")

            if result.rate_limited == 0 and result.other_errors == 0:
                best_concurrency = level

        recommended = best_concurrency if best_concurrency > 0 else 1
        summary[provider_name] = recommended
        print(f"\n  ✓ Recommended max concurrency for {provider_name}: {recommended}")

    # Final summary
    print(f"\n{separator}")
    print("  SUMMARY — Recommended Per-Provider Concurrency")
    print(separator)
    for prov, conc in summary.items():
        print(f"    {prov:<15}  →  {conc}")
    print(separator)

    # Compare with current setting
    print(f"\n  Current project setting: PROVIDER_MAX_CONCURRENCY = 3")
    min_safe = min(summary.values()) if summary else 1
    print(f"  Minimum safe concurrency across all providers: {min_safe}")
    if min_safe > 3:
        print(f"  → You can safely increase PROVIDER_MAX_CONCURRENCY to {min_safe}")
    elif min_safe < 3:
        print(f"  → Consider reducing PROVIDER_MAX_CONCURRENCY to {min_safe}")
    else:
        print(f"  → Current setting of 3 looks appropriate")


def main():
    parser = argparse.ArgumentParser(description="Probe LLM provider rate limits")
    parser.add_argument("--levels", type=str, default=None,
                        help="Comma-separated concurrency levels (default: 1,3,5,8,10,15)")
    args = parser.parse_args()

    if args.levels:
        levels = [int(x.strip()) for x in args.levels.split(",")]
    else:
        levels = DEFAULT_LEVELS

    run_all(levels)


if __name__ == "__main__":
    main()
