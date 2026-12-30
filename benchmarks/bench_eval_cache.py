"""Measure cold and warm cost of repeated evaluation rollouts."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt.evaluation.rollout_cache import RolloutCache


def _loader(delay_s: float, rows: int):
    calls = 0
    results = [
        {
            "id": str(index),
            "hard": index % 2,
            "soft": 0.25 + (index % 4) * 0.25,
            "response": "x" * 128,
        }
        for index in range(rows)
    ]

    def load():
        nonlocal calls
        calls += 1
        time.sleep(delay_s)
        return [dict(row) for row in results]

    return load, lambda: calls


def _measure(cache: RolloutCache, key: str, loader) -> float:
    started = time.perf_counter()
    cache.run(key, loader)
    return time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=200)
    parser.add_argument("--simulated-latency-ms", type=float, default=250)
    args = parser.parse_args()
    delay_s = args.simulated_latency_ms / 1000

    with tempfile.TemporaryDirectory(prefix="skillopt-cache-bench-") as root:
        uncached, uncached_calls = _loader(delay_s, args.rows)
        no_cache = RolloutCache(str(Path(root) / "disabled"), enabled=False)
        uncached_times = [_measure(no_cache, "same-key", uncached) for _ in range(2)]

        cached, cached_calls = _loader(delay_s, args.rows)
        cache = RolloutCache(str(Path(root) / "enabled"))
        cold_s = _measure(cache, "same-key", cached)
        warm_s = _measure(cache, "same-key", cached)

    result = {
        "rows": args.rows,
        "simulated_latency_ms": args.simulated_latency_ms,
        "uncached_load_s": uncached_times,
        "uncached_loader_calls": uncached_calls(),
        "cached_cold_load_s": cold_s,
        "cached_warm_load_s": warm_s,
        "cached_loader_calls": cached_calls(),
        "repeat_speedup": sum(uncached_times) / (cold_s + warm_s),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
