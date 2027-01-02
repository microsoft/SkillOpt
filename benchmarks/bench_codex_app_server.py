"""Measure Codex control-plane startup versus warm app-server operations.

This benchmark intentionally makes no model turns: it measures process startup
and ``thread/start`` only, not end-to-end rollout latency, accuracy, or tokens.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt.model.backend_config import get_codex_exec_config
from skillopt.model.codex_app_server import CodexAppServerWorker


def main() -> None:
    config = get_codex_exec_config()
    command = [
        str(config.get("path") or "codex"),
        "app-server",
        "--stdio",
    ]
    cwd = str(Path(__file__).resolve().parents[1])
    model = sys.argv[1] if len(sys.argv) > 1 else "gpt-5"

    started = time.perf_counter()
    worker = CodexAppServerWorker(command=command, cwd=cwd)
    try:
        first_thread = worker.start_thread(
            model=model,
            approval_policy=str(config.get("approval_policy") or "never"),
            sandbox=str(config.get("sandbox") or "read-only"),
        )
        cold_s = time.perf_counter() - started

        warm = []
        for _ in range(5):
            started = time.perf_counter()
            worker.start_thread(
                model=model,
                approval_policy=str(config.get("approval_policy") or "never"),
                sandbox=str(config.get("sandbox") or "read-only"),
            )
            warm.append(time.perf_counter() - started)
    finally:
        worker.close()

    print(
        json.dumps(
            {
                "first_thread": first_thread,
                "cold_startup_and_thread_s": cold_s,
                "warm_thread_s": warm,
                "warm_median_s": statistics.median(warm),
                "startup_amortization": cold_s / statistics.median(warm),
                "scope": "startup_and_thread_control_plane_only",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
