"""Compare serial and concurrent final-test suite execution."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt.evaluation.test_suites import SuiteSpec, run_test_suites


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite-latency-ms", type=float, default=900)
    args = parser.parse_args()
    specs = [
        SuiteSpec(name, f"# {name}\n", f"/tmp/{name}")
        for name in ("baseline", "best", "final")
    ]

    def runner(spec):
        time.sleep(args.suite_latency_ms / 1000)
        return [{"id": spec.name, "hard": 1, "soft": 1.0}]

    started = time.perf_counter()
    run_test_suites(specs, runner, workers=1)
    serial_s = time.perf_counter() - started

    started = time.perf_counter()
    run_test_suites(specs, runner, workers=3)
    parallel_s = time.perf_counter() - started

    print(
        json.dumps(
            {
                "suites": len(specs),
                "suite_latency_ms": args.suite_latency_ms,
                "serial_s": serial_s,
                "parallel_s": parallel_s,
                "speedup": serial_s / parallel_s,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
