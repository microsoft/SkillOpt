"""Compare full validation with probabilistic early rejection."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt.evaluation.sequential_validation import run_sequential_validation


def _score(rows):
    hard = sum(row["hard"] for row in rows) / max(len(rows), 1)
    soft = sum(row["soft"] for row in rows) / max(len(rows), 1)
    return hard, soft


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=200)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--latency-ms", type=float, default=100)
    parser.add_argument("--probe-fraction", type=float, default=0.2)
    parser.add_argument("--min-probe-items", type=int, default=20)
    args = parser.parse_args()

    items = [{"id": str(index)} for index in range(args.items)]
    delay_s = args.latency_ms / 1000

    def evaluate(rows, _phase):
        waves = math.ceil(len(rows) / max(args.workers, 1))
        time.sleep(waves * delay_s)
        return [
            {"id": row["id"], "hard": 0, "soft": 0.0}
            for row in rows
        ]

    started = time.perf_counter()
    evaluate(items, "full")
    full_s = time.perf_counter() - started

    evaluated = []

    def evaluate_sequential(rows, phase):
        evaluated.append((phase, len(rows)))
        return evaluate(rows, phase)

    started = time.perf_counter()
    outcome = run_sequential_validation(
        items,
        seed=42,
        probe_fraction=args.probe_fraction,
        min_probe_items=args.min_probe_items,
        confidence=0.95,
        current_score=0.8,
        gate_metric="hard",
        mixed_weight=0.5,
        score_results=_score,
        evaluate_items=evaluate_sequential,
    )
    sequential_s = time.perf_counter() - started

    print(
        json.dumps(
            {
                "items": args.items,
                "workers": args.workers,
                "latency_ms": args.latency_ms,
                "full_s": full_s,
                "sequential_s": sequential_s,
                "speedup": full_s / sequential_s,
                "early_rejected": outcome.early_rejected,
                "evaluated_items": outcome.evaluated_items,
                "batches": evaluated,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
