"""Sequential validation helpers for early rejection of weak candidates."""
from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from skillopt.evaluation.gate import select_gate_score


@dataclass(frozen=True)
class SequentialValidationResult:
    results: list[dict]
    early_rejected: bool
    probe_size: int
    evaluated_items: int
    probe_hard: float
    probe_soft: float
    probe_upper_bound: float


def plan_sequential_validation(
    items: list[dict],
    *,
    seed: int,
    probe_fraction: float,
    min_probe_items: int,
) -> tuple[list[dict], list[dict]]:
    """Split a deterministic probe set from its complementary remainder."""
    ordered = list(items)
    random.Random(seed).shuffle(ordered)
    if not ordered:
        return [], []
    probe_size = max(
        1,
        math.ceil(len(ordered) * float(probe_fraction)),
        int(min_probe_items),
    )
    probe_size = min(probe_size, len(ordered))
    return ordered[:probe_size], ordered[probe_size:]


def hoeffding_radius(sample_size: int, confidence: float) -> float:
    """One-sided Hoeffding radius for a score bounded in [0, 1]."""
    if sample_size <= 0:
        return 1.0
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    alpha = 1.0 - confidence
    return math.sqrt(math.log(1.0 / alpha) / (2.0 * sample_size))


def run_sequential_validation(
    items: list[dict],
    *,
    seed: int,
    probe_fraction: float,
    min_probe_items: int,
    confidence: float,
    current_score: float,
    gate_metric: str,
    mixed_weight: float,
    score_results: Callable[[list[dict]], tuple[float, float]],
    evaluate_items: Callable[[list[dict], str], list[dict]],
    score_kwargs: dict[str, Any] | None = None,
) -> SequentialValidationResult:
    """Run a probe and stop when its upper bound cannot beat the current score."""
    if not 0.0 < float(probe_fraction) <= 1.0:
        raise ValueError("probe_fraction must be in (0, 1]")
    if int(min_probe_items) < 1:
        raise ValueError("min_probe_items must be positive")

    probe, remainder = plan_sequential_validation(
        items,
        seed=seed,
        probe_fraction=probe_fraction,
        min_probe_items=min_probe_items,
    )
    if not probe:
        return SequentialValidationResult(
            results=[],
            early_rejected=False,
            probe_size=0,
            evaluated_items=0,
            probe_hard=0.0,
            probe_soft=0.0,
            probe_upper_bound=1.0,
        )

    kwargs = score_kwargs or {}
    if not remainder:
        results = evaluate_items(probe, "full")
        hard, soft = score_results(results)
        upper = select_gate_score(
            hard,
            soft,
            gate_metric,
            mixed_weight,
            **kwargs,
        )
        return SequentialValidationResult(
            results=results,
            early_rejected=False,
            probe_size=len(probe),
            evaluated_items=len(results),
            probe_hard=hard,
            probe_soft=soft,
            probe_upper_bound=upper,
        )

    probe_results = evaluate_items(probe, "probe")
    probe_hard, probe_soft = score_results(probe_results)
    radius = hoeffding_radius(len(probe_results), confidence)
    upper = select_gate_score(
        probe_hard + radius,
        probe_soft + radius,
        gate_metric,
        mixed_weight,
        **kwargs,
    )
    if upper <= float(current_score):
        return SequentialValidationResult(
            results=probe_results,
            early_rejected=True,
            probe_size=len(probe),
            evaluated_items=len(probe_results),
            probe_hard=probe_hard,
            probe_soft=probe_soft,
            probe_upper_bound=upper,
        )

    remainder_results = evaluate_items(remainder, "remainder")
    results = probe_results + remainder_results
    return SequentialValidationResult(
        results=results,
        early_rejected=False,
        probe_size=len(probe),
        evaluated_items=len(results),
        probe_hard=probe_hard,
        probe_soft=probe_soft,
        probe_upper_bound=upper,
    )
