import math

from skillopt.evaluation.sequential_validation import (
    plan_sequential_validation,
    run_sequential_validation,
)


def _score(rows):
    hard = sum(float(row["hard"]) for row in rows) / max(len(rows), 1)
    soft = sum(float(row["soft"]) for row in rows) / max(len(rows), 1)
    return hard, soft


def test_plan_sequential_validation_is_deterministic_and_complete():
    items = [{"id": str(index)} for index in range(100)]

    first_probe, first_tail = plan_sequential_validation(
        items,
        seed=42,
        probe_fraction=0.2,
        min_probe_items=10,
    )
    second_probe, second_tail = plan_sequential_validation(
        items,
        seed=42,
        probe_fraction=0.2,
        min_probe_items=10,
    )

    assert first_probe == second_probe
    assert first_tail == second_tail
    assert len(first_probe) == 20
    assert {row["id"] for row in first_probe + first_tail} == {
        row["id"] for row in items
    }


def test_sequential_validation_skips_remainder_when_upper_bound_cannot_beat_current():
    items = [{"id": str(index)} for index in range(100)]
    calls = []

    def evaluate(batch, phase):
        calls.append((phase, len(batch)))
        return [{"id": row["id"], "hard": 0, "soft": 0.0} for row in batch]

    outcome = run_sequential_validation(
        items,
        seed=42,
        probe_fraction=0.2,
        min_probe_items=20,
        confidence=0.95,
        current_score=0.75,
        gate_metric="hard",
        mixed_weight=0.5,
        score_results=_score,
        evaluate_items=evaluate,
    )

    assert outcome.early_rejected
    assert calls == [("probe", 20)]
    assert outcome.evaluated_items == 20
    assert outcome.probe_upper_bound < 0.75


def test_sequential_validation_runs_remainder_when_probe_is_promising():
    items = [{"id": str(index)} for index in range(100)]
    calls = []

    def evaluate(batch, phase):
        calls.append((phase, len(batch)))
        return [{"id": row["id"], "hard": 1, "soft": 1.0} for row in batch]

    outcome = run_sequential_validation(
        items,
        seed=42,
        probe_fraction=0.2,
        min_probe_items=20,
        confidence=0.95,
        current_score=0.5,
        gate_metric="hard",
        mixed_weight=0.5,
        score_results=_score,
        evaluate_items=evaluate,
    )

    assert not outcome.early_rejected
    assert calls == [("probe", 20), ("remainder", 80)]
    assert outcome.evaluated_items == 100
    assert len(outcome.results) == 100
    assert outcome.probe_upper_bound >= 0.5


def test_sequential_validation_uses_full_set_when_probe_would_cover_it_all():
    items = [{"id": str(index)} for index in range(5)]
    calls = []

    def evaluate(batch, phase):
        calls.append((phase, len(batch)))
        return [{"id": row["id"], "hard": 1, "soft": 1.0} for row in batch]

    outcome = run_sequential_validation(
        items,
        seed=42,
        probe_fraction=0.2,
        min_probe_items=20,
        confidence=0.95,
        current_score=0.5,
        gate_metric="hard",
        mixed_weight=0.5,
        score_results=_score,
        evaluate_items=evaluate,
    )

    assert calls == [("full", 5)]
    assert not outcome.early_rejected
    assert math.isclose(outcome.probe_upper_bound, 1.0)
