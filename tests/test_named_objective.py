"""Named gate projections over public measurements from ordinary rollout rows."""
from __future__ import annotations

import json
import sys

import pytest

from skillopt.evaluation.objective import (
    ObjectiveError,
    configured_objective,
    parse_objective,
    score_objective,
    score_skill_objective,
)


def spec(missing: str = "retain") -> dict:
    return {
        "missing": missing,
        "metrics": {
            "hard": {"weight": 8, "min": 0, "max": 1, "direction": "maximize", "unit": "fraction"},
            "usd": {"weight": 2, "min": 0, "max": 10, "direction": "minimize", "unit": "USD"},
        },
    }


def test_normalize_each_attempt_then_weight_tasks_equally():
    rows = [
        {"id": "a1", "task_id": "a", "repeat": 1, "hard": True, "metrics": {"usd": 20}},
        {"id": "a2", "task_id": "a", "repeat": 2, "hard": False, "metrics": {"usd": 0}},
        {"id": "b", "hard": True, "metrics": {"usd": 5}},
    ]
    report = score_objective(rows, spec())
    assert report == score_objective(reversed(rows), parse_objective(spec()))
    assert (report["n_rows"], report["n_tasks"], report["panel"]) == (3, 2, [["a", 2], ["b", 1]])
    assert report["components"]["hard"]["normalized_mean"] == 0.75
    assert report["components"]["usd"] == {
        "weight": 2, "unit": "USD", "min": 0, "max": 10, "direction": "minimize",
        "raw_mean": 7.5, "normalized_mean": 0.5, "observed": 3, "coverage": 1,
    }
    assert report["score"] == pytest.approx(0.7)
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_missing_cost_is_unscorable_but_zero_has_full_credit():
    rows = [{"id": "a", "hard": 1, "usd": 0}, {"id": "b", "hard": 0, "usd": 10, "metrics": {"usd": None}}]
    report = score_objective(rows, spec())
    assert report["score"] is None
    assert report["components"]["usd"]["raw_mean"] == 0
    assert report["components"]["usd"]["coverage"] == 0.5
    assert report["components"]["hard"]["coverage"] == 1
    assert score_objective(rows[:1], spec())["score"] == 1
    with pytest.raises(ObjectiveError, match="usd"):
        score_objective(rows, spec("error"))


def test_native_fields_and_nested_custom_metrics():
    rows = [{"id": 42, "hard": True, "usd": 10, "metrics": {"hard": 0, "usd": 0}}]
    report = score_objective(rows, spec())
    assert report["score"] == 1
    assert report["panel"] == [["42", 1]]
    del rows[0]["metrics"]
    assert score_objective(rows, spec())["score"] == pytest.approx(0.8)
    del rows[0]["usd"]
    assert score_objective(rows, spec())["score"] is None


def test_empty_rollout_retains_incumbent_or_raises():
    report = score_objective([], spec())
    assert report["n_rows"] == report["n_tasks"] == 0
    assert report["score"] is None and report["panel"] == []
    assert report["components"]["hard"]["coverage"] is None
    assert report["components"]["hard"]["normalized_mean"] is None
    with pytest.raises(ObjectiveError, match="Incomplete"):
        score_objective([], spec("error"))


@pytest.mark.parametrize("value", [True, "0", float("inf"), float("nan"), 10**400])
def test_invalid_numbers_are_errors_under_retain_policy(value):
    with pytest.raises(ObjectiveError, match="usd"):
        score_objective([{"id": "a", "usd": value}], spec())


@pytest.mark.parametrize("rows", [
    [{"id": "a"}, {"id": "a"}],
    [{"id": "a1", "task_id": "a", "repeat": 1}, {"id": "a2", "task_id": "a", "repeat": 1}],
    [{"id": "a", "task_id": ""}], [{"id": "a", "repeat": True}], [{"hard": 1}], [{"id": "a", "metrics": 2}],
])
def test_invalid_rollout_structure_fails(rows):
    with pytest.raises(ObjectiveError):
        score_objective(rows, spec())


@pytest.mark.parametrize(("field", "bad"), [
    ("weight", 0), ("weight", -1), ("weight", True), ("weight", float("inf")), ("min", 5),
    ("max", 0), ("unit", ""), ("direction", "min"), ("weigth", 1),
])
def test_invalid_component_config(field, bad):
    objective = spec()
    objective["metrics"]["hard"][field] = bad
    with pytest.raises(ObjectiveError):
        parse_objective(objective)


def test_config_modes_and_defaults():
    assert configured_objective({}) is None
    assert configured_objective({"gate_metric": "mixed", "objective": None}) is None
    objective = spec()
    del objective["missing"]
    del objective["metrics"]["usd"]["unit"]
    expected = parse_objective(objective)
    assert expected["missing"] == "retain"
    assert expected["metrics"]["usd"]["unit"] == "unitless"
    assert configured_objective({"gate_metric": "named", "objective": objective}) == expected
    for cfg in ({"gate_metric": "named"}, {"objective": objective}):
        with pytest.raises(ObjectiveError):
            configured_objective(cfg)


@pytest.mark.parametrize("bad", [
    {"metris": {}}, {"metrics": {}}, {"metrics": {1: {}}}, {"metrics": {"": {}}},
    {"metrics": {"price": {}}}, {"metrics": {"price": None}}, {"missing": "zero", "metrics": {}},
])
def test_invalid_objective_structure(bad):
    with pytest.raises(ObjectiveError):
        parse_objective(bad)


def test_extreme_finite_weights_ranges_and_raw_means_do_not_overflow():
    largest = sys.float_info.max
    metrics = {"a": dict(weight=largest, min=-largest, max=largest, direction="maximize"),
               "b": dict(weight=largest, min=-largest, max=largest, direction="minimize")}
    rows = [{"id": str(i), "task_id": "a", "metrics": {"a": largest, "b": largest}} for i in range(3)]
    result = score_objective(rows, {"metrics": metrics})
    assert result["components"]["a"]["raw_mean"] == largest
    assert result["score"] == 0.5


def test_configured_text_bonus_is_separate_and_requires_a_scorable_objective():
    cfg = {"gate_metric": "named", "objective": {"metrics": {
        "hard": {"min": 0, "max": 1, "weight": 1, "direction": "maximize"},
    }}, "use_semantic_density": True, "leading_words": "must, always", "semantic_density_weight": 0.1}
    spec = configured_objective(cfg)
    for raw, expected in [(0, 0.05), (None, None)]:
        report = score_skill_objective([{"id": "1", "hard": raw}], spec, skill_content="Must act", cfg=cfg)
        assert report["weighted_score"] == raw
        assert report["semantic_density_bonus"] == 0.05
        assert report["score"] == expected
