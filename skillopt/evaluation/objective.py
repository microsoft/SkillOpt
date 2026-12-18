"""Weighted validation objectives for named per-attempt measurements."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from statistics import mean
from typing import Any

from .gate import compute_semantic_density


class ObjectiveError(ValueError):
    """Invalid objective configuration, rollout data or missing required measurement."""


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ObjectiveError(f"{label} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ObjectiveError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise ObjectiveError(f"{label} must be a finite number")
    return number


def _check_keys(value: Any, allowed: set[str], label: str) -> None:
    if not isinstance(value, Mapping):
        raise ObjectiveError(f"{label} must be a mapping")
    unknown = value.keys() - allowed
    if unknown:
        raise ObjectiveError(f"Unknown {label} keys: {', '.join(sorted(map(str, unknown)))}")


def parse_objective(spec: Mapping) -> dict:
    """Validate configuration and return a JSON-serializable metric specification."""
    _check_keys(spec, {"metrics", "missing"}, "objective")
    missing = spec.get("missing", "retain")
    if missing not in ("retain", "error"):
        raise ObjectiveError("objective.missing must be 'retain' or 'error'")
    metrics = spec.get("metrics")
    if not isinstance(metrics, Mapping) or not metrics:
        raise ObjectiveError("objective.metrics must be a nonempty mapping")

    result = {}
    for name, metric in metrics.items():
        if not isinstance(name, str) or not name or name.strip() != name:
            raise ObjectiveError(f"Invalid objective metric name {name!r}")
        label = f"objective.metrics.{name}"
        _check_keys(metric, {"min", "max", "weight", "direction", "unit"}, label)
        direction = metric.get("direction")
        if direction not in ("minimize", "maximize"):
            raise ObjectiveError(f"{label}.direction must be 'minimize' or 'maximize'")
        weight = _number(metric.get("weight"), f"{label}.weight")
        lower = _number(metric.get("min"), f"{label}.min")
        upper = _number(metric.get("max"), f"{label}.max")
        if weight <= 0 or lower >= upper:
            raise ObjectiveError(f"{label} requires positive weight and min < max")
        unit = metric.get("unit", "unitless")
        if not isinstance(unit, str) or not unit.strip():
            raise ObjectiveError(f"{label}.unit must be a nonempty string")
        result[name] = dict(min=lower, max=upper, direction=direction, weight=weight, unit=unit)
    return {"missing": missing, "metrics": result}


def configured_objective(cfg: Mapping) -> dict | None:
    """Resolve the named objective from SkillOpt's flattened config."""
    spec = cfg.get("objective")
    if str(cfg.get("gate_metric", "hard")).strip().lower() != "named":
        if spec is not None:
            raise ObjectiveError("evaluation.objective requires evaluation.gate_metric=named")
        return None
    if spec is None:
        raise ObjectiveError("evaluation.gate_metric=named requires evaluation.objective")
    return parse_objective(spec)


def _identifier(value: Any, field: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, str)) or not str(value).strip():
        raise ObjectiveError(f"Named objectives require a stable nonempty {field} on each row")
    return str(value)


def _group_rows(rows: Iterable[Mapping]) -> dict[str, list[Mapping]]:
    tasks = defaultdict(list)
    ids = set()
    repeats = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise ObjectiveError("Each rollout row must be a mapping")
        attempt = _identifier(row.get("id"), "id")
        task = _identifier(row.get("task_id", attempt), "task_id")
        if attempt in ids:
            raise ObjectiveError(f"Duplicate rollout id {attempt!r}")
        ids.add(attempt)
        if "repeat" in row:
            repeat = row["repeat"]
            if type(repeat) is not int or repeat < 1:
                raise ObjectiveError(f"Invalid repeat for rollout {attempt!r}")
            if (task, repeat) in repeats:
                raise ObjectiveError(f"Duplicate repeat {repeat} for task {task!r}")
            repeats.add((task, repeat))
        tasks[task].append(row)
    return tasks


def _utility(value: float, metric: dict) -> float:
    lower, upper = metric["min"], metric["max"]
    value = min(max(value, lower), upper)
    if not math.isfinite(upper - lower):
        # Scaling avoids overflow when the finite bounds span both float extremes.
        lower, upper, value = lower / 2, upper / 2, value / 2
    if metric["direction"] == "minimize":
        return (upper - value) / (upper - lower)
    return (value - lower) / (upper - lower)


def _measurement(row: Mapping, name: str) -> float | None:
    if name in ("hard", "soft"):
        value = row.get(name)
        if name == "hard" and isinstance(value, bool):
            return float(value)
    else:
        metrics = row.get("metrics", {})
        if not isinstance(metrics, Mapping):
            raise ObjectiveError(f"metrics must be a mapping on rollout {row['id']!r}")
        value = metrics.get(name, row.get(name))
    return None if value is None else _number(value, f"{name} on rollout {row['id']!r}")


def score_objective(rows: Iterable[Mapping], spec: Mapping) -> dict:
    """Clip and normalize each attempt, average repeats within task, then weight tasks equally.

    A component's means describe observed values only. The combined score
    requires a value for every configured metric on every attempt.
    """
    objective = parse_objective(spec)
    tasks = _group_rows(rows)
    panel = [[task, len(tasks[task])] for task in sorted(tasks)]
    n_rows = sum(len(attempts) for attempts in tasks.values())
    components = {}
    missing = []
    for name, metric in objective["metrics"].items():
        raw_means = []
        normalized_means = []
        observed = 0
        for attempts in tasks.values():
            values = [_measurement(row, name) for row in attempts]
            available = [value for value in values if value is not None]
            if available:
                observed += len(available)
                raw_means.append(mean(available))
                normalized_means.append(mean(_utility(value, metric) for value in available))
        if not n_rows or observed != n_rows:
            missing.append(name)
        components[name] = {
            **metric,
            "observed": observed,
            "coverage": observed / n_rows if n_rows else None,
            "raw_mean": mean(raw_means) if raw_means else None,
            "normalized_mean": mean(normalized_means) if normalized_means else None,
        }

    score = None
    if missing:
        if objective["missing"] == "error":
            raise ObjectiveError(f"Incomplete objective measurements for {', '.join(missing)}")
    else:
        # Relative weights are equivalent and their sum stays finite.
        scale = max(metric["weight"] for metric in components.values())
        weights = [metric["weight"] / scale for metric in components.values()]
        score = math.fsum(w * m["normalized_mean"] for w, m in zip(weights, components.values())) / math.fsum(weights)
    return dict(score=score, components=components, n_tasks=len(tasks), n_rows=n_rows, panel=panel)


def named_density_options(cfg: Mapping) -> dict:
    """Resolve the optional text-based gate bonus for scoring and resume checks."""
    if not cfg.get("use_semantic_density", False):
        return {}
    words = cfg.get("leading_words")
    if isinstance(words, str):
        words = [word.strip() for word in words.split(",") if word.strip()]
    if words is not None:
        if not isinstance(words, (list, tuple)) or not all(isinstance(word, str) for word in words):
            raise ObjectiveError("evaluation.leading_words must contain words")
        words = sorted({word.lower() for word in words})
    return {
        "use_semantic_density": True,
        "semantic_density_weight": _number(cfg.get("semantic_density_weight", 0.05), "semantic_density_weight"),
        "leading_words": words,
    }


def score_skill_objective(rows: Iterable[Mapping], spec: Mapping, *, skill_content: str, cfg: Mapping) -> dict:
    """Apply the configured selection policy to one skill and its measured rows."""
    result = score_objective(rows, spec)
    options = named_density_options(cfg)
    if options:
        bonus = options["semantic_density_weight"] * compute_semantic_density(skill_content, options["leading_words"])
        result["weighted_score"] = result["score"]
        result["semantic_density_bonus"] = bonus
        if result["score"] is not None:
            result["score"] += bonus
    return result
