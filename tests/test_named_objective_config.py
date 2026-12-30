"""YAML inheritance and CLI overrides for a structured selection objective."""
from pathlib import Path

import pytest

from skillopt.config import flatten_config, load_config
from skillopt.evaluation.objective import configured_objective


@pytest.mark.parametrize("flat_base", [True, False])
@pytest.mark.parametrize("flat_child", [True, False])
def test_inherited_weights_and_dotted_override(tmp_path: Path, flat_base: bool, flat_child: bool):
    from textwrap import indent

    metrics = (
        "objective:\n  metrics:\n"
        "    hard: {min: 0, max: 1, weight: 1, direction: maximize}\n"
        "    soft: {min: 0, max: 1, weight: 4, direction: maximize}\n"
    )
    base = "gate_metric: named\n" + metrics
    child = "objective:\n  metrics:\n    soft: {weight: 2}\n"
    (tmp_path / "base.yaml").write_text(base if flat_base else "evaluation:\n" + indent(base, "  "))
    p = tmp_path / "child.yaml"
    p.write_text("_base_: base.yaml\n" + (child if flat_child else "evaluation:\n" + indent(child, "  ")))
    cfg = flatten_config(load_config(str(p), ["evaluation.objective.metrics.hard.max=2"]))
    spec = configured_objective(cfg)
    assert spec["metrics"]["soft"]["weight"] == 2
    assert spec["metrics"]["soft"]["direction"] == "maximize"
    assert spec["metrics"]["hard"]["max"] == 2


def test_builtin_example_loads():
    config = Path(__file__).resolve().parents[1] / "configs/spreadsheetbench/named-objective.yaml"
    cfg = flatten_config(load_config(str(config)))
    assert cfg["env"] == "spreadsheetbench"
    assert list(configured_objective(cfg)["metrics"]) == ["hard", "soft", "n_turns"]


def test_child_can_drop_an_inherited_metric(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "gate_metric: named\nobjective:\n  metrics:\n"
        "    hard: {min: 0, max: 1, weight: 1, direction: maximize}\n"
        "    soft: {min: 0, max: 1, weight: 4, direction: maximize}\n"
    )
    child = tmp_path / "child.yaml"
    child.write_text("_base_: base.yaml\nevaluation:\n  objective:\n    metrics:\n      soft: null\n")
    spec = configured_objective(flatten_config(load_config(str(child))))
    assert list(spec["metrics"]) == ["hard"]
