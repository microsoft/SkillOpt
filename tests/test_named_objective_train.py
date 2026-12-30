"""Run named-objective selection through the training console entry point, offline."""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from scripts import train
from skillopt.envs.base import EnvAdapter
from tests.test_trainer_slow_update_score import _stub_optimizer


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path / "run"
    seed = tmp_path / "skill.md"
    seed.write_text("# Skill\n", encoding="utf-8")
    config = {
        "_base_": str(Path(train.__file__).resolve().parents[1] / "configs/_base_/default.yaml"),
        "env": {"name": "priced", "skill_init": str(seed), "out_root": str(root)},
        "train": {"num_epochs": 1, "train_size": 1, "batch_size": 1},
        "optimizer": {"use_slow_update": False, "use_meta_skill": False},
        "evaluation": {
            "sel_env_num": 2, "test_env_num": 2, "eval_test": False, "gate_metric": "named",
            "objective": {"metrics": {
                "hard": {"unit": "fraction", "direction": "maximize", "min": 0, "max": 1, "weight": 0.8},
                "cost_usd": {"unit": "USD", "direction": "minimize", "min": 0, "max": 1, "weight": 0.2},
            }},
        },
    }
    costs = {"seed": [0.5, 0.5, 0.5], "rule 1": [0.8, 0.8, 0], "rule 2": [0.3] * 3, "budget note": [0.1] * 3}
    calls = []

    class PricedAdapter(EnvAdapter):
        def build_train_env(self, batch_size, seed, **kwargs):
            return [{"id": "A-1", "split": "train"}]

        def build_eval_env(self, env_num, split, seed, **kwargs):
            return [{"id": "A-1", "split": split}]

        def get_task_types(self):
            return ["coding"]

        def reflect(self, results, skill_content, out_dir, **kwargs):
            return [{"patch": {"edits": [{"op": "append", "content": "x"}]}, "source_type": "success",
                     "appendix_notes": ["budget note"]}]

        def rollout(self, env_manager, skill_content, out_dir, **kwargs):
            marker = next((s for s in ("budget note", "rule 2", "rule 1") if s in skill_content), "seed")
            calls.append((env_manager[0]["split"], marker, Path(out_dir).name))
            rows = []
            prices = [0.75] * 3 if env_manager[0]["split"] == "valid_unseen" else costs[marker]
            for (task, repeat), cost in zip([("A", 1), ("A", 2), ("B", 1)], prices):
                rows.append({"id": f"{task}-{repeat}", "task_id": task, "repeat": repeat, "task_type": "coding",
                             "hard": 1, "soft": 1.0, "metrics": {"cost_usd": cost}})
            return rows

    monkeypatch.setitem(train._ENV_REGISTRY, "priced", PricedAdapter)
    _stub_optimizer(monkeypatch, slow_contents={"epoch_02": "budget note"})

    def run():
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["skillopt-train", "--config", str(path)])
        train.main()

    # Trainer setup exports per-role backend settings for its child processes.
    with patch.dict(os.environ):
        yield root, config, costs, calls, run


def test_cheaper_candidate_selected_at_equal_quality_and_resume(trial):
    root, config, _, calls, run = trial
    run()
    rec, = _json(root / "history.json")
    assert rec["action"] == "accept_new_best"
    # Per-task cost improves from 0.50 to 0.40; pooling all attempts would
    # instead increase mean cost from 0.50 to 0.53 and reject the edit.
    assert rec["candidate_gate_score"] == pytest.approx(0.92)
    assert rec["selection_hard"] == 1
    assert rec["selection_objective"]["n_tasks"] == 2
    assert rec["selection_objective"]["n_rows"] == 3
    price = rec["selection_objective"]["components"]["cost_usd"]
    assert price["unit"] == "USD"
    assert price["weight"] == 0.2
    assert price["raw_mean"] == pytest.approx(0.4)
    assert price["normalized_mean"] == pytest.approx(0.6)
    summary = _json(root / "summary.json")
    assert summary["baseline_selection_objective"]["score"] == pytest.approx(0.9)
    assert summary["best_selection_objective"] == rec["selection_objective"]
    assert "rule 1" in (root / "best_skill.md").read_text()
    calls.clear()
    run()
    assert not calls
    assert _json(root / "history.json") == [rec]

    saved_config = (root / "config.json").read_bytes()
    config["evaluation"]["objective"]["metrics"]["cost_usd"]["weight"] = 0.4
    with pytest.raises(ValueError, match=r"(?i)objective"):
        run()
    assert not calls
    assert _json(root / "history.json") == [rec]
    assert (root / "config.json").read_bytes() == saved_config


@pytest.mark.parametrize("missing_from", ["seed", "rule 1"])
@pytest.mark.parametrize("use_gate", [True, False])
def test_unknown_price_retains_incumbent(trial, missing_from, use_gate, capsys):
    root, config, costs, _, run = trial
    config["evaluation"]["use_gate"] = use_gate
    costs[missing_from][0] = None
    run()
    assert ("unscorable baseline" in capsys.readouterr().out) == (missing_from == "seed")
    assert (root / "best_skill.md").read_text() == "# Skill\n"
    rec, = _json(root / "history.json")
    assert rec["action"] == "reject"
    assert rec["gate_reason"] == ("unscorable_incumbent" if missing_from == "seed" else "unscorable_candidate")
    report = rec["selection_objective"] if missing_from == "rule 1" else _json(root / "summary.json")["baseline_selection_objective"]
    assert report["score"] is None
    assert report["components"]["cost_usd"]["coverage"] == pytest.approx(2 / 3)
    assert "rule 1" not in Path(_json(root / "runtime_state.json")["current_skill_path"]).read_text()


def test_strict_missing_price_stops_run(trial):
    root, config, costs, _, run = trial
    config["evaluation"]["objective"]["missing"] = "error"
    costs["rule 1"][0] = None
    with pytest.raises(ValueError, match="cost_usd"):
        run()
    assert _json(root / "runtime_state.json")["last_completed_step"] == 0


@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("missing", [True, False])
def test_epoch_update_and_final_promotion_use_named_objective(trial, gated, missing):
    root, config, costs, _, run = trial
    config["train"]["num_epochs"] = 2
    config["optimizer"].update(use_slow_update=True, slow_update_gate_with_selection=gated)
    config["evaluation"]["eval_test"] = True
    if missing:
        costs["budget note"][0] = None
    run()
    best = (root / "best_skill.md").read_text()
    slow = _json(root / "slow_update/epoch_02/slow_result.json")
    summary = _json(root / "summary.json")
    for arm in ("baseline", "best", "final"):
        assert summary[f"{arm}_test_objective"]["score"] == pytest.approx(0.85)
    assert summary["best_selection_objective"]["score"] == pytest.approx(0.94 if missing else 0.98)
    if missing:
        assert "budget note" not in best
        assert "rule 2" in best
        assert slow["action"] not in {"accept", "accept_new_best", "force_accept"}
    else:
        # Ungated slow edits can become best only at final selection validation.
        assert "budget note" in best
        assert slow["action"] == ("accept_new_best" if gated else "force_accept")


def test_candidate_must_cover_same_validation_tasks_and_repeats(trial):
    root, _, costs, _, run = trial
    costs["rule 1"] = [0.0, 0.0]  # Both rows belong to A; B is absent.
    with pytest.raises(ValueError, match=r"(?i)panel|task|repeat"):
        run()
    assert _json(root / "runtime_state.json")["last_completed_step"] == 0


@pytest.mark.parametrize("gate_appendix", [True, False])
def test_named_selection_measures_skill_aware_notes(trial, gate_appendix):
    root, config, _, calls, run = trial
    config["optimizer"].update(use_skill_aware_reflection=True, skill_aware_gate_appendix=gate_appendix)
    run()
    rec, = _json(root / "history.json")
    assert rec["candidate_gate_score"] == pytest.approx(0.98 if gate_appendix else 0.92)
    assert rec["current_score"] == pytest.approx(0.98)
    assert "budget note" in (root / "skills/skill_v0001.md").read_text()
    measured = [(marker, directory) for split, marker, directory in calls if split == "valid_seen"]
    expected = [("seed", "selection_eval_baseline"), ("seed", "selection_eval_appendix")]
    if gate_appendix:
        expected.append(("budget note", "selection_eval"))
    else:
        expected.extend([("rule 1", "selection_eval"), ("budget note", "selection_eval_appendix")])
    assert measured == expected


def test_expensive_gated_notes_reject_the_whole_edit(trial):
    root, config, costs, _, run = trial
    config["optimizer"].update(use_skill_aware_reflection=True, skill_aware_gate_appendix=True)
    costs["budget note"] = [0.9] * 3
    run()
    rec, = _json(root / "history.json")
    assert rec["action"] == "reject"
    assert rec["candidate_gate_score"] == pytest.approx(0.82)
    assert rec["current_score"] == pytest.approx(0.9)
    current = (root / "skills/skill_v0001.md").read_text()
    assert "budget note" not in current
    assert "rule 1" not in current
