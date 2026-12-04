"""``evaluation.selection_epoch_end_only``: validate only on the last step of each epoch.

Drives ``ReflACTTrainer.train()`` for two epochs of three steps with the mock
adapter and stubbed optimizer from ``test_trainer_slow_update_score``.
"""
import pytest

import skillopt.engine.trainer as trainer_mod
from tests.test_trainer_slow_update_score import (
    _cfg,
    _make_adapter,
    _read_json,
    _read_text,
    _stub_optimizer,
)


def _run(tmp_path, monkeypatch, **overrides):
    _stub_optimizer(monkeypatch, slow_contents={})
    cfg = _cfg(
        tmp_path, num_epochs=2, train_size=3, use_slow_update=False,
        use_meta_skill=False, use_gate=False, selection_epoch_end_only=True,
    )
    cfg.update(overrides)
    calls: list[str] = []
    trainer_mod.ReflACTTrainer(cfg, _make_adapter(cfg["out_root"], calls)).train()
    return cfg["out_root"], calls


def test_selection_runs_only_at_epoch_end(tmp_path, monkeypatch):
    out_root, calls = _run(tmp_path, monkeypatch)
    assert calls == [
        "selection_eval_baseline",
        "steps/step_0001/rollout",
        "steps/step_0002/rollout",
        "steps/step_0003/rollout",
        "steps/step_0003/selection_eval",
        "steps/step_0004/rollout",
        "steps/step_0005/rollout",
        "steps/step_0006/rollout",
        "steps/step_0006/selection_eval",
    ]
    for step in range(1, 7):
        rec = _read_json(out_root, "steps", f"step_{step:04d}", "step_record.json")
        assert rec["action"] == "force_accept"
        if step % 3:
            assert rec["selection_skipped"] is True
            assert rec["selection_hard"] is None
        else:
            assert "selection_skipped" not in rec
            assert rec["selection_hard"] is not None
    # Every candidate is accepted, so the last skill carries all six edits.
    last = _read_text(out_root, "skills", "skill_v0006.md")
    assert all(f"- rule {n}" in last for n in range(1, 7))
    state = _read_json(out_root, "runtime_state.json")
    assert state["current_origin"] == "step_0006"


def test_switch_off_keeps_per_step_selection(tmp_path, monkeypatch):
    _, calls = _run(tmp_path, monkeypatch, selection_epoch_end_only=False)
    assert sum(c.endswith("/selection_eval") for c in calls) == 6


def test_switch_requires_gate_off(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="requires evaluation.use_gate=false"):
        _run(tmp_path, monkeypatch, use_gate=True)
