"""``evaluation.smoke_gate_size``: a cheap per-step guard on a fixed val subset.

Drives ``ReflACTTrainer.train()`` for two epochs of three steps with the stubbed
optimizer from ``test_trainer_slow_update_score`` and a mock adapter whose
selection set has six tasks. Evals under a "bad" step fail on every task.
"""
import os
from unittest import mock

import pytest

import skillopt.engine.trainer as trainer_mod
from skillopt.envs.base import EnvAdapter
from tests.test_trainer_slow_update_score import (
    _cfg,
    _read_json,
    _read_text,
    _stub_optimizer,
)

_VAL = [{"id": f"v{i}"} for i in range(6)]


def _make_adapter(out_root, calls, bad_steps, partial_steps=()):
    adapter = mock.create_autospec(EnvAdapter, instance=True)
    adapter.requires_ray.return_value = False
    adapter.get_dataloader.return_value = None
    adapter.build_train_env.return_value = [{"id": "t0"}]
    adapter.build_eval_env.side_effect = lambda **k: [dict(x) for x in _VAL]
    adapter.reflect.return_value = [
        {"patch": {"edits": [{"op": "append", "content": "x"}]},
         "source_type": "failure"},
    ]

    def rollout(env, skill, out_dir, **kwargs):
        rel = os.path.relpath(out_dir, out_root).replace(os.sep, "/")
        calls.append((rel, sorted(item["id"] for item in env)))
        step = rel.split("/")[1] if rel.startswith("steps/") else ""
        is_eval = not rel.endswith("/rollout")
        out = []
        for k, item in enumerate(env):
            if is_eval and step in bad_steps:
                hard = 0.0
            elif is_eval and step in partial_steps:
                hard = 0.0 if k == 0 else 1.0
            else:
                hard = 1.0
            out.append({"id": item["id"], "hard": hard, "soft": hard})
        return out

    adapter.rollout.side_effect = rollout
    return adapter


def _run(tmp_path, monkeypatch, bad_steps=(), partial_steps=(), **overrides):
    _stub_optimizer(monkeypatch, slow_contents={})
    cfg = _cfg(
        tmp_path, num_epochs=2, train_size=3, use_slow_update=False,
        use_meta_skill=False, use_gate=False, selection_epoch_end_only=True,
        sel_env_num=0, smoke_gate_size=3, smoke_gate_max_drop=0.1,
    )
    cfg.update(overrides)
    calls: list = []
    adapter = _make_adapter(cfg["out_root"], calls, set(bad_steps), set(partial_steps))
    trainer_mod.ReflACTTrainer(cfg, adapter).train()
    return cfg["out_root"], calls


def test_smoke_reject_keeps_current_skill(tmp_path, monkeypatch):
    out_root, calls = _run(tmp_path, monkeypatch, bad_steps={"step_0002"})
    names = [c[0] for c in calls]
    assert names == [
        "selection_eval_baseline",
        "steps/step_0001/rollout", "steps/step_0001/smoke_eval",
        "steps/step_0002/rollout", "steps/step_0002/smoke_eval",
        "steps/step_0003/rollout", "steps/step_0003/smoke_eval",
        "steps/step_0003/selection_eval",
        "steps/step_0004/rollout", "steps/step_0004/smoke_eval",
        "steps/step_0005/rollout", "steps/step_0005/smoke_eval",
        "steps/step_0006/rollout", "steps/step_0006/smoke_eval",
        "steps/step_0006/selection_eval",
    ]
    smoke_sets = {tuple(ids) for name, ids in calls if name.endswith("smoke_eval")}
    assert len(smoke_sets) == 1  # the same fixed subset every step
    (smoke_ids,) = smoke_sets
    assert len(smoke_ids) == 3 and set(smoke_ids) <= {x["id"] for x in _VAL}
    assert dict(calls)["selection_eval_baseline"] == sorted(x["id"] for x in _VAL)

    step2 = _read_json(out_root, "steps", "step_0002", "step_record.json")
    assert step2["action"] == "smoke_reject"
    assert (step2["smoke_hard"], step2["smoke_ref_before"], step2["smoke_ref"]) == (0.0, 1.0, 1.0)
    assert _read_text(out_root, "skills", "skill_v0002.md") == _read_text(
        out_root, "skills", "skill_v0001.md")
    for step in (1, 3, 4, 5, 6):
        rec = _read_json(out_root, "steps", f"step_{step:04d}", "step_record.json")
        assert rec["action"] == "force_accept" and rec["smoke_hard"] == 1.0
    # One of six candidates was dropped, so the last skill carries five rules.
    last = _read_text(out_root, "skills", "skill_v0006.md")
    assert "- rule 5" in last and "- rule 6" not in last
    summary = _read_json(out_root, "summary.json")
    assert (summary["total_accepts"], summary["total_rejects"]) == (5, 1)


def test_smoke_reject_on_epoch_end_skips_full_selection(tmp_path, monkeypatch):
    out_root, calls = _run(tmp_path, monkeypatch, bad_steps={"step_0003"})
    names = [c[0] for c in calls]
    assert "steps/step_0003/selection_eval" not in names
    assert "steps/step_0006/selection_eval" in names
    step3 = _read_json(out_root, "steps", "step_0003", "step_record.json")
    assert step3["action"] == "smoke_reject" and step3["selection_hard"] is None


def test_drop_within_tolerance_passes(tmp_path, monkeypatch):
    # One of three smoke tasks fails at step 2: a drop of 1/3.
    out_root, _ = _run(tmp_path, monkeypatch, partial_steps={"step_0002"},
                       smoke_gate_max_drop=0.34)
    step2 = _read_json(out_root, "steps", "step_0002", "step_record.json")
    assert step2["action"] == "force_accept"
    assert step2["smoke_ref"] == pytest.approx(2 / 3)
    (tmp_path / "strict").mkdir()
    out_root2, _ = _run(tmp_path / "strict", monkeypatch, partial_steps={"step_0002"},
                        smoke_gate_max_drop=0.3)
    assert _read_json(out_root2, "steps", "step_0002", "step_record.json")["action"] == "smoke_reject"


def test_smoke_gate_requires_gate_off(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="smoke_gate_size>0 requires evaluation.use_gate=false"):
        _run(tmp_path, monkeypatch, use_gate=True, selection_epoch_end_only=False)
