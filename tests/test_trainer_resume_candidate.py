"""A resumed run scores its candidate on that candidate's own selection rows.

The optimizer is asked again on resume, so the candidate can differ from the
one an interrupted run was evaluating. These tests drive
``ReflACTTrainer.train()`` with stubbed optimizer calls and a rollout that
saves and resumes rows through ``resume_batch``, like the benchmark runners.
"""
import json
import os
from unittest import mock

import pytest

import skillopt.engine.trainer as trainer_mod
from skillopt.envs.base import EnvAdapter
from skillopt.envs.task_output import resume_batch

_ITEMS = [{"id": f"v{i}"} for i in range(4)]
_SAVED_ROWS = 3


class _Interrupted(BaseException):
    """Stands in for a killed process."""


def _run(tmp_path, monkeypatch, candidate, *, interrupt_dir=None, slow=None, slow_gate=False, note=None):
    """Run or resume training; return ``{rollout dir: ids answered in this run}``.

    ``candidate=None`` proposes no edit. ``note`` adds an appendix note that is
    not gated, so a named objective scores the annotated skill on its own.
    """
    out_root = str(tmp_path / "run")
    answered = {}

    def rollout(env, skill, out_dir, **kwargs):
        rel = os.path.relpath(out_dir, out_root).replace(os.sep, "/")
        path = os.path.join(out_dir, "results.jsonl")
        os.makedirs(out_dir, exist_ok=True)
        rows, pending = resume_batch(env, path)
        for item in pending:
            if rel == interrupt_dir and len(rows) == _SAVED_ROWS:
                raise _Interrupted
            # S_0 solves half of the items, GOOD all of them and BAD none.
            hard = int("GOOD" in skill or ("BAD" not in skill and item["id"] in ("v0", "v1")))
            row = {"id": item["id"], "hard": hard, "soft": float(hard)}
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            rows.append(row)
            answered.setdefault(rel, []).append(item["id"])
        return rows

    adapter = mock.create_autospec(EnvAdapter, instance=True)
    adapter.requires_ray.return_value = False
    adapter.get_dataloader.return_value = None
    adapter.build_train_env.return_value = [{"id": "t0"}]
    adapter.build_eval_env.return_value = _ITEMS
    patch = {"edits": [{"op": "append", "content": candidate}] if candidate else []}
    adapter.reflect.return_value = [{"patch": patch, "source_type": "failure", "appendix_notes": [note] if note else []}]
    adapter.rollout.side_effect = rollout
    monkeypatch.setattr(trainer_mod, "merge_patches", lambda *a, **k: patch)
    monkeypatch.setattr(trainer_mod, "run_slow_update", lambda *a, **k: {"slow_update_content": slow})

    skill_init = tmp_path / "skill_init.md"
    skill_init.write_text("# Skill\n", encoding="utf-8")
    cfg = {
        "out_root": out_root, "skill_init": str(skill_init),
        "optimizer_backend": "openai_chat", "target_backend": "openai_chat",
        "num_epochs": 2 if slow else 1, "train_size": 1, "batch_size": 1, "accumulation": 1,
        "merge_batch_size": 2, "edit_budget": 2, "seed": 42, "sel_env_num": 4, "analyst_workers": 1,
        "eval_test": False, "use_slow_update": bool(slow), "slow_update_samples": 1,
        "slow_update_gate_with_selection": slow_gate,
    }
    if note:
        hard = {"unit": "fraction", "direction": "maximize", "min": 0, "max": 1, "weight": 1.0}
        cfg.update(
            gate_metric="named", objective={"metrics": {"hard": hard}},
            use_skill_aware_reflection=True, skill_aware_gate_appendix=False,
        )
    try:
        trainer_mod.ReflACTTrainer(cfg, adapter).train()
    except _Interrupted:
        assert interrupt_dir
    else:
        assert not interrupt_dir
    return answered


@pytest.mark.parametrize(
    ("interrupted", "resumed", "score", "action"),
    [("GOOD", "BAD", 0.0, "reject"), ("BAD", "GOOD", 1.0, "accept_new_best")],
)
def test_resumed_step_does_not_score_another_candidates_rows(
    tmp_path, monkeypatch, interrupted, resumed, score, action,
):
    eval_dir = "steps/step_0001/selection_eval"
    _run(tmp_path, monkeypatch, interrupted, interrupt_dir=eval_dir)
    answered = _run(tmp_path, monkeypatch, resumed)

    record = json.loads((tmp_path / "run/steps/step_0001/step_record.json").read_text(encoding="utf-8"))
    assert (record["selection_hard"], record["action"]) == (score, action)
    assert answered[eval_dir] == ["v0", "v1", "v2", "v3"]
    best = (tmp_path / "run/best_skill.md").read_text(encoding="utf-8")
    assert (resumed in best) == (action == "accept_new_best")


def test_resumed_step_keeps_rows_of_the_same_candidate(tmp_path, monkeypatch):
    eval_dir = "steps/step_0001/selection_eval"
    _run(tmp_path, monkeypatch, "GOOD", interrupt_dir=eval_dir)
    answered = _run(tmp_path, monkeypatch, "GOOD")

    assert answered[eval_dir] == ["v3"]
    record = json.loads((tmp_path / "run/steps/step_0001/step_record.json").read_text(encoding="utf-8"))
    assert record["selection_hard"] == 1.0


@pytest.mark.parametrize(("slow_gate", "name"), [(False, "selection_eval_injected"), (True, "selection_eval")])
def test_resumed_slow_update_does_not_score_another_candidates_rows(tmp_path, monkeypatch, slow_gate, name):
    eval_dir = f"slow_update/epoch_02/{name}"
    _run(tmp_path, monkeypatch, "neutral", slow="GOOD", slow_gate=slow_gate, interrupt_dir=eval_dir)
    answered = _run(tmp_path, monkeypatch, "neutral", slow="BAD", slow_gate=slow_gate)

    result = json.loads((tmp_path / "run/slow_update/epoch_02/slow_result.json").read_text(encoding="utf-8"))
    assert result["selection_hard"] == 0.0
    assert answered[eval_dir] == ["v0", "v1", "v2", "v3"]


@pytest.mark.parametrize("candidate", ["neutral", None], ids=["after_gate", "no_patches"])
def test_resumed_step_does_not_score_another_notes_rows(tmp_path, monkeypatch, candidate):
    eval_dir = "steps/step_0001/selection_eval_appendix"
    _run(tmp_path, monkeypatch, candidate, note="GOOD", interrupt_dir=eval_dir)
    answered = _run(tmp_path, monkeypatch, candidate, note="BAD")

    record = json.loads((tmp_path / "run/steps/step_0001/step_record.json").read_text(encoding="utf-8"))
    assert record["current_score"] == 0.0
    assert answered[eval_dir] == ["v0", "v1", "v2", "v3"]


# Both BAD candidates are rejected, so the annotated skill stays the same.
@pytest.mark.parametrize(("interrupted", "resumed"), [("neutral", "neutral"), ("BAD", "BAD again")])
def test_resumed_step_keeps_rows_of_the_same_notes(tmp_path, monkeypatch, interrupted, resumed):
    eval_dir = "steps/step_0001/selection_eval_appendix"
    _run(tmp_path, monkeypatch, interrupted, note="GOOD", interrupt_dir=eval_dir)
    answered = _run(tmp_path, monkeypatch, resumed, note="GOOD")

    assert answered[eval_dir] == ["v3"]


def test_resumed_step_keeps_rows_of_the_same_candidate_with_crlf(tmp_path, monkeypatch):
    eval_dir = "steps/step_0001/selection_eval"
    _run(tmp_path, monkeypatch, "GOOD\r\nline", interrupt_dir=eval_dir)
    answered = _run(tmp_path, monkeypatch, "GOOD\r\nline")

    assert answered[eval_dir] == ["v3"]
