"""The WebUI Results tab must read the run folders the trainer writes.

scan_outputs expected outputs/<benchmark>/<run>/config.yaml and a "score" key,
which nothing writes. For a real run it listed the run's skills/ and steps/
folders as experiments and never showed a score or step count.
"""

from __future__ import annotations

import json
import os
import sys
import types
import unittest.mock as mock

import pytest

import skillopt.engine.trainer as trainer_mod
from skillopt.envs.base import EnvAdapter


@pytest.fixture
def webui(monkeypatch, tmp_path):
    fake_gradio = types.ModuleType("gradio")
    fake_gradio.themes = types.SimpleNamespace(Soft=lambda **kw: mock.MagicMock())
    monkeypatch.setitem(sys.modules, "gradio", fake_gradio)
    import skillopt_webui.app as app

    monkeypatch.setattr(app, "PROJECT_ROOT", tmp_path)
    return app


def _write(run_dir, **files) -> None:
    run_dir.mkdir(parents=True)
    for name, data in files.items():
        (run_dir / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


def _train(out_root, tmp_path, monkeypatch) -> None:
    """One real trainer run on a mock env, with no model setup or calls."""
    for name in ("configure_azure_openai", "configure_qwen_chat", "configure_minimax_chat",
                 "configure_openai_compatible", "set_optimizer_backend", "set_target_backend",
                 "set_optimizer_deployment", "set_target_deployment"):
        monkeypatch.setattr(trainer_mod, name, lambda *args, **kwargs: None)
    skill = tmp_path / "skill.md"
    skill.write_text("# Skill\n", encoding="utf-8")
    cfg = {
        "env": "searchqa", "out_root": str(out_root), "skill_init": str(skill),
        "backend": "openai_chat", "optimizer_backend": "openai_chat", "target_backend": "openai_chat",
        "num_epochs": 1, "train_size": 1, "batch_size": 1, "accumulation": 1, "merge_batch_size": 2,
        "edit_budget": 2, "seed": 42, "sel_env_num": 2, "eval_test": False,
    }
    adapter = mock.create_autospec(EnvAdapter, instance=True)
    adapter.requires_ray.return_value = False
    adapter.get_dataloader.return_value = None
    adapter.get_task_types.return_value = []
    adapter.build_train_env.return_value = ["1"]
    adapter.build_eval_env.return_value = ["1", "2"]
    adapter.rollout.return_value = [
        {"id": "1", "hard": 0, "soft": 0.5, "task_type": "qa"},
        {"id": "2", "hard": 1, "soft": 1.0, "task_type": "qa"},
    ]
    adapter.reflect.return_value = []
    trainer_mod.ReflACTTrainer(cfg, adapter).train()


def test_lists_a_finished_trainer_run(webui, tmp_path, monkeypatch):
    run = tmp_path / "outputs" / "skillopt_searchqa_gpt-5.5_20261120_101500"
    with mock.patch.dict(os.environ):
        _train(run, tmp_path, monkeypatch)

    assert webui.scan_outputs("outputs") == [[run.name, "searchqa", "0.5000", "1"]]
    # Pointing at the run itself shows that run, not its eval subfolders.
    assert webui.scan_outputs(f"outputs/{run.name}") == [[run.name, "searchqa", "0.5000", "1"]]


def test_shows_the_best_score_of_a_run_in_progress(webui, tmp_path):
    _write(
        tmp_path / "outputs" / "live",
        config={"env": "docvqa"},
        history=[{"step": 1, "best_score": 0.4}, {"step": 2, "best_score": 0.65}],
    )

    assert webui.scan_outputs("outputs") == [["live", "docvqa", "0.6500", "2"]]


def test_ignores_a_summary_left_over_from_before_a_resume(webui, tmp_path):
    _write(
        tmp_path / "outputs" / "resumed",
        config={"env": "docvqa"},
        summary={"best_selection_hard": 0.4, "total_steps": 1},
        history=[{"step": 1, "best_score": 0.4}, {"step": 2, "best_score": 0.7}],
    )

    assert webui.scan_outputs("outputs") == [["resumed", "docvqa", "0.7000", "2"]]


def test_reads_run_files_written_in_a_non_utf8_locale(webui, tmp_path):
    run = tmp_path / "outputs" / "win"
    _write(run, config={"env": "searchqa"})
    # What the trainer writes on a cp1252 Windows machine (ensure_ascii=False).
    summary = '{"note": "café", "best_selection_hard": 0.5, "total_steps": 2}'
    (run / "summary.json").write_bytes(summary.encode("cp1252"))

    assert webui.scan_outputs("outputs") == [["win", "searchqa", "0.5000", "2"]]


def test_finds_runs_grouped_one_folder_down(webui, tmp_path):
    _write(tmp_path / "outputs" / "sweep" / "run1", config={"env": "alfworld"})

    assert webui.scan_outputs("outputs") == [["sweep/run1", "alfworld", "—", "—"]]


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX symlinks")
def test_skips_symlink_loops(webui, tmp_path):
    run = tmp_path / "outputs" / "sweep" / "run1"
    _write(run, config={"env": "alfworld"})
    os.symlink("summary.json", run / "summary.json")
    os.symlink("loop", tmp_path / "outputs" / "loop")

    assert webui.scan_outputs("outputs") == [["sweep/run1", "alfworld", "—", "—"]]


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX symlinks")
def test_does_not_read_run_files_outside_the_project(webui, tmp_path, monkeypatch):
    project = tmp_path / "project"
    run = project / "outputs" / "run"
    _write(run, config={"env": "searchqa"})
    outside = tmp_path / "secret.json"
    outside.write_text(json.dumps({"best_selection_hard": 0.9, "total_steps": 7}), encoding="utf-8")
    os.symlink(outside, run / "summary.json")
    _write(tmp_path / "other_run", config={"env": "secret"})
    os.symlink(tmp_path / "other_run", project / "outputs" / "linked", target_is_directory=True)
    monkeypatch.setattr(webui, "PROJECT_ROOT", project)

    assert webui.scan_outputs("outputs") == [["run", "searchqa", "—", "—"]]
