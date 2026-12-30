"""The run summary's *_selection_hard fields hold hard accuracy, not the gate score."""

from __future__ import annotations

from unittest import mock

import pytest

import skillopt.engine.trainer as trainer_mod
from skillopt.datasets.base import BatchSpec
from skillopt.envs.base import EnvAdapter

# Two selection items: hard accuracy 0.5, soft score 0.75.
RESULTS = [
    {"id": "1", "hard": 0, "soft": 0.5, "task_type": "qa"},
    {"id": "2", "hard": 1, "soft": 1.0, "task_type": "qa"},
]


def _summary(tmp_path, gate_metric: str) -> dict:
    skill = tmp_path / "skill.md"
    skill.write_text("# Skill\n", encoding="utf-8")
    cfg = {
        "out_root": str(tmp_path / "out"),
        "backend": "openai_chat",
        "optimizer_backend": "openai_chat",
        "target_backend": "openai_chat",
        "skill_init": str(skill),
        "num_epochs": 0,  # baseline only: the initial skill is both best and final
        "train_size": 1,
        "batch_size": 1,
        "accumulation": 1,
        "merge_batch_size": 2,
        "edit_budget": 2,
        "seed": 42,
        "sel_env_num": 2,
        "test_env_num": 2,
        "eval_test": True,
        "gate_metric": gate_metric,
    }
    adapter = mock.create_autospec(EnvAdapter, instance=True)
    adapter.requires_ray.return_value = False
    adapter.get_dataloader.return_value = None
    adapter.get_task_types.return_value = []
    adapter.build_eval_env.return_value = ["1", "2"]
    adapter.rollout.return_value = [dict(row) for row in RESULTS]
    return trainer_mod.ReflACTTrainer(cfg, adapter).train()


@pytest.mark.parametrize("gate_metric", ["soft", "mixed"])
def test_selection_hard_fields_report_hard_accuracy_for_non_hard_gates(tmp_path, gate_metric):
    summary = _summary(tmp_path, gate_metric)

    assert summary["baseline_selection_hard"] == 0.5
    assert summary["best_selection_hard"] == 0.5
    assert summary["final_selection_hard"] == 0.5
    assert summary["final_selection_soft"] == 0.75


def test_hard_gate_summary_is_unchanged(tmp_path):
    summary = _summary(tmp_path, "hard")

    assert summary["best_selection_hard"] == summary["final_selection_hard"] == 0.5


def test_persistent_eval_cache_reuses_rollouts_across_run_directories(tmp_path):
    skill = tmp_path / "skill.md"
    skill.write_text("# Skill\n", encoding="utf-8")
    shared_cache = str(tmp_path / "shared-eval-cache")

    adapter = mock.create_autospec(EnvAdapter, instance=True)
    adapter.requires_ray.return_value = False
    adapter.build_env_from_batch.return_value = ["env"]
    adapter.get_task_types.return_value = []
    adapter.rollout.return_value = [dict(row) for row in RESULTS]

    dataloader = mock.Mock()
    dataloader.get_train_size.return_value = 1
    dataloader.make_base_seeds.return_value = [42]

    def build_eval_batch(*, env_num, split, seed, out_root):
        payload = [{"id": "1"}, {"id": "2"}]
        return BatchSpec(
            phase="eval",
            split=split,
            seed=seed,
            batch_size=len(payload),
            payload=payload,
        )

    dataloader.build_eval_batch.side_effect = build_eval_batch
    adapter.get_dataloader.return_value = dataloader

    def run(out_root):
        cfg = {
            "out_root": str(out_root),
            "backend": "openai_chat",
            "optimizer_backend": "openai_chat",
            "target_backend": "openai_chat",
            "target_model": "fixed-model",
            "skill_init": str(skill),
            "num_epochs": 0,
            "train_size": 1,
            "batch_size": 1,
            "accumulation": 1,
            "merge_batch_size": 2,
            "edit_budget": 2,
            "seed": 42,
            "sel_env_num": 0,
            "test_env_num": 0,
            "eval_test": True,
            "eval_cache": True,
            "eval_cache_dir": shared_cache,
        }
        return trainer_mod.ReflACTTrainer(cfg, adapter).train()

    first = run(tmp_path / "run-a")
    calls_after_first = adapter.rollout.call_count
    env_builds_after_first = adapter.build_env_from_batch.call_count
    assert calls_after_first == 2
    assert first["evaluation_cache"]["loader_calls"] == 2
    assert first["evaluation_cache"]["hits"] == 1

    second = run(tmp_path / "run-b")
    assert adapter.rollout.call_count == calls_after_first
    assert adapter.build_env_from_batch.call_count == env_builds_after_first
    assert second["evaluation_cache"]["loader_calls"] == 0
    assert second["evaluation_cache"]["hits"] == 3


def test_parallel_test_suite_path_deduplicates_identical_skills(tmp_path):
    skill = tmp_path / "skill.md"
    skill.write_text("# Skill\n", encoding="utf-8")
    cfg = {
        "out_root": str(tmp_path / "out"),
        "backend": "openai_chat",
        "optimizer_backend": "openai_chat",
        "target_backend": "openai_chat",
        "skill_init": str(skill),
        "num_epochs": 0,
        "train_size": 1,
        "batch_size": 1,
        "accumulation": 1,
        "merge_batch_size": 2,
        "edit_budget": 2,
        "seed": 42,
        "sel_env_num": 2,
        "test_env_num": 2,
        "eval_test": True,
        "eval_cache": False,
        "parallel_test_suites": True,
        "test_suite_workers": 3,
    }
    adapter = mock.create_autospec(EnvAdapter, instance=True)
    adapter.requires_ray.return_value = False
    adapter.get_dataloader.return_value = None
    adapter.get_task_types.return_value = []
    adapter.build_eval_env.return_value = ["1", "2"]
    adapter.rollout.return_value = [dict(row) for row in RESULTS]

    summary = trainer_mod.ReflACTTrainer(cfg, adapter).train()

    assert summary["total_steps"] == 0
    assert adapter.rollout.call_count == 2
    for directory in ("test_eval_baseline", "test_eval", "test_eval_final"):
        assert (tmp_path / "out" / directory / "summary.json").exists()
