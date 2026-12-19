from __future__ import annotations

import json
from unittest import mock

import skillopt.engine.trainer as trainer_mod
from skillopt.datasets.base import BatchSpec
from skillopt.envs.base import EnvAdapter


def test_trainer_early_rejects_clearly_weak_candidate(tmp_path, monkeypatch):
    skill = tmp_path / "skill.md"
    skill.write_text("# Skill\nbaseline\n", encoding="utf-8")
    val_items = [{"id": f"val-{index}"} for index in range(100)]
    rollout_calls = []

    adapter = mock.create_autospec(EnvAdapter, instance=True)
    adapter.requires_ray.return_value = False
    adapter.get_task_types.return_value = []
    adapter.reflect.return_value = [
        {
            "source_type": "failure",
            "patch": {
                "reasoning": "candidate",
                "edits": [
                    {
                        "op": "append",
                        "target": "",
                        "content": "candidate",
                    }
                ],
            },
        }
    ]

    def build_env_from_batch(batch, **_kwargs):
        return batch

    def rollout(batch, skill_content, _out_dir, **_kwargs):
        rollout_calls.append((batch.split, len(batch.payload), skill_content))
        hard = 1 if "candidate" not in skill_content else 0
        return [
            {
                "id": item["id"],
                "hard": hard,
                "soft": float(hard),
                "task_type": "qa",
            }
            for item in batch.payload
        ]

    adapter.build_env_from_batch.side_effect = build_env_from_batch
    adapter.rollout.side_effect = rollout

    dataloader = mock.Mock()
    dataloader.get_train_size.return_value = 1
    dataloader.make_base_seeds.return_value = [42]
    dataloader.plan_train_epoch.return_value = [
        BatchSpec(
            phase="train",
            split="train",
            seed=42,
            batch_size=1,
            payload=[{"id": "train-1"}],
        )
    ]

    def build_eval_batch(*, env_num, split, seed, out_root):
        del env_num, out_root
        return BatchSpec(
            phase="eval",
            split=split,
            seed=seed,
            batch_size=len(val_items),
            payload=[dict(item) for item in val_items],
        )

    dataloader.build_eval_batch.side_effect = build_eval_batch
    adapter.get_dataloader.return_value = dataloader

    patch = {
        "reasoning": "candidate",
        "edits": [
            {
                "op": "append",
                "target": "",
                "content": "candidate",
            }
        ],
    }
    monkeypatch.setattr(trainer_mod, "merge_patches", lambda *_a, **_k: patch)
    monkeypatch.setattr(trainer_mod, "rank_and_select", lambda *_a, **_k: patch)

    cfg = {
        "out_root": str(tmp_path / "out"),
        "backend": "openai_chat",
        "optimizer_backend": "openai_chat",
        "target_backend": "openai_chat",
        "target_model": "fixed-model",
        "skill_init": str(skill),
        "num_epochs": 1,
        "train_size": 1,
        "batch_size": 1,
        "accumulation": 1,
        "merge_batch_size": 2,
        "analyst_workers": 1,
        "edit_budget": 2,
        "seed": 42,
        "sel_env_num": 0,
        "test_env_num": 0,
        "eval_test": False,
        "eval_cache": False,
        "sequential_validation": True,
        "sequential_probe_fraction": 0.2,
        "sequential_min_items": 20,
        "sequential_confidence": 0.95,
        "use_gate": True,
        "failure_only": True,
        "use_slow_update": False,
        "use_meta_skill": False,
    }

    summary = trainer_mod.ReflACTTrainer(cfg, adapter).train()

    valid_calls = [call for call in rollout_calls if call[0] == "valid_seen"]
    assert [items for _, items, _ in valid_calls] == [100, 20]
    assert summary["total_rejects"] == 1
    assert summary["sequential_validation"] == {
        "steps": 1,
        "early_rejects": 1,
        "evaluated_items": 20,
        "saved_items": 80,
    }
    with open(
        tmp_path / "out" / "steps" / "step_0001" / "step_record.json",
        encoding="utf-8",
    ) as handle:
        step_record = json.load(handle)
    assert step_record["sequential_validation"]["early_rejected"] is True
    assert step_record["sequential_validation"]["evaluated_items"] == 20
