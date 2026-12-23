"""A meta-skill update that produces nothing keeps the optimizer memory.

These tests drive ``ReflACTTrainer.train()`` for four one-step epochs with a
mock adapter. ``reflect`` returns no patches, so every step is skipped and the
only optimizer call is the stubbed ``run_meta_skill`` at each epoch boundary.
"""

import json
import os
from unittest import mock

import pytest

import skillopt.engine.trainer as trainer_mod
from skillopt.envs.base import EnvAdapter
from skillopt.model import backend_config


@pytest.fixture(autouse=True)
def _keep_backend_state(monkeypatch):
    # The trainer selects and configures the backends in module state and
    # os.environ; put both back for the tests that run after these.
    for name in (
        "configure_azure_openai",
        "configure_qwen_chat",
        "configure_minimax_chat",
        "configure_openai_compatible",
    ):
        monkeypatch.setattr(trainer_mod, name, lambda *args, **kwargs: None)
    optimizer_backend = backend_config.get_optimizer_backend()
    target_backend = backend_config.get_target_backend()
    with mock.patch.dict(os.environ):
        yield
        backend_config.set_optimizer_backend(optimizer_backend)
        backend_config.set_target_backend(target_backend)


def _run(tmp_path, monkeypatch, meta_contents):
    """Train 4 epochs; the meta update at the end of epoch N returns
    ``meta_contents[N]`` (None = no usable answer)."""
    analyst_memory = {}  # step -> meta_skill_context given to the analysts
    prev_memory = {}  # epoch -> prev_meta_skill_content given to its update

    adapter = mock.create_autospec(EnvAdapter, instance=True)
    adapter.requires_ray.return_value = False
    adapter.get_dataloader.return_value = None
    adapter.build_train_env.return_value = [{"id": "t0"}]
    adapter.build_eval_env.return_value = [{"id": "v0"}]
    adapter.rollout.return_value = [{"id": "t0", "hard": 0, "soft": 0.0}]

    def reflect(results, skill, out_dir, **kwargs):
        step = int(os.path.basename(out_dir).split("_")[1])  # .../steps/step_0003
        analyst_memory[step] = kwargs.get("meta_skill_context", "")
        return []

    adapter.reflect.side_effect = reflect

    def run_meta_skill(prev_skill, curr_skill, comparison_pairs, *, prev_meta_skill_content="", **kwargs):
        epoch = len(prev_memory) + 2  # the first update runs at the end of epoch 2
        prev_memory[epoch] = prev_meta_skill_content
        content = meta_contents[epoch]
        return {"reasoning": "r", "meta_skill_content": content} if content else None

    monkeypatch.setattr(trainer_mod, "run_meta_skill", run_meta_skill)

    skill_init = tmp_path / "skill_init.md"
    skill_init.write_text("# Skill\n", encoding="utf-8")
    cfg = {
        "out_root": str(tmp_path / "run"),
        "backend": "openai_chat",
        "optimizer_backend": "openai_chat",
        "target_backend": "openai_chat",
        "skill_init": str(skill_init),
        "num_epochs": 4,
        "train_size": 1,
        "batch_size": 1,
        "accumulation": 1,
        "merge_batch_size": 2,
        "edit_budget": 2,
        "seed": 42,
        "sel_env_num": 1,
        "eval_test": False,
        "analyst_workers": 1,
        "use_meta_skill": True,
        "use_slow_update": False,
        "slow_update_samples": 1,
    }
    trainer_mod.ReflACTTrainer(cfg, adapter).train()
    return analyst_memory, prev_memory, cfg["out_root"]


def test_failed_update_keeps_the_previous_memory(tmp_path, monkeypatch, capsys):
    analyst_memory, prev_memory, out_root = _run(
        tmp_path,
        monkeypatch,
        {2: "MEMORY-2", 3: None, 4: "MEMORY-4"},
    )

    assert analyst_memory == {1: "", 2: "", 3: "MEMORY-2", 4: "MEMORY-2"}
    assert prev_memory == {2: "", 3: "MEMORY-2", 4: "MEMORY-2"}
    loaded = [line.strip() for line in capsys.readouterr().out.splitlines() if "[meta skill] loaded from" in line]
    # epochs 3 and 4 both run with epoch 2's memory
    assert loaded == ["[meta skill] loaded from epoch 2 (8 chars)"] * 2

    path = os.path.join(out_root, "meta_skill", "epoch_03", "meta_skill_result.json")
    with open(path, encoding="utf-8") as f:
        assert json.load(f)["action"] == "no_content"


def test_newest_memory_is_used(tmp_path, monkeypatch):
    analyst_memory, prev_memory, _ = _run(
        tmp_path,
        monkeypatch,
        {2: "MEMORY-2", 3: "MEMORY-3", 4: None},
    )

    assert analyst_memory == {1: "", 2: "", 3: "MEMORY-2", 4: "MEMORY-3"}
    assert prev_memory == {2: "", 3: "MEMORY-2", 4: "MEMORY-3"}


def test_no_memory_until_an_update_writes_one(tmp_path, monkeypatch):
    analyst_memory, prev_memory, _ = _run(
        tmp_path,
        monkeypatch,
        {2: None, 3: None, 4: "MEMORY-4"},
    )

    assert analyst_memory == {1: "", 2: "", 3: "", 4: ""}
    assert prev_memory == {2: "", 3: "", 4: ""}


def test_latest_memory_skips_missing_and_unreadable_epochs(tmp_path):
    # e.g. a run resumed after epoch 3's update failed under an older version
    def write(epoch, text):
        folder = tmp_path / "meta_skill" / f"epoch_{epoch:02d}"
        folder.mkdir(parents=True)
        (folder / "meta_skill_result.json").write_text(text, encoding="utf-8")

    write(1, json.dumps({"action": "skip_first_epoch", "epoch": 1}))
    write(2, json.dumps({"action": "write_meta_skill", "meta_skill_content": "MEMORY-2"}))
    write(3, json.dumps({"action": "no_content", "time_s": 1.0}))
    write(4, "{not json")

    assert trainer_mod._latest_meta_skill(str(tmp_path), 5) == ("MEMORY-2", 2)
    assert trainer_mod._latest_meta_skill(str(tmp_path), 2) == ("MEMORY-2", 2)
    assert trainer_mod._latest_meta_skill(str(tmp_path), 1) == ("", 0)
    assert trainer_mod._latest_meta_skill(str(tmp_path), 0) == ("", 0)
