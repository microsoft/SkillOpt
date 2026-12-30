"""`skillopt-eval --split all`, the default, must work for every adapter.

eval_only joined the train, valid_seen and valid_unseen envs with `+`.
ALFWorld's build_eval_env returns an ALFWorldBatchRun, which doesn't support
`+`, so the default command crashed with a TypeError before any rollout.
"""

from __future__ import annotations

import json
import os
import sys
from unittest import mock

import pytest

import scripts.eval_only as eval_cli
from skillopt.envs.alfworld.adapter import ALFWorldAdapter


@pytest.fixture
def isolated_model_state(monkeypatch):
    # main() configures every model backend, which changes module state and
    # os.environ shared with other tests. The rollout is stubbed, so skip it.
    for name in (
        "configure_azure_openai",
        "configure_claude_code_exec",
        "configure_codex_exec_from_config",
        "configure_copilot_chat",
        "configure_copilot_exec",
        "configure_cursor_exec",
        "configure_minimax_chat",
        "configure_openai_compatible",
        "configure_qwen_chat",
        "set_optimizer_backend",
        "set_optimizer_deployment",
        "set_reasoning_effort",
        "set_target_backend",
        "set_target_deployment",
    ):
        monkeypatch.setattr(eval_cli, name, mock.Mock())
    with mock.patch.dict(os.environ):
        yield


def _run_eval(tmp_path, config: str, extra_args=()) -> dict:
    skill = tmp_path / "skill.md"
    skill.write_text("# Skill\n", encoding="utf-8")
    out_root = tmp_path / "out"
    argv = [
        "skillopt-eval",
        "--config",
        config,
        "--skill",
        str(skill),
        "--out_root",
        str(out_root),
        *extra_args,
    ]  # no --split: the default is "all"
    with mock.patch.object(sys, "argv", argv):
        eval_cli.main()
    return json.loads((out_root / "eval_summary.json").read_text(encoding="utf-8"))


def test_split_all_rolls_out_each_alfworld_split(tmp_path, isolated_model_state):
    split_dir = tmp_path / "split"
    for split, sub in (("train", "train"), ("val", "valid_seen"), ("test", "valid_unseen")):
        (split_dir / split).mkdir(parents=True)
        (split_dir / split / "items.json").write_text(
            json.dumps([{"id": f"{split}_0", "gamefile": f"/data/json_2.1.1/{sub}/task_{split}/game.tw-pddl"}])
        )
    calls = []

    def fake_rollout(self, env_manager, skill_content, out_dir, **kwargs):
        ids = [item["id"] for item in env_manager]
        calls.append((os.path.relpath(out_dir, tmp_path / "out"), ids))
        return [{"id": i, "hard": 1, "soft": 1.0} for i in ids]

    with mock.patch.object(ALFWorldAdapter, "rollout", fake_rollout):
        summary = _run_eval(tmp_path, "configs/alfworld/default.yaml", ["--split_dir", str(split_dir)])

    # ALFWorld's rollout resumes from <out_dir>/results.jsonl, so each split
    # needs its own folder or the later splits would get the train results.
    assert calls == [
        ("train", ["train_0"]),
        ("valid_seen", ["val_0"]),
        ("valid_unseen", ["test_0"]),
    ]
    assert summary["split"] == "all"
    assert summary["n_items"] == 3


def test_split_all_still_uses_one_rollout_for_list_envs(tmp_path, isolated_model_state):
    rollouts = []

    class ListAdapter:
        def setup(self, cfg):
            pass

        def build_eval_env(self, env_num, split, seed, **kwargs):
            return [{"id": f"{split}_0"}]

        def rollout(self, env_manager, skill_content, out_dir, **kwargs):
            rollouts.append((out_dir, [item["id"] for item in env_manager]))
            return [{"id": item["id"], "hard": 1, "soft": 1.0} for item in env_manager]

    with mock.patch.object(eval_cli, "get_adapter", lambda cfg: ListAdapter()):
        summary = _run_eval(tmp_path, "configs/searchqa/default.yaml")

    assert rollouts == [(str(tmp_path / "out"), ["train_0", "valid_seen_0", "valid_unseen_0"])]
    assert summary["n_items"] == 3


def test_reports_named_objective_from_native_fields(tmp_path, isolated_model_state):
    class Adapter:
        def setup(self, cfg):
            pass

        def build_eval_env(self, env_num, split, seed, **kwargs):
            return [{"id": f"{split}-1", "hard": 1, "soft": 0.5, "n_turns": 30}]

        def rollout(self, env_manager, skill_content, out_dir, **kwargs):
            return env_manager

    with mock.patch.object(eval_cli, "get_adapter", lambda cfg: Adapter()):
        summary = _run_eval(tmp_path, "configs/spreadsheetbench/named-objective.yaml")
    result = summary["objective_result"]
    assert result["score"] == pytest.approx(0.85)
    assert result["components"]["n_turns"]["unit"] == "turns"
    assert result["n_tasks"] == 3
    assert summary["objective"]["missing"] == "retain"


@pytest.mark.parametrize("split", ["valid_unseen", "test", "valid_unseeen"])
def test_searchqa_split_does_not_fall_back_to_validation(tmp_path, isolated_model_state, monkeypatch, split):
    from skillopt.envs.searchqa import rollout

    split_dir = tmp_path / "split"
    for name in ("train", "val", "test"):
        folder = split_dir / name
        folder.mkdir(parents=True)
        item = {"id": name, "question": f"Question from {name}", "answers": [name]}
        (folder / "items.json").write_text(json.dumps([item]), encoding="utf-8")

    prompts = []

    def answer(**kwargs):
        prompts.append(kwargs["user"])
        return "<answer>test</answer>", {}

    monkeypatch.setattr(rollout, "is_target_exec_backend", lambda: False)
    monkeypatch.setattr(rollout, "chat_target", answer)
    args = ["--split_dir", str(split_dir), "--split", split]
    if split == "valid_unseeen":
        with pytest.raises(ValueError, match="valid_unseeen"):
            _run_eval(tmp_path, "configs/searchqa/default.yaml", args)
        assert not prompts
        assert not (tmp_path / "out" / "eval_summary.json").exists()
    else:
        summary = _run_eval(tmp_path, "configs/searchqa/default.yaml", args)
        assert len(prompts) == 1 and "Question from test" in prompts[0]
        assert summary["hard"] == summary["soft"] == 1.0
