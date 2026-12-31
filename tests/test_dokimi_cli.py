# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: MIT
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import eval_only, train
from skillopt.config import flatten_config, load_config
from skillopt.envs.dokimi.adapter import DokimiTaskAdapter
from skillopt.gradient import reflect

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/dokimi/train.yaml"


def workspace(tmp, splits):
    project = tmp / "Dokimi"
    schemas = project / "dokimi/schemas"
    schemas.mkdir(parents=True)
    (schemas / "task_runs.v1.json").write_text(json.dumps({"required": ["results", "summary"]}))
    shutil.copyfile(ROOT / "tests/fixtures/dokimi_cli.py", project / "cli.py")
    bundle = tmp / "seed"
    bundle.mkdir()
    (bundle / "SKILL.md").write_text("---\nname: seed\n---\nSeed body\n")
    body = tmp / "seed.md"
    body.write_text("Seed body\n")
    for split, ids in zip(("train", "val", "test"), splits):
        folder = tmp / "splits" / split
        folder.mkdir(parents=True)
        (folder / "items.json").write_text(json.dumps([{"id": i, "task_type": "coding"} for i in ids]))
        for task_id in ids:
            task = tmp / "tasks" / task_id
            task.mkdir(parents=True, exist_ok=True)
            (task / "task.toml").touch()
            (task / "instruction.md").write_text(f"Public statement for {task_id}.")
    env = dict(dokimi_python=sys.executable, dokimi_cli=project / "cli.py",
               dokimi_tasks_root=tmp / "tasks", dokimi_skill_bundle=bundle,
               split_dir=tmp / "splits", out_root=tmp / "results", skill_init=body)
    return [f"env.{k}={v}" for k, v in env.items()]


def test_registration_and_config(tmp_path):
    cfg = flatten_config(load_config(str(CONFIG), workspace(tmp_path, (["a"], ["b"], []))))
    for module in (train, eval_only):
        adapter = module.get_adapter(cfg)
        assert isinstance(adapter, DokimiTaskAdapter)
        assert adapter.model == "us.anthropic.claude-haiku-5-5"
        assert adapter.cli == tmp_path / "Dokimi/cli.py"
        assert adapter.loading == "forced"
        assert adapter.reps == 1
        assert adapter.timeout == 2700
        assert cfg["optimizer_model"] == "us.openai.gpt-6.2-astra"


def test_unknown_loading_mode(tmp_path):
    options = workspace(tmp_path, (["a"], ["b"], []))
    cfg = flatten_config(load_config(str(CONFIG), [*options, "env.dokimi_loading=invalid"]))
    with pytest.raises(ValueError, match="dokimi_loading"):
        eval_only.get_adapter(cfg)


@pytest.mark.parametrize("split,expected,loading,harness", [
    ("all", ["a", "b", "c"], "forced", "docker-claude-skill"),
    ("train", ["a"], "discovery", "docker-claude-skill-discover"),
])
def test_eval_subprocess(tmp_path, split, expected, loading, harness):
    options = workspace(tmp_path, (["a"], ["b"], ["c"]))
    subprocess.run([sys.executable, "-m", "scripts.eval_only", "--config", str(CONFIG),
                    "--skill", str(tmp_path / "seed.md"), "--split", split, "--cfg-options",
                    *options, "env.dokimi_reps=2", f"env.dokimi_loading={loading}"], cwd=ROOT, check=True, timeout=40)
    out = tmp_path / "results"
    info = json.loads(next(out.glob("dokimi-*/manifest.json")).read_text())
    assert info["loading"] == loading
    assert info["harness"] == f"{harness}:{next(out.glob('dokimi-*/skill'))}"
    artifact = json.loads(next(out.glob("dokimi-*/tasks.json")).read_text())
    assert artifact["harnesses"] == [info["harness"]]
    assert info["phase"] == "eval"
    assert info["task_ids"] == expected
    assert info["splits"] == (["train", "valid_seen", "valid_unseen"] if split == "all" else ["train"])
    assert json.loads((out / "eval_summary.json").read_text())["n_items"] == len(expected) * 2
    assert not list(out.rglob("conversation.json"))


def test_train_records_no_patch_and_reads_only_train_dialogue(tmp_path, monkeypatch):
    options = workspace(tmp_path, (["training"], ["selection"], []))
    prompts = []

    def optimizer(*, user, **kwargs):
        prompts.append(user)
        return '{"patch": {"edits": []}}', {}

    monkeypatch.setattr(reflect, "chat_optimizer", optimizer)
    monkeypatch.setattr(sys, "argv", ["skillopt-train", "--config", str(CONFIG), "--cfg-options", *options])
    with patch.dict(os.environ):
        train.main()
    out = tmp_path / "results"
    assert len(prompts) == 1
    assert "Public statement for training." in prompts[0]
    assert "Read" in prompts[0] and "Verifier failed." in prompts[0]
    assert "Public statement for selection." not in prompts[0]
    assert "private-solver-input" not in prompts[0]
    assert len(list(out.rglob("conversation.json"))) == 1
    history = json.loads((out / "history.json").read_text())
    assert [step["action"] for step in history] == ["skip_no_patches"]
    assert (out / "best_skill.md").read_text() == (tmp_path / "seed.md").read_text()


@pytest.mark.parametrize("bad", ["duplicate", "overlap", "unknown", "traversal", "extra", "symlink", "object",
                                 "test_in_training", "eval_test"])
def test_invalid_split_or_training_scope(tmp_path, bad):
    train_ids = ["a", "a"] if bad == "duplicate" else ["a"]
    options = workspace(tmp_path, (train_ids, ["a" if bad == "overlap" else "b"],
                                   ["c"] if bad == "test_in_training" else []))
    train_path = tmp_path / "splits/train/items.json"
    if bad in {"unknown", "traversal"}:
        task_id = {"unknown": "missing", "traversal": "../b"}[bad]
        train_path.write_text(json.dumps([dict(id=task_id, task_type="coding")]))
    if bad == "object":
        train_path.write_text("{}")
    if bad == "extra":
        (tmp_path / "tasks/unlisted").mkdir()
        (tmp_path / "tasks/unlisted/task.toml").touch()
    if bad == "symlink":
        (tmp_path / "tasks/a/leak").symlink_to(tmp_path / "tasks/b/instruction.md")
    if bad == "eval_test":
        options.append("evaluation.eval_test=true")
    cfg = flatten_config(load_config(str(CONFIG), options))
    adapter = train.get_adapter(cfg)
    with pytest.raises(ValueError):
        adapter.setup(cfg)
        adapter.get_dataloader()


def test_missing_jsonschema_fails_during_setup(tmp_path, monkeypatch):
    cfg = flatten_config(load_config(str(CONFIG), workspace(tmp_path, (["a"], ["b"], []))))
    monkeypatch.setitem(sys.modules, "jsonschema", None)
    adapter = eval_only.get_adapter(cfg)
    with pytest.raises(RuntimeError, match=r"skillopt\[dokimi\]"):
        adapter.setup(cfg)
