"""Run Dokimi as the external solver and verifier for SkillOpt rollouts."""
from __future__ import annotations

import json
from pathlib import Path

from skillopt.datasets.base import SPLIT_NAMES, SplitDataLoader
from skillopt.envs.base import EnvAdapter

from .results import require_schema_validator, result_rows, validate_cells
from .runner import LOADING_HARNESSES, run_dokimi


class DokimiSplits(SplitDataLoader):
    def load_split_items(self, split_path: str) -> list[dict]:
        path = Path(split_path) / "items.json"
        items = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            raise ValueError(f"Expected an array in {path}")
        for item in items:
            if (not isinstance(item, dict) or set(item) != {"id", "task_type"}
                    or item["task_type"] != "coding" or not isinstance(item["id"], str)
                    or not item["id"] or item["id"] != item["id"].strip() or "," in item["id"]):
                raise ValueError(f"Expected a coding task with a Dokimi CLI task ID in {path}")
        return items

    def get_split_items(self, split: str) -> list[dict]:
        if split not in (*SPLIT_NAMES, "valid_seen", "valid_unseen", "selection"):
            raise ValueError(f"Unknown Dokimi split {split!r}")
        return super().get_split_items(split)


class DokimiTaskAdapter(EnvAdapter):
    def __init__(self, dokimi_python: str, dokimi_cli: str, dokimi_tasks_root: str,
                 dokimi_skill_bundle: str, split_dir: str, target_model: str,
                 dokimi_timeout_sec: int = 900, dokimi_reps: int = 1,
                 analyst_workers: int = 1, failure_only: bool = False,
                 minibatch_size: int = 1, edit_budget: int = 2, dokimi_loading: str = "forced",
                 dokimi_forward_aws_credentials: bool = False):
        if not isinstance(dokimi_forward_aws_credentials, bool):
            raise ValueError("dokimi_forward_aws_credentials must be a boolean")
        self.forward_aws_credentials = dokimi_forward_aws_credentials
        self.python = Path(dokimi_python).expanduser().absolute()  # Keep the virtualenv symlink.
        self.cli = Path(dokimi_cli).expanduser().resolve()
        self.tasks_root = Path(dokimi_tasks_root).expanduser().resolve()
        self.bundle = Path(dokimi_skill_bundle).expanduser().resolve()
        self.loader = DokimiSplits(split_mode="split_dir", split_dir=split_dir)
        if any(type(n) is not int or n < 1 for n in (dokimi_timeout_sec, dokimi_reps)):
            raise ValueError("dokimi_reps and dokimi_timeout_sec must be positive integers")
        if dokimi_loading not in LOADING_HARNESSES:
            raise ValueError(f"dokimi_loading must be one of {list(LOADING_HARNESSES)}, got {dokimi_loading!r}")
        self.loading = dokimi_loading
        self.timeout = dokimi_timeout_sec
        self.reps = dokimi_reps
        self.model = target_model
        self.analyst_workers = analyst_workers
        self.failure_only = failure_only
        self.minibatch_size = minibatch_size
        self.edit_budget = edit_budget

    def setup(self, cfg):
        require_schema_validator()
        super().setup(cfg)
        self.loader.setup(cfg)
        ids = [item["id"] for split in SPLIT_NAMES for item in self.loader.get_split_items(split)]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate task ID within or across Dokimi splits")
        catalog = {path.parent.name for path in self.tasks_root.glob("*/task.toml")}
        if catalog != set(ids):
            raise ValueError(f"Task catalog and splits disagree: {sorted(catalog ^ set(ids))}")
        for task_id in ids:
            task = self.tasks_root / task_id
            if task.is_symlink() or any(p.is_symlink() and not p.resolve().is_relative_to(task)
                                        for p in task.rglob("*")):
                raise ValueError(f"Task path escapes its directory: {task_id}")
            if not (task / "instruction.md").is_file():
                raise ValueError(f"Missing public instruction.md for {task_id}")

    def get_dataloader(self):
        # ReflACT requests its loader before even the baseline selection rollout.
        if self.loader.test_items or self._cfg.get("eval_test", True):
            raise ValueError("Dokimi training requires an empty test split and evaluation.eval_test: false")
        if not Path(self._cfg["skill_init"]).is_file():
            raise ValueError("env.skill_init must point to the seed Markdown body")
        return self.loader

    def build_env_from_batch(self, batch, **kwargs):
        if batch.phase == "train" and batch.split != "train":
            raise ValueError("Only the training split can provide reflection data")
        return [dict(item, phase=batch.phase, split=batch.split) for item in batch.payload]

    def build_train_env(self, batch_size, seed, **kwargs):
        return self.build_env_from_batch(self.loader.build_train_batch(batch_size, seed))

    def build_eval_env(self, env_num, split, seed, **kwargs):
        return self.build_env_from_batch(self.loader.build_eval_batch(env_num, split, seed))

    def get_task_types(self):
        return ["coding"]

    def rollout(self, env_manager, skill_content, out_dir, **kwargs):
        if not env_manager:
            return []
        ids = [item["id"] for item in env_manager]
        splits = [item["split"] for item in env_manager]
        phases = {item["phase"] for item in env_manager}
        if phases not in ({"train"}, {"eval"}) or len(set(ids)) != len(ids):
            raise ValueError("Expected unique tasks from a single rollout phase")
        phase = phases.pop()
        allowed = {s: {i["id"] for i in self.loader.get_split_items(s)} for s in set(splits)}
        if any(i not in allowed[s] or (phase == "train" and s != "train") for i, s in zip(ids, splits)):
            raise ValueError("Task outside its requested split")
        artifact, harness, trial = run_dokimi(
            python=self.python, cli=self.cli, tasks_root=self.tasks_root, skill_bundle=self.bundle,
            skill_content=skill_content, out_dir=Path(out_dir), task_ids=ids, model=self.model,
            reps=self.reps, timeout_sec=self.timeout, phase=phase, splits=splits, loading=self.loading,
            forward_aws_credentials=self.forward_aws_credentials,
            optimizer_model=self._cfg.get("optimizer_model"),
        )
        cells = validate_cells(artifact, harness=harness, task_ids=ids, reps=self.reps,
                               trials_dir=trial / "trials", model=self.model)
        rows = result_rows(cells, items=env_manager, reps=self.reps, tasks_root=self.tasks_root,
                           out_dir=Path(out_dir), dokimi_commit=artifact.get("dokimi_commit"))
        (trial / "rollouts.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        return rows
