"""Regression tests for gating skill-aware reflection appendix notes (#468).

Pure-stdlib (unittest), deterministic, no API key or network required.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock

import skillopt.engine.trainer as trainer_mod
from skillopt.envs.base import EnvAdapter
from skillopt.optimizer.appendix import extract_appendix_notes


class TestSkillAwareGateAppendix(unittest.TestCase):
    def _base_cfg(self, td: str, **overrides) -> dict:
        skill_init = os.path.join(td, "skill_init.md")
        with open(skill_init, "w", encoding="utf-8") as f:
            f.write("# Skill\n")
        cfg = {
            "out_root": os.path.join(td, "run"),
            "backend": "openai_chat",
            "optimizer_backend": "openai_chat",
            "target_backend": "openai_chat",
            "skill_init": skill_init,
            "num_epochs": 1,
            "train_size": 1,
            "batch_size": 1,
            "accumulation": 1,
            "merge_batch_size": 2,
            "edit_budget": 2,
            "seed": 42,
            "sel_env_num": 1,
            "eval_test": False,
            "analyst_workers": 1,
            "use_slow_update": False,
            "use_meta_skill": False,
            "use_gate": True,
            "use_skill_aware_reflection": True,
            "skill_aware_appendix_source": "failure_only",
        }
        cfg.update(overrides)
        return cfg

    def _make_adapter(self, reflect_return, score_fn):
        adapter = mock.create_autospec(EnvAdapter, instance=True)
        adapter.requires_ray.return_value = False
        adapter.get_dataloader.return_value = None
        adapter.build_train_env.return_value = [{"id": "t0"}]
        adapter.build_eval_env.return_value = [{"id": "v0"}]
        adapter.reflect.return_value = reflect_return

        def rollout(env, skill, out_dir, **kwargs):
            hard, soft = score_fn(skill)
            return [{"id": "t0", "hard": hard, "soft": soft}]

        adapter.rollout.side_effect = rollout
        return adapter

    def test_rejected_step_does_not_leak_appendix_notes_into_current_skill(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._base_cfg(td)
            # Initial skill scores 0.8; any candidate with rule/note scores 0.2 -> rejected
            def score_fn(skill: str):
                if "Lapse reminder A" in skill or "- rule" in skill:
                    return (0.2, 0.2)
                return (0.8, 0.8)

            reflect_return = [
                {
                    "patch": {
                        "edits": [{"op": "append", "content": "rule 1"}],
                    },
                    "appendix_notes": ["Lapse reminder A"],
                    "source_type": "failure",
                }
            ]
            adapter = self._make_adapter(reflect_return, score_fn)
            with (
                mock.patch.object(
                    trainer_mod,
                    "merge_patches",
                    return_value={"edits": [{"op": "append", "content": "rule 1"}]},
                ),
                mock.patch.object(trainer_mod, "rank_and_select", side_effect=lambda s, p, **k: p),
                mock.patch.object(
                    trainer_mod,
                    "apply_patch_with_report",
                    side_effect=lambda s, p: (s.rstrip() + "\n- rule 1\n", []),
                ),
            ):
                trainer_mod.ReflACTTrainer(cfg, adapter).train()

            with open(os.path.join(cfg["out_root"], "history.json"), encoding="utf-8") as f:
                history = json.load(f)
            step1 = history[-1]
            self.assertEqual(step1["action"], "reject")
            self.assertEqual(step1["current_score"], 0.8)

            with open(
                os.path.join(cfg["out_root"], "skills", "skill_v0001.md"),
                encoding="utf-8",
            ) as f:
                final_skill = f.read()
            self.assertEqual(extract_appendix_notes(final_skill), [])
            self.assertNotIn("Lapse reminder A", final_skill)

    def test_accepted_step_evaluates_candidate_with_notes_before_gate(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._base_cfg(td)
            evaluated_skills = []

            def score_fn(skill: str):
                evaluated_skills.append(skill)
                if "Lapse reminder B" in skill and "- rule 1" in skill:
                    return (0.9, 0.9)
                return (0.5, 0.5)

            reflect_return = [
                {
                    "patch": {
                        "edits": [{"op": "append", "content": "rule 1"}],
                    },
                    "appendix_notes": ["Lapse reminder B"],
                    "source_type": "failure",
                }
            ]
            adapter = self._make_adapter(reflect_return, score_fn)
            with (
                mock.patch.object(
                    trainer_mod,
                    "merge_patches",
                    return_value={"edits": [{"op": "append", "content": "rule 1"}]},
                ),
                mock.patch.object(trainer_mod, "rank_and_select", side_effect=lambda s, p, **k: p),
                mock.patch.object(
                    trainer_mod,
                    "apply_patch_with_report",
                    side_effect=lambda s, p: (s.rstrip() + "\n- rule 1\n", []),
                ),
            ):
                trainer_mod.ReflACTTrainer(cfg, adapter).train()

            with open(os.path.join(cfg["out_root"], "history.json"), encoding="utf-8") as f:
                step1 = json.load(f)[-1]
            self.assertEqual(step1["action"], "accept_new_best")
            self.assertEqual(step1["current_score"], 0.9)
            self.assertTrue(any("Lapse reminder B" in s for s in evaluated_skills))

            with open(
                os.path.join(cfg["out_root"], "skills", "skill_v0001.md"),
                encoding="utf-8",
            ) as f:
                final_skill = f.read()
            self.assertEqual(extract_appendix_notes(final_skill), ["Lapse reminder B"])

    def test_notes_only_step_is_evaluated_and_gated(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._base_cfg(td)

            # Reject notes-only candidate when it hurts score
            def score_fn(skill: str):
                if "Harmful note" in skill:
                    return (0.1, 0.1)
                return (0.7, 0.7)

            reflect_return = [
                {
                    "patch": {
                        "edits": [],
                    },
                    "appendix_notes": ["Harmful note"],
                    "source_type": "failure",
                }
            ]
            adapter = self._make_adapter(reflect_return, score_fn)
            trainer_mod.ReflACTTrainer(cfg, adapter).train()

            with open(os.path.join(cfg["out_root"], "history.json"), encoding="utf-8") as f:
                step1 = json.load(f)[-1]
            self.assertTrue(step1.get("notes_only_candidate"))
            self.assertEqual(step1["action"], "reject")
            self.assertEqual(step1["selection_hard"], 0.1)
            self.assertEqual(step1["current_score"], 0.7)

            with open(
                os.path.join(cfg["out_root"], "skills", "skill_v0001.md"),
                encoding="utf-8",
            ) as f:
                final_skill = f.read()
            self.assertEqual(extract_appendix_notes(final_skill), [])

    def test_consolidation_failure_records_skipped_flag(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._base_cfg(td, skill_aware_consolidate_threshold=1)
            step_dir = os.path.join(td, "step")
            os.makedirs(step_dir, exist_ok=True)
            step_rec = {}
            raw_patches = [
                {
                    "patch": {"edits": []},
                    "appendix_notes": ["Note 1", "Note 2"],
                }
            ]
            with mock.patch.object(
                trainer_mod,
                "consolidate_appendix_notes",
                return_value=["Note 1", "Note 2"],
            ):
                updated = trainer_mod._flush_skill_aware_appendix(
                    "# Skill\n", raw_patches, step_rec, step_dir, cfg,
                )
            self.assertTrue(step_rec.get("appendix_consolidation_skipped"))
            self.assertEqual(extract_appendix_notes(updated), ["Note 1", "Note 2"])


if __name__ == "__main__":
    unittest.main()
