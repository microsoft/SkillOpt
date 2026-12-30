"""Tests for judge-side observability in replay, consolidate, and cycle reports (#283).

Pure-stdlib (unittest), deterministic, no API key, no external dependencies.
"""
from __future__ import annotations

import importlib.util
import os
import tempfile
import time
import unittest
from typing import Tuple

from skillopt_sleep.backend import CliBackend, DualBackend, MockBackend
from skillopt_sleep.config import load_config
from skillopt_sleep.consolidate import consolidate
from skillopt_sleep.cycle import _render_report_md, run_sleep_cycle
from skillopt_sleep.replay import replay_one
from skillopt_sleep.types import SleepReport, TaskRecord


class InstrumentedJudgeBackend(MockBackend):
    """Mock backend that tracks judge token counts and latency."""

    def __init__(self, model_name: str = "mock-judge-v1"):
        super().__init__()
        self.name = model_name
        self._tokens = 0

    def tokens_used(self) -> int:
        return self._tokens

    @property
    def judge_model_name(self) -> str:
        return self.name

    def judge(self, task: TaskRecord, response: str) -> Tuple[float, float, str]:
        # Simulate LLM judge token usage and small latency
        self._tokens += 42
        time.sleep(0.005)
        return super().judge(task, response)


class ScriptedCliBackend(CliBackend):
    """Deterministic CliBackend subclass for exact-equality judge tests."""

    name = "scripted-cli"

    def __init__(self, model: str = "cli-model-v1") -> None:
        super().__init__(model=model)
        self.real_calls = []

    def _call(self, prompt: str, *, max_tokens: int = 1024) -> str:
        self.real_calls.append(prompt)
        if "strict grader" in prompt.lower() or "rubric" in prompt.lower() or '"score"' in prompt.lower():
            return '{"score": 0.9, "reason": "good"}'
        return "exact answer: 42"


class TestJudgeObservability(unittest.TestCase):
    def test_replay_one_rule_judge_records_rule_model_and_zero_tokens(self):
        backend = MockBackend()
        task = TaskRecord(
            id="t1",
            project="test",
            intent="write summary",
            reference_kind="rule",
            judge={"operator": "section_present", "target": "Summary"},
        )
        res = replay_one(backend, task, skill="# Summary\nhello", memory="")
        self.assertEqual(res.judge_model, "rule")
        self.assertEqual(res.judge_tokens, 0)
        self.assertGreaterEqual(res.judge_latency_ms, 0.0)

    def test_replay_one_rubric_judge_measures_latency_and_tokens(self):
        backend = InstrumentedJudgeBackend(model_name="rubric-eval-llm")
        task = TaskRecord(
            id="t2",
            project="test",
            intent="implement feature",
            reference_kind="rubric",
            reference="clean architecture",
        )
        res = replay_one(backend, task, skill="", memory="")
        self.assertEqual(res.judge_model, "rubric-eval-llm")
        self.assertEqual(res.judge_tokens, 42)
        self.assertGreater(res.judge_latency_ms, 0.0)

    def test_dual_backend_judge_model_attribution(self):
        target = MockBackend()
        target.name = "llama-3-8b"
        optimizer = MockBackend()
        optimizer.name = "gpt-4o-judge"

        dual = DualBackend(target, optimizer)
        self.assertEqual(dual.judge_model_name, "gpt-4o-judge")

    def test_consolidate_aggregates_judge_metrics(self):
        backend = InstrumentedJudgeBackend(model_name="judge-agg-model")
        tasks = [
            TaskRecord(
                id="t1",
                project="test",
                intent="p1",
                reference_kind="rubric",
                reference="ref1",
                split="val",
            ),
            TaskRecord(
                id="t2",
                project="test",
                intent="p2",
                reference_kind="rubric",
                reference="ref2",
                split="val",
            ),
        ]
        result = consolidate(
            backend,
            tasks,
            skill="",
            memory="",
            gate_mode="on",
        )
        self.assertGreaterEqual(result.judge_requests, 2)
        self.assertGreaterEqual(result.judge_tokens, 84)
        self.assertGreater(result.judge_latency_ms, 0.0)
        self.assertEqual(result.judge_model, "judge-agg-model")

    def test_render_report_md_includes_judge_observability(self):
        report = SleepReport(
            night=1,
            project="test",
            tokens_used=1500,
            judge_requests=4,
            judge_latency_ms=312.5,
            judge_tokens=850,
            judge_model="gpt-4o",
        )
        rendered = _render_report_md(report, {})
        self.assertIn(
            "- judge (included in tokens used): 4 request(s), 312.5ms total across tasks, 850 tokens (model: `gpt-4o`)",
            rendered,
        )

    def test_run_sleep_cycle_records_judge_metrics(self):
        backend = InstrumentedJudgeBackend(model_name="cycle-judge-model")
        tasks = [
            TaskRecord(
                id="t1",
                project="test",
                intent="prompt 1",
                reference_kind="rubric",
                reference="expected 1",
                split="train",
            ),
            TaskRecord(
                id="t2",
                project="test",
                intent="prompt 2",
                reference_kind="rubric",
                reference="expected 2",
                split="test",
            ),
        ]
        with tempfile.TemporaryDirectory() as td:
            cfg = load_config(project=td, gate_mode="off")
            outcome = run_sleep_cycle(
                cfg,
                seed_tasks=tasks,
                backend=backend,
                dry_run=True,
            )
            report = outcome.report
            self.assertGreaterEqual(report.judge_requests, 1)
            self.assertGreater(report.judge_latency_ms, 0.0)
            self.assertGreater(report.judge_tokens, 0)
            self.assertEqual(report.judge_model, "cycle-judge-model")

    def test_cli_backend_exact_task_has_zero_judge_tokens_and_requests(self):
        backend = ScriptedCliBackend(model="cli-judge-1")
        task = TaskRecord(
            id="exact-1",
            project="test",
            intent="What is the answer?",
            reference_kind="exact",
            reference="42",
        )
        res = replay_one(backend, task, skill="", memory="")
        self.assertEqual(res.hard, 1.0)
        self.assertGreater(res.tokens, 0)
        self.assertEqual(res.tokens, backend.tokens_used())
        self.assertEqual(res.judge_tokens, 0)
        self.assertEqual(res.judge_requests, 0)
        self.assertEqual(res.judge_model, "local")
        self.assertEqual(len(backend.real_calls), 1)

    def test_dual_backend_rubric_then_exact_no_stale_judge_delta(self):
        target = ScriptedCliBackend(model="target-cli")
        optimizer = ScriptedCliBackend(model="opt-judge-cli")
        dual = DualBackend(target, optimizer)

        rubric_task = TaskRecord(
            id="rub-1",
            project="test",
            intent="explain",
            reference_kind="rubric",
            reference="clear explanation",
        )
        r_rubric = replay_one(dual, rubric_task, skill="", memory="")
        self.assertEqual(r_rubric.judge_requests, 1)
        self.assertGreater(r_rubric.judge_tokens, 0)
        self.assertEqual(r_rubric.judge_model, "opt-judge-cli")

        exact_task = TaskRecord(
            id="exact-2",
            project="test",
            intent="give number",
            reference_kind="exact",
            reference="42",
        )
        r_exact = replay_one(dual, exact_task, skill="", memory="")
        self.assertEqual(r_exact.hard, 1.0)
        self.assertGreater(r_exact.tokens, 0)
        self.assertEqual(r_exact.judge_requests, 0)
        self.assertEqual(r_exact.judge_tokens, 0)
        self.assertEqual(r_exact.judge_model, "local")

    def test_cli_backend_judge_cache_hit_counts_zero_requests_and_tokens(self):
        backend = ScriptedCliBackend(model="cli-cache-judge")
        task = TaskRecord(
            id="rub-cache",
            project="test",
            intent="write code",
            reference_kind="rubric",
            reference="clean code",
        )
        first = replay_one(backend, task, skill="s1", memory="")
        second = replay_one(backend, task, skill="s1", memory="")
        self.assertEqual(first.judge_requests, 1)
        self.assertGreater(first.judge_tokens, 0)
        self.assertEqual(second.judge_requests, 0)
        self.assertEqual(second.judge_tokens, 0)
        self.assertEqual(second.judge_model, "cli-cache-judge")
        self.assertEqual(len(backend.real_calls), 2)  # 1 attempt + 1 judge

    def test_consolidate_exact_judge_requests_and_unchanged_gate_fields(self):
        class CountingCliBackend(ScriptedCliBackend):
            def __init__(self) -> None:
                super().__init__(model="counting-judge")
                self.judge_calls = 0

            def _call(self, prompt: str, *, max_tokens: int = 1024) -> str:
                if "strict grader" in prompt.lower() or "rubric" in prompt.lower() or '"score"' in prompt.lower():
                    self.judge_calls += 1
                    return '{"score": 0.5, "reason": "needs work"}'
                if "proposed" in prompt.lower() or "edit" in prompt.lower():
                    return "[]"
                return "attempt output"

        tasks = [
            TaskRecord(
                id="tr1",
                project="test",
                intent="do train task",
                reference_kind="rubric",
                reference="perfect",
                split="train",
            ),
            TaskRecord(
                id="va1",
                project="test",
                intent="do val task",
                reference_kind="rubric",
                reference="perfect",
                split="val",
            ),
        ]
        b1 = CountingCliBackend()
        res1 = consolidate(b1, tasks, skill="", memory="", gate_mode="on", rollouts_k=1)
        self.assertEqual(res1.judge_requests, b1.judge_calls)
        self.assertEqual(res1.accepted, False)
        self.assertEqual(res1.gate_action, "reject")
        self.assertEqual(res1.baseline_score, 0.25)
        self.assertEqual(res1.candidate_score, 0.25)

        b3 = CountingCliBackend()
        res3 = consolidate(b3, tasks, skill="", memory="", gate_mode="on", rollouts_k=3)
        self.assertEqual(res3.judge_requests, b3.judge_calls)
        self.assertEqual(res3.judge_model, "counting-judge")

    def test_openclaw_backend_judge_model_name(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        oc_path = os.path.join(repo_root, "plugins", "openclaw", "skillopt_sleep_openclaw.py")
        spec = importlib.util.spec_from_file_location("oc_mod_test", oc_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        backend = mod.OpenClawDeepSeekBackend(model="deepseek-chat", judge_model="deepseek-v4-pro")
        self.assertEqual(backend.judge_model_name, "deepseek-v4-pro")


if __name__ == "__main__":
    unittest.main()
