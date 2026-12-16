import json
import subprocess

import pytest

from skillopt.model import codex_backend, codex_harness
from skillopt.model.codex_app_server import (
    CodexAppServerPool,
    extract_turn_result,
    format_app_server_trace,
)
from skillopt.model.codex_harness import _extract_codex_cli_usage


def test_extract_turn_result_uses_final_agent_message_and_usage():
    events = [
        {
            "method": "item/agentMessage/delta",
            "params": {"itemId": "msg-1", "delta": "partial"},
        },
        {
            "method": "item/completed",
            "params": {"item": {"type": "agentMessage", "text": "final answer"}},
        },
        {
            "method": "thread/tokenUsage/updated",
            "params": {
                "tokenUsage": {
                    "last": {
                        "inputTokens": 12,
                        "outputTokens": 3,
                        "totalTokens": 15,
                    }
                }
            },
        },
        {
            "method": "turn/completed",
            "params": {"turn": {"status": "completed", "error": None}},
        },
    ]

    text, usage = extract_turn_result(events)

    assert text == "final answer"
    assert usage == {
        "prompt_tokens": 12,
        "completion_tokens": 3,
        "total_tokens": 15,
    }


def test_extract_turn_result_falls_back_to_streamed_delta():
    events = [
        {
            "method": "item/agentMessage/delta",
            "params": {"itemId": "msg-1", "delta": "OK"},
        },
        {
            "method": "turn/completed",
            "params": {"turn": {"status": "completed", "error": None}},
        },
    ]

    text, usage = extract_turn_result(events)

    assert text == "OK"
    assert usage["total_tokens"] == 0


def test_app_server_trace_preserves_tool_and_reasoning_items():
    events = [
        {
            "method": "item/completed",
            "params": {
                "item": {
                    "type": "reasoning",
                    "id": "r1",
                    "summary": ["Inspect the workspace"],
                }
            },
        },
        {
            "method": "item/completed",
            "params": {
                "item": {
                    "type": "commandExecution",
                    "id": "c1",
                    "command": "Get-Content task.md",
                    "status": "completed",
                    "exitCode": 0,
                    "aggregatedOutput": "question text",
                }
            },
        },
        {
            "method": "item/completed",
            "params": {
                "item": {
                    "type": "agentMessage",
                    "id": "m1",
                    "text": "<answer>OK</answer>",
                }
            },
        },
    ]

    trace = format_app_server_trace(
        events,
        prompt="Read task.md and answer.",
        usage={"total_tokens": 7},
        sandbox="read-only",
        effort="low",
    )

    assert "sandbox: read-only" in trace
    assert "exec\nGet-Content task.md\nsucceeded" in trace
    assert "tokens used\n7" in trace
    assert len(codex_harness.parse_codex_raw(trace)["steps"]) >= 3
    assert "- read task.md: success" in codex_harness._build_codex_trace_summary(
        trace,
        "<answer>OK</answer>",
    )


class _FakeWorker:
    instances = 0

    def __init__(self):
        type(self).instances += 1
        self.calls = []
        self.closed = False

    def run_turn(self, **kwargs):
        self.calls.append(kwargs)
        return f"reply-{len(self.calls)}", {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }

    def healthy(self):
        return not self.closed

    def close(self):
        self.closed = True


def test_app_server_pool_reuses_idle_worker():
    _FakeWorker.instances = 0
    pool = CodexAppServerPool(size=1, worker_factory=_FakeWorker)

    first, _ = pool.run_turn(model="test", prompt="one")
    second, _ = pool.run_turn(model="test", prompt="two")

    assert (first, second) == ("reply-1", "reply-2")
    assert _FakeWorker.instances == 1
    pool.close()


def test_codex_backend_uses_persistent_worker_when_enabled(monkeypatch):
    monkeypatch.setattr(
        codex_backend,
        "get_codex_exec_config",
        lambda: {
            "path": "codex",
            "sandbox": "read-only",
            "profile": "",
            "reasoning_effort": "low",
            "app_server": True,
        },
    )

    def fake_app_turn(**kwargs):
        assert kwargs["prompt"] == "hello"
        return "OK", {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}

    monkeypatch.setattr(
        "skillopt.model.codex_app_server.run_codex_app_turn",
        fake_app_turn,
    )
    text, usage = codex_backend._run_codex_exec(
        model="test-model",
        prompt="hello",
        attachments=[],
        output_schema=None,
        timeout=10,
    )

    assert text == "OK"
    assert usage["total_tokens"] == 2


def test_codex_harness_uses_app_server_thread_for_target_workspace(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        codex_harness,
        "get_codex_exec_config",
        lambda: {
            "path": "codex",
            "sandbox": "read-only",
            "profile": "",
            "reasoning_effort": "low",
            "app_server": True,
        },
    )
    calls = []

    def fake_app_turn(**kwargs):
        calls.append(kwargs)
        return (
            "<answer>OK</answer>",
            {
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "total_tokens": 5,
            },
            "sandbox: read-only\nexec\nGet-Content task.md\nsucceeded\ntokens used\n5",
        )

    monkeypatch.setattr(
        "skillopt.model.codex_app_server.run_codex_app_turn",
        fake_app_turn,
    )
    monkeypatch.setattr(codex_backend.tracker, "record", lambda *_args: None)

    response, raw = codex_harness._run_codex_cli_exec(
        work_dir=str(tmp_path),
        prompt="answer the question",
        model="test-model",
        timeout=10,
    )

    assert response == "<answer>OK</answer>"
    assert calls[0]["cwd"] == str(tmp_path)
    assert calls[0]["worker_cwd"]
    assert calls[0]["include_trace"] is True
    assert "Get-Content task.md" in raw


def test_codex_app_server_exhausted_timeout_does_not_run_cli_fallback(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        codex_harness,
        "get_codex_exec_config",
        lambda: {
            "path": "codex",
            "sandbox": "read-only",
            "profile": "",
            "reasoning_effort": "low",
            "app_server": True,
        },
    )
    monkeypatch.setattr(
        "skillopt.model.codex_app_server.run_codex_app_turn",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("app-server failed")),
    )
    monkeypatch.setattr(codex_harness.time, "monotonic", iter([100.0, 110.0]).__next__)
    fallback_calls = []
    monkeypatch.setattr(
        codex_harness,
        "run_with_file_capture",
        lambda *args, **kwargs: fallback_calls.append((args, kwargs)),
    )

    with pytest.raises(subprocess.TimeoutExpired):
        codex_harness._run_codex_cli_exec(
            work_dir=str(tmp_path),
            prompt="answer",
            model="test-model",
            timeout=10,
        )

    assert fallback_calls == []


def test_codex_cli_fallback_uses_remaining_app_server_deadline(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        codex_harness,
        "get_codex_exec_config",
        lambda: {
            "path": "codex",
            "sandbox": "read-only",
            "profile": "",
            "reasoning_effort": "low",
            "app_server": True,
        },
    )
    monkeypatch.setattr(
        "skillopt.model.codex_app_server.run_codex_app_turn",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("app-server failed")),
    )
    monkeypatch.setattr(codex_harness.time, "monotonic", iter([100.0, 103.0]).__next__)
    fallback_timeouts = []

    def fake_capture(command, **kwargs):
        fallback_timeouts.append(kwargs["timeout"])
        output_path = command[command.index("--output-last-message") + 1]
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write("<answer>CLI</answer>")
        return 0, json.dumps({"type": "turn.completed", "usage": {}}) + "\n", ""

    monkeypatch.setattr(codex_harness, "run_with_file_capture", fake_capture)
    monkeypatch.setattr(codex_backend.tracker, "record", lambda *_args: None)

    with pytest.warns(RuntimeWarning, match="falling back to codex exec"):
        response, _raw = codex_harness._run_codex_cli_exec(
            work_dir=str(tmp_path),
            prompt="answer",
            model="test-model",
            timeout=10,
        )

    assert response == "<answer>CLI</answer>"
    assert fallback_timeouts == [7.0]


def test_cli_target_records_reported_turn_usage(monkeypatch, tmp_path):
    monkeypatch.setattr(
        codex_harness,
        "get_codex_exec_config",
        lambda: {
            "path": "codex",
            "sandbox": "read-only",
            "profile": "",
            "reasoning_effort": "low",
            "app_server": False,
        },
    )
    recorded = []
    monkeypatch.setattr(
        codex_backend.tracker,
        "record",
        lambda stage, prompt_tokens, completion_tokens: recorded.append(
            (stage, prompt_tokens, completion_tokens)
        ),
    )

    def fake_capture(command, **_kwargs):
        output_path = command[command.index("--output-last-message") + 1]
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write("<answer>OK</answer>")
        return (
            0,
            json.dumps(
                {
                    "type": "turn.completed",
                    "usage": {"input_tokens": 11, "output_tokens": 4},
                }
            )
            + "\n",
            "",
        )

    monkeypatch.setattr(codex_harness, "run_with_file_capture", fake_capture)

    response, raw = codex_harness._run_codex_cli_exec(
        work_dir=str(tmp_path),
        prompt="answer",
        model="test-model",
        timeout=10,
    )

    assert response == "<answer>OK</answer>"
    assert "tokens used\n15" in raw
    assert "\ncodex\n<answer>OK</answer>" in raw
    assert recorded == [("rollout", 11, 4)]


def test_cli_target_usage_falls_back_to_text_total():
    usage = _extract_codex_cli_usage("codex\n<answer>OK</answer>\ntokens used\n36,408\n")

    assert usage == {
        "prompt_tokens": 0,
        "completion_tokens": 36408,
        "total_tokens": 36408,
    }
