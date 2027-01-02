import io
import json
import queue
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import pytest

from skillopt.model import codex_app_server, codex_backend, codex_harness
from skillopt.model.codex_app_server import (
    CodexAppServerPool,
    CodexAppServerTurnStartedError,
    CodexAppServerWorker,
    UnsupportedCodexAppServerVersion,
    extract_turn_result,
    format_app_server_trace,
)

_FIXTURE_DIR = (
    Path(__file__).parent / "fixtures" / "codex_app_server" / "0.147.0"
)


def _config(*, app_server=True):
    return {
        "path": "codex",
        "sandbox": "read-only",
        "profile": "",
        "reasoning_effort": "low",
        "app_server": app_server,
        "app_server_workers": 4,
        "network_access": False,
        "web_search": False,
        "approval_policy": "never",
    }


def _usage(prompt=1, completion=1):
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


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


def test_turn_usage_and_trace_use_total_requests_and_cli_token_basis():
    events = [
        {
            "method": "item/completed",
            "params": {"item": {"type": "agentMessage", "text": "OK"}},
        },
        {
            "method": "thread/tokenUsage/updated",
            "params": {
                "tokenUsage": {
                    "total": {
                        "inputTokens": 2500,
                        "cachedInputTokens": 1500,
                        "outputTokens": 30,
                        "totalTokens": 2530,
                    },
                    "last": {
                        "inputTokens": 1000,
                        "cachedInputTokens": 500,
                        "outputTokens": 20,
                        "totalTokens": 1020,
                    },
                }
            },
        },
        {
            "method": "turn/completed",
            "params": {"turn": {"status": "completed", "error": None}},
        },
    ]

    text, usage = extract_turn_result(events)
    trace = format_app_server_trace(
        events,
        prompt="hello",
        usage=usage,
        sandbox="read-only",
        effort="low",
    )

    assert text == "OK"
    assert usage == {
        "prompt_tokens": 2500,
        "completion_tokens": 30,
        "total_tokens": 2530,
    }
    assert "tokens used\n1,030" in trace


@pytest.mark.parametrize("status", ["failed", "interrupted", "inProgress", "other"])
def test_extract_turn_result_rejects_non_completed_turn(status):
    events = [
        {
            "method": "item/completed",
            "params": {"item": {"type": "agentMessage", "text": "partial"}},
        },
        {
            "method": "turn/completed",
            "params": {
                "turn": {
                    "status": status,
                    "error": {"message": "turn failed"},
                }
            },
        },
    ]

    with pytest.raises(RuntimeError):
        extract_turn_result(events)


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
                    "type": "plan",
                    "id": "p1",
                    "text": "Search for the current protocol",
                }
            },
        },
        {
            "method": "item/completed",
            "params": {
                "item": {
                    "type": "webSearch",
                    "id": "w1",
                    "query": "SkillOpt paper",
                    "results": [{"title": "SkillOpt"}],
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
        {
            "method": "thread/tokenUsage/updated",
            "params": {
                "tokenUsage": {
                    "total": {
                        "inputTokens": 12,
                        "cachedInputTokens": 5,
                        "outputTokens": 3,
                        "totalTokens": 15,
                    }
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
    assert "[plan]\nSearch for the current protocol" in trace
    assert "web_search: SkillOpt paper" in trace
    assert "tokens used\n10" in trace
    assert len(codex_harness.parse_codex_raw(trace)["steps"]) >= 5
    assert "- read task.md: success" in codex_harness._build_codex_trace_summary(
        trace,
        "<answer>OK</answer>",
    )


def test_codex_cli_version_parser_and_pinned_envelope(monkeypatch):
    assert codex_app_server._parse_cli_version("codex-cli 0.147.0") == (
        0,
        147,
        0,
    )
    assert codex_app_server._parse_cli_version("codex 0.147.0\nwarning") == (
        0,
        147,
        0,
    )
    for output in (
        "acme-codex build (codex-core 0.147.0)",
        "codex-cli 0.147.0-alpha.3",
        "codex-cli 0.147.0 extra",
        "\ncodex-cli 0.147.0",
    ):
        assert codex_app_server._parse_cli_version(output) is None
    monkeypatch.setattr(
        codex_app_server,
        "_read_codex_cli_version",
        lambda _path, *, timeout: (0, 147, 0),
    )
    assert codex_app_server._validate_codex_cli_version(
        "codex",
        timeout=1.0,
    ) == (0, 147, 0)

    monkeypatch.setattr(
        codex_app_server,
        "_read_codex_cli_version",
        lambda _path, *, timeout: (0, 148, 0),
    )
    with pytest.raises(UnsupportedCodexAppServerVersion):
        codex_app_server._validate_codex_cli_version("codex", timeout=1.0)


def test_pinned_protocol_fixtures_match_codex_0147_contract():
    fixture_names = {
        "initialize_and_thread_start.json",
        "completed_turn.json",
        "interrupted_turn.json",
        "server_request.json",
        "worker_loss.json",
        "close.json",
        "deadline_fallback.json",
    }
    fixtures = {
        name: json.loads((_FIXTURE_DIR / name).read_text(encoding="utf-8"))
        for name in fixture_names
    }

    assert {
        fixture["codex_cli_version"] for fixture in fixtures.values()
    } == {"0.147.0"}

    completed = fixtures["completed_turn.json"]
    assert "recorded from codex-cli 0.147.0 app-server --stdio" in completed[
        "capture"
    ]
    text, usage = extract_turn_result(completed["notifications"])
    assert text == "OK"
    assert usage["total_tokens"] == 16314
    completed_trace = format_app_server_trace(
        completed["notifications"],
        prompt="hello",
        usage=usage,
        sandbox="read-only",
        effort="low",
    )
    assert "tokens used\n186" in completed_trace

    interrupted = fixtures["interrupted_turn.json"]
    assert interrupted["interrupt_request"]["method"] == "turn/interrupt"
    assert interrupted["interrupt_request"]["id"] == 4
    with pytest.raises(RuntimeError, match="interrupted"):
        extract_turn_result(interrupted["notifications"])
    partial_trace = format_app_server_trace(
        interrupted["notifications"],
        prompt="hello",
        usage={"total_tokens": 0},
        sandbox="read-only",
        effort="low",
    )
    assert "[reasoning]\nWe" in partial_trace

    initialize = fixtures["initialize_and_thread_start.json"]
    assert "0.147.0" in initialize["initialize"]["messages"][0]["result"][
        "userAgent"
    ]
    thread_messages = initialize["thread_start"]["messages"]
    assert thread_messages[0]["method"] == "remoteControl/status/changed"
    assert thread_messages[-1]["result"]["thread"]["cliVersion"] == "0.147.0"


def test_app_server_version_failure_happens_before_pool_use(monkeypatch):
    probe_timeouts = []

    def missing_version(_path, *, timeout):
        probe_timeouts.append(timeout)
        return None

    monkeypatch.setattr(
        codex_app_server,
        "_read_codex_cli_version",
        missing_version,
    )
    monkeypatch.setattr(
        codex_app_server,
        "_get_pool",
        lambda *_args, **_kwargs: pytest.fail("pool must not be entered"),
    )
    monkeypatch.setattr(
        "skillopt.model.backend_config.get_codex_exec_config",
        lambda: _config(),
    )

    with pytest.raises(UnsupportedCodexAppServerVersion):
        codex_app_server.run_codex_app_turn(
            model="test",
            prompt="hello",
            attachments=[],
            output_schema=None,
            effort="low",
            timeout=0.2,
            cwd=".",
        )

    assert len(probe_timeouts) == 1
    assert 0 < probe_timeouts[0] <= 0.2


class _FakeWorker:
    instances = 0

    def __init__(self):
        type(self).instances += 1
        self.calls = []
        self.closed = False

    def run_turn(self, **kwargs):
        self.calls.append(kwargs)
        return f"reply-{len(self.calls)}", _usage()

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


class _OneUseWorker(_FakeWorker):
    def reusable(self):
        return False


def test_app_server_pool_recycles_non_reusable_worker():
    _OneUseWorker.instances = 0
    pool = CodexAppServerPool(size=1, worker_factory=_OneUseWorker)

    pool.run_turn(model="test", prompt="one")
    pool.run_turn(model="test", prompt="two")

    assert _OneUseWorker.instances == 2
    pool.close()


class _FailFirstWorker:
    instances = 0
    first_started = threading.Event()
    release_first = threading.Event()

    def __init__(self):
        type(self).instances += 1
        self.instance = type(self).instances
        self.closed = False

    def run_turn(self, **_kwargs):
        if self.instance == 1:
            type(self).first_started.set()
            assert type(self).release_first.wait(2)
            raise RuntimeError("first worker failed")
        return "replacement", _usage()

    def healthy(self):
        return not self.closed

    def close(self):
        self.closed = True


def test_pool_failure_wakes_waiter_and_replaces_worker():
    _FailFirstWorker.instances = 0
    _FailFirstWorker.first_started = threading.Event()
    _FailFirstWorker.release_first = threading.Event()
    pool = CodexAppServerPool(size=1, worker_factory=_FailFirstWorker)
    outcomes = []

    def run(label):
        try:
            outcomes.append((label, pool.run_turn(model="test", prompt=label)[0]))
        except Exception as exc:  # pragma: no cover - asserted below
            outcomes.append((label, f"error:{type(exc).__name__}"))

    first = threading.Thread(target=run, args=("first",))
    second = threading.Thread(target=run, args=("second",))
    first.start()
    assert _FailFirstWorker.first_started.wait(1)
    second.start()
    time.sleep(0.05)
    _FailFirstWorker.release_first.set()
    first.join(2)
    second.join(2)

    assert not first.is_alive()
    assert not second.is_alive()
    assert ("second", "replacement") in outcomes
    assert _FailFirstWorker.instances == 2
    pool.close()


class _FailWithCloseError:
    def __init__(self):
        self.closed = False
        self.close_attempts = 0

    def run_turn(self, **_kwargs):
        raise RuntimeError("turn failed")

    def healthy(self):
        return not self.closed

    def close(self):
        self.close_attempts += 1
        if self.close_attempts == 1:
            raise RuntimeError("close failed")
        self.closed = True


def test_pool_cleanup_error_keeps_worker_tracked_until_close_retry():
    pool = CodexAppServerPool(size=1, worker_factory=_FailWithCloseError)

    with pytest.raises(RuntimeError, match="turn failed"):
        pool.run_turn(model="test", prompt="hello")

    assert pool._created == 1
    assert len(pool._orphaned) == 1
    worker = pool._orphaned[0]
    assert not worker.closed
    assert worker.close_attempts == 1

    pool.close()

    assert worker.closed
    assert worker.close_attempts == 2
    assert pool._orphaned == []


class _SlowCloseCodexWorker(CodexAppServerWorker):
    last = None

    def __init__(self):
        type(self).last = self
        self.close_calls = []
        self.closed = False

    def run_turn(self, **_kwargs):
        time.sleep(0.03)
        raise RuntimeError("turn failed before deadline")

    def healthy(self):
        return not self.closed

    def close(self, *, force=False, deadline=None):
        self.close_calls.append((force, deadline))
        self.closed = True


def test_pool_discard_passes_deadline_to_worker_close():
    pool = CodexAppServerPool(size=1, worker_factory=_SlowCloseCodexWorker)
    started = time.monotonic()

    with pytest.raises(RuntimeError, match="turn failed before deadline"):
        pool.run_turn(model="test", prompt="hello", timeout=0.2)

    worker = _SlowCloseCodexWorker.last
    assert len(worker.close_calls) == 1
    force, deadline = worker.close_calls[0]
    assert force is False
    assert deadline is not None
    assert started + 0.19 < deadline <= started + 0.21
    assert pool._created == 0


class _BlockingWorker:
    entered = threading.Event()
    release = threading.Event()

    def __init__(self):
        self.closed = False

    def run_turn(self, **_kwargs):
        type(self).entered.set()
        assert type(self).release.wait(2)
        return "done", _usage()

    def healthy(self):
        return not self.closed

    def close(self):
        self.closed = True


def test_pool_wait_counts_against_the_call_deadline():
    _BlockingWorker.entered = threading.Event()
    _BlockingWorker.release = threading.Event()
    pool = CodexAppServerPool(size=1, worker_factory=_BlockingWorker)
    first = threading.Thread(
        target=pool.run_turn,
        kwargs={"model": "test", "prompt": "first", "timeout": 2},
    )
    first.start()
    assert _BlockingWorker.entered.wait(1)

    with pytest.raises(TimeoutError):
        pool.run_turn(model="test", prompt="second", timeout=0.05)

    _BlockingWorker.release.set()
    first.join(2)
    assert not first.is_alive()
    pool.close()


def _bare_worker(messages):
    worker = object.__new__(CodexAppServerWorker)
    worker._messages = queue.Queue()
    for message in messages:
        worker._messages.put(message)
    worker._pending = deque()
    worker._stderr = deque()
    worker._faulted = False
    worker._write_blocked = False
    worker._next_id = 1
    worker._completed_turns = 0
    worker.cwd = "."
    worker.writes = []
    worker._write = worker.writes.append
    return worker


def test_worker_declines_server_requests_while_waiting_for_response():
    worker = _bare_worker(
        [
            {
                "id": 1,
                "method": "item/commandExecution/requestApproval",
                "params": {},
            },
            {
                "id": 1,
                "result": {"thread": {"id": "thread-1"}},
            },
        ]
    )

    thread_id = worker.start_thread(
        model="test",
        deadline=time.monotonic() + 1,
    )

    assert thread_id == "thread-1"
    assert {"id": 1, "result": {"decision": "decline"}} in worker.writes


def test_worker_server_request_fixture_matches_decline_response():
    fixture = json.loads(
        (_FIXTURE_DIR / "server_request.json").read_text(encoding="utf-8")
    )
    worker = _bare_worker([])

    worker._answer_server_request(fixture["request"])

    assert worker.writes == [fixture["expected_response"]]


def test_worker_marks_turn_started_once_request_was_written():
    worker = _bare_worker(
        [
            {
                "id": 1,
                "result": {"thread": {"id": "thread-1"}},
            },
            None,
        ]
    )

    with pytest.raises(CodexAppServerTurnStartedError, match="exited unexpectedly"):
        worker.run_turn_with_trace(
            model="test",
            prompt="hello",
            timeout=1,
        )

    assert [item.get("method") for item in worker.writes] == [
        "thread/start",
        "turn/start",
    ]


def test_worker_uses_one_deadline_for_thread_turn_and_events():
    worker = _bare_worker(
        [
            {
                "id": 1,
                "result": {"thread": {"id": "thread-1"}},
            },
            {
                "id": 2,
                "result": {"turn": {"id": "turn-1"}},
            },
        ]
    )
    started = time.monotonic()

    with pytest.raises(CodexAppServerTurnStartedError):
        worker.run_turn_with_trace(
            model="test",
            prompt="hello",
            timeout=0.08,
        )

    elapsed = time.monotonic() - started
    assert elapsed < 0.5
    interrupt = next(
        item for item in worker.writes if item.get("method") == "turn/interrupt"
    )
    assert interrupt["id"] == 3


def test_worker_interrupted_turn_carries_partial_trace():
    worker = _bare_worker(
        [
            {
                "id": 1,
                "result": {"thread": {"id": "thread-1"}},
            },
            {
                "id": 2,
                "result": {"turn": {"id": "turn-1"}},
            },
            {
                "method": "item/reasoning/textDelta",
                "params": {
                    "threadId": "thread-1",
                    "turnId": "turn-1",
                    "itemId": "reasoning-1",
                    "delta": "partial thought",
                },
            },
            {
                "method": "item/agentMessage/delta",
                "params": {
                    "threadId": "thread-1",
                    "turnId": "turn-1",
                    "itemId": "message-1",
                    "delta": "partial ",
                },
            },
            {
                "method": "item/agentMessage/delta",
                "params": {
                    "threadId": "thread-1",
                    "turnId": "turn-1",
                    "itemId": "message-1",
                    "delta": "answer",
                },
            },
            {
                "method": "turn/completed",
                "params": {
                    "threadId": "thread-1",
                    "turn": {
                        "id": "turn-1",
                        "status": "interrupted",
                        "error": None,
                    },
                },
            },
        ]
    )

    with pytest.raises(CodexAppServerTurnStartedError, match="interrupted") as exc_info:
        worker.run_turn_with_trace(
            model="test",
            prompt="hello",
            timeout=1,
            sandbox="read-only",
            effort="low",
        )

    assert "partial answer" in exc_info.value.partial_trace
    assert "[reasoning]\npartial thought" in exc_info.value.partial_trace


def test_worker_keeps_events_received_before_turn_start_response():
    worker = _bare_worker(
        [
            {
                "id": 1,
                "result": {"thread": {"id": "thread-1"}},
            },
            {
                "method": "item/agentMessage/delta",
                "params": {
                    "threadId": "thread-1",
                    "turnId": "turn-1",
                    "itemId": "message-1",
                    "delta": "early answer",
                },
            },
            None,
        ]
    )

    with pytest.raises(CodexAppServerTurnStartedError) as exc_info:
        worker.run_turn_with_trace(
            model="test",
            prompt="hello",
            timeout=1,
        )

    assert "early answer" in exc_info.value.partial_trace


def test_worker_counts_completed_turns_for_bounded_reuse():
    worker = _bare_worker(
        [
            {
                "id": 1,
                "result": {"thread": {"id": "thread-1"}},
            },
            {
                "id": 2,
                "result": {"turn": {"id": "turn-1"}},
            },
            {
                "method": "item/completed",
                "params": {
                    "threadId": "thread-1",
                    "turnId": "turn-1",
                    "item": {
                        "type": "agentMessage",
                        "id": "message-1",
                        "text": "OK",
                    },
                },
            },
            {
                "method": "turn/completed",
                "params": {
                    "threadId": "thread-1",
                    "turn": {
                        "id": "turn-1",
                        "status": "completed",
                        "error": None,
                    },
                },
            },
        ]
    )

    text, _usage_info, trace = worker.run_turn_with_trace(
        model="test",
        prompt="hello",
        timeout=1,
    )

    assert text == "OK"
    assert "OK" in trace
    assert worker._completed_turns == 1


def test_worker_run_turn_skips_trace_formatting(monkeypatch):
    worker = _bare_worker(
        [
            {
                "id": 1,
                "result": {"thread": {"id": "thread-1"}},
            },
            {
                "id": 2,
                "result": {"turn": {"id": "turn-1"}},
            },
            {
                "method": "item/completed",
                "params": {
                    "threadId": "thread-1",
                    "turnId": "turn-1",
                    "item": {
                        "type": "agentMessage",
                        "id": "message-1",
                        "text": "OK",
                    },
                },
            },
            {
                "method": "turn/completed",
                "params": {
                    "threadId": "thread-1",
                    "turn": {
                        "id": "turn-1",
                        "status": "completed",
                        "error": None,
                    },
                },
            },
        ]
    )
    monkeypatch.setattr(
        codex_app_server,
        "format_app_server_trace",
        lambda *_args, **_kwargs: pytest.fail("trace was formatted"),
    )

    text, _usage_info = worker.run_turn(
        model="test",
        prompt="hello",
        timeout=1,
    )

    assert text == "OK"


def test_worker_stops_reusing_after_turn_limit(monkeypatch):
    worker = _bare_worker([])
    monkeypatch.setattr(codex_app_server, "_MAX_TURNS_PER_WORKER", 2)
    worker._completed_turns = 1
    assert worker.reusable()
    worker._completed_turns = 2
    assert not worker.reusable()


class _FakeProcess:
    def __init__(self):
        self.stdin = io.StringIO()
        self.stdout = io.StringIO("")
        self.stderr = io.StringIO("")
        self.terminated = False
        self._returncode = None

    def poll(self):
        return self._returncode

    def terminate(self):
        self.terminated = True
        self._returncode = 1

    def wait(self, timeout=None):
        self._returncode = 1
        return 1

    def kill(self):
        self._returncode = -9


class _IgnoringTerminateProcess(_FakeProcess):
    def __init__(self):
        super().__init__()
        self.killed = False
        self.wait_timeouts = []

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        if self._returncode is None:
            raise subprocess.TimeoutExpired("fake-app-server", timeout)
        return self._returncode

    def kill(self):
        self.killed = True
        self._returncode = -9


class _BlockingStdout:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.closed = False
        self.closed_while_reading = False

    def __iter__(self):
        return self

    def __next__(self):
        self.entered.set()
        self.release.wait(2)
        raise StopIteration

    def close(self):
        if self.entered.is_set() and not self.release.is_set():
            self.closed_while_reading = True
        self.closed = True


def test_worker_terminates_process_when_initialize_fails(monkeypatch):
    process = _FakeProcess()
    monkeypatch.setattr(
        codex_app_server.subprocess,
        "Popen",
        lambda *_args, **_kwargs: process,
    )

    with pytest.raises(RuntimeError):
        CodexAppServerWorker(
            command=["fake-codex", "app-server", "--stdio"],
            cwd=".",
            startup_timeout=0.1,
        )

    assert process.terminated
    assert process.stdin.closed


def test_worker_does_not_close_stdout_while_reader_thread_is_active(monkeypatch):
    process = _IgnoringTerminateProcess()
    process.stdout = _BlockingStdout()
    monkeypatch.setattr(
        codex_app_server.subprocess,
        "Popen",
        lambda *_args, **_kwargs: process,
    )

    start = time.monotonic()
    with pytest.raises(TimeoutError):
        CodexAppServerWorker(
            command=["fake-codex", "app-server", "--stdio"],
            cwd=".",
            startup_timeout=0.05,
        )
    elapsed = time.monotonic() - start

    assert process.terminated
    assert process.killed
    assert process.stdout.entered.is_set()
    assert not process.stdout.closed_while_reading
    assert elapsed < 0.25
    assert all(
        timeout is not None and timeout <= 0.1
        for timeout in process.wait_timeouts
    )
    process.stdout.release.set()


def test_worker_close_caps_wait_even_when_deadline_is_far():
    process = _IgnoringTerminateProcess()
    worker = object.__new__(CodexAppServerWorker)
    worker._process = process
    worker._faulted = False
    worker._write_blocked = False

    worker.close(deadline=time.monotonic() + 100)

    assert process.wait_timeouts == [2.0]


def test_worker_write_by_times_out_when_server_stops_reading():
    release = threading.Event()
    entered = threading.Event()
    calls = []
    worker = _bare_worker([])

    def blocked_write(_payload):
        calls.append(_payload)
        entered.set()
        release.wait(2)

    worker._write = blocked_write
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="timed out"):
        worker._write_by(started + 0.05, {"method": "turn/start"})
    with pytest.raises(TimeoutError, match="timed out"):
        worker._write_by(time.monotonic() + 0.05, {"method": "turn/interrupt"})

    assert entered.is_set()
    assert time.monotonic() - started < 0.5
    assert worker._write_blocked
    assert len(calls) == 1
    release.set()


def test_worker_close_skips_blocked_stdin_close():
    process = _FakeProcess()
    worker = object.__new__(CodexAppServerWorker)
    worker._process = process
    worker._faulted = False
    worker._write_blocked = True

    worker.close()

    assert process.terminated
    assert not process.stdin.closed


def test_codex_backend_uses_persistent_worker_when_enabled(monkeypatch):
    monkeypatch.setattr(
        codex_backend,
        "get_codex_exec_config",
        lambda: _config(),
    )

    def fake_app_turn(**kwargs):
        assert kwargs["prompt"] == "hello"
        return "OK", _usage()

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


def test_optimizer_does_not_fallback_after_app_server_turn_started(monkeypatch):
    monkeypatch.delenv("CODEX_PROFILE", raising=False)
    monkeypatch.setattr(
        codex_backend,
        "get_codex_exec_config",
        lambda: _config(),
    )
    monkeypatch.setattr(
        "skillopt.model.codex_app_server.run_codex_app_turn",
        lambda **_kwargs: (_ for _ in ()).throw(
            CodexAppServerTurnStartedError("turn failed after start")
        ),
    )
    monkeypatch.setattr(
        codex_backend,
        "run_with_file_capture",
        lambda *_args, **_kwargs: pytest.fail("optimizer replayed the turn"),
    )

    with pytest.raises(CodexAppServerTurnStartedError):
        codex_backend._run_codex_exec(
            model="test-model",
            prompt="hello",
            attachments=[],
            output_schema=None,
            timeout=10,
        )


def test_optimizer_does_not_retry_started_app_server_turn(monkeypatch):
    monkeypatch.delenv("CODEX_PROFILE", raising=False)
    monkeypatch.setattr(
        codex_backend,
        "get_codex_exec_config",
        lambda: _config(),
    )
    calls = []

    def fail_after_turn_started(**_kwargs):
        calls.append("turn")
        raise CodexAppServerTurnStartedError("turn failed after start")

    monkeypatch.setattr(
        "skillopt.model.codex_app_server.run_codex_app_turn",
        fail_after_turn_started,
    )
    monkeypatch.setattr(
        codex_backend.time,
        "sleep",
        lambda *_args: pytest.fail("started turn was retried"),
    )

    with pytest.raises(CodexAppServerTurnStartedError, match="turn failed after start"):
        codex_backend.chat_with_model(
            model="test-model",
            system="system",
            user="user",
            retries=3,
            timeout=10,
        )

    assert calls == ["turn"]


def test_optimizer_retries_invalid_app_server_response(monkeypatch):
    monkeypatch.delenv("CODEX_PROFILE", raising=False)
    monkeypatch.setattr(
        codex_backend,
        "get_codex_exec_config",
        lambda: _config(),
    )
    calls = []
    responses = [
        ("not json", _usage()),
        (json.dumps({"content": "OK", "tool_calls": []}), _usage()),
    ]

    def invalid_then_valid(**_kwargs):
        calls.append("turn")
        return responses[len(calls) - 1]

    monkeypatch.setattr(
        "skillopt.model.codex_app_server.run_codex_app_turn",
        invalid_then_valid,
    )
    monkeypatch.setattr(codex_backend.time, "sleep", lambda *_args: None)

    response, _usage_info = codex_backend.chat_messages_with_model(
        model="test-model",
        messages=[{"role": "user", "content": "return JSON"}],
        retries=2,
        return_message=True,
        timeout=10,
    )

    assert response.content == "OK"
    assert calls == ["turn", "turn"]


def test_optimizer_fallback_uses_remaining_app_server_deadline(monkeypatch):
    monkeypatch.delenv("CODEX_PROFILE", raising=False)
    monkeypatch.setattr(
        codex_backend,
        "get_codex_exec_config",
        lambda: _config(),
    )
    monkeypatch.setattr(
        "skillopt.model.codex_app_server.run_codex_app_turn",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("version unsupported")),
    )
    monkeypatch.setattr(
        codex_backend.time,
        "monotonic",
        iter([100.0, 103.0]).__next__,
    )
    timeouts = []

    def fake_capture(command, **kwargs):
        timeouts.append(kwargs["timeout"])
        output_path = command[command.index("--output-last-message") + 1]
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write("OK")
        return (
            0,
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": "OK"},
                }
            )
            + "\n",
            "",
        )

    monkeypatch.setattr(codex_backend, "run_with_file_capture", fake_capture)

    with pytest.warns(RuntimeWarning, match="failed before turn/start was written"):
        text, _usage_info = codex_backend._run_codex_exec(
            model="test-model",
            prompt="hello",
            attachments=[],
            output_schema=None,
            timeout=10,
        )

    assert text == "OK"
    assert timeouts == [7.0]


def test_codex_harness_uses_app_server_thread_for_target_workspace(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        codex_harness,
        "get_codex_exec_config",
        lambda: _config(),
    )
    calls = []

    def fake_app_turn(**kwargs):
        calls.append(kwargs)
        return (
            "<answer>OK</answer>",
            _usage(3, 2),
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
        sandbox="workspace-write",
    )

    assert response == "<answer>OK</answer>"
    assert calls[0]["cwd"] == str(tmp_path)
    assert calls[0]["worker_cwd"]
    assert calls[0]["sandbox"] == "workspace-write"
    assert calls[0]["include_trace"] is True
    assert "Get-Content task.md" in raw


def test_app_server_target_validates_images_before_dispatch(
    monkeypatch,
    tmp_path,
):
    monkeypatch.delenv("CODEX_PROFILE", raising=False)
    monkeypatch.setattr(
        codex_harness,
        "get_codex_exec_config",
        lambda: _config(),
    )
    denied_dir = tmp_path / "officeqa_split"
    denied_dir.mkdir()
    image = denied_dir / "secret.png"
    image.write_bytes(b"image")
    monkeypatch.setattr(
        "skillopt.model.codex_app_server.run_codex_app_turn",
        lambda **_kwargs: pytest.fail("forbidden image reached app-server"),
    )

    with pytest.raises(ValueError, match="Refusing to expose denied data directory"):
        codex_harness._run_codex_cli_exec(
            work_dir=str(tmp_path),
            prompt="inspect",
            model="test-model",
            timeout=10,
            images=[str(image)],
        )


def test_codex_target_persists_partial_app_server_transcript(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        codex_harness,
        "get_codex_exec_config",
        lambda: _config(),
    )
    partial_trace = "sandbox: read-only\ncodex\npartial answer\ntokens used\n3\n"
    monkeypatch.setattr(
        "skillopt.model.codex_app_server.run_codex_app_turn",
        lambda **_kwargs: (_ for _ in ()).throw(
            CodexAppServerTurnStartedError(
                "turn was interrupted",
                partial_trace=partial_trace,
            )
        ),
    )
    monkeypatch.setattr(
        codex_harness,
        "run_with_file_capture",
        lambda *_args, **_kwargs: pytest.fail("CLI fallback replayed the turn"),
    )
    work_dir = tmp_path / "q1" / "codex_exec"
    work_dir.mkdir(parents=True)

    with pytest.raises(CodexAppServerTurnStartedError):
        codex_harness._run_codex_cli_exec(
            work_dir=str(work_dir),
            prompt="answer",
            model="test-model",
            timeout=10,
        )

    assert (tmp_path / "q1" / "codex_raw.txt").read_text(
        encoding="utf-8"
    ) == partial_trace
    summary = (tmp_path / "q1" / "codex_trace_summary.txt").read_text(
        encoding="utf-8"
    )
    assert "Codex Trace Summary" in summary
    assert "- tokens used: 3" in summary


def test_codex_profile_environment_keeps_target_on_cli_path(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("CODEX_PROFILE", "review")
    monkeypatch.setattr(
        codex_harness,
        "get_codex_exec_config",
        lambda: _config(),
    )
    monkeypatch.setattr(
        "skillopt.model.codex_app_server.run_codex_app_turn",
        lambda **_kwargs: pytest.fail("profile should disable app-server"),
    )
    monkeypatch.setattr(
        "skillopt.model.azure_openai.tracker.record",
        lambda *_args: None,
    )

    def fake_capture(command, **_kwargs):
        output_path = command[command.index("--output-last-message") + 1]
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write("<answer>CLI</answer>")
        return 0, "cli trace\n", ""

    monkeypatch.setattr(codex_harness, "run_with_file_capture", fake_capture)

    response, raw = codex_harness._run_codex_cli_exec(
        work_dir=str(tmp_path),
        prompt="answer",
        model="test",
        timeout=10,
    )

    assert response == "<answer>CLI</answer>"
    assert raw == "cli trace\n"


def test_codex_app_server_exhausted_timeout_does_not_run_cli_fallback(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        codex_harness,
        "get_codex_exec_config",
        lambda: _config(),
    )
    monkeypatch.setattr(
        "skillopt.model.codex_app_server.run_codex_app_turn",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("app-server failed")),
    )
    monkeypatch.setattr(
        codex_harness.time,
        "monotonic",
        iter([100.0, 110.0]).__next__,
    )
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
        lambda: _config(),
    )
    monkeypatch.setattr(
        "skillopt.model.codex_app_server.run_codex_app_turn",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("app-server failed")),
    )
    monkeypatch.setattr(
        codex_harness.time,
        "monotonic",
        iter([100.0, 103.0]).__next__,
    )
    fallback_timeouts = []

    def fake_capture(command, **kwargs):
        fallback_timeouts.append(kwargs["timeout"])
        assert "--json" not in command
        output_path = command[command.index("--output-last-message") + 1]
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write("<answer>CLI</answer>")
        return 0, "plain trace\n", ""

    monkeypatch.setattr(codex_harness, "run_with_file_capture", fake_capture)
    monkeypatch.setattr(
        "skillopt.model.azure_openai.tracker.record",
        lambda *_args: None,
    )

    with pytest.warns(
        RuntimeWarning,
        match="failed before turn/start was written; falling back to codex exec",
    ):
        response, raw = codex_harness._run_codex_cli_exec(
            work_dir=str(tmp_path),
            prompt="answer",
            model="test-model",
            timeout=10,
        )

    assert response == "<answer>CLI</answer>"
    assert raw == "plain trace\n"
    assert fallback_timeouts == [7.0]


def test_started_app_server_turn_never_falls_back_to_cli(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        codex_harness,
        "get_codex_exec_config",
        lambda: _config(),
    )
    monkeypatch.setattr(
        "skillopt.model.codex_app_server.run_codex_app_turn",
        lambda **_kwargs: (_ for _ in ()).throw(
            CodexAppServerTurnStartedError("turn was interrupted")
        ),
    )
    monkeypatch.setattr(
        codex_harness,
        "run_with_file_capture",
        lambda *_args, **_kwargs: pytest.fail("CLI fallback replayed the turn"),
    )

    with pytest.raises(CodexAppServerTurnStartedError):
        codex_harness._run_codex_cli_exec(
            work_dir=str(tmp_path),
            prompt="answer",
            model="test-model",
            timeout=10,
        )


def test_cli_default_path_stays_plain_text_and_uses_existing_tracker(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        codex_harness,
        "get_codex_exec_config",
        lambda: _config(app_server=False),
    )
    recorded = []
    commands = []
    monkeypatch.setattr(
        "skillopt.model.azure_openai.tracker.record",
        lambda *args: recorded.append(args),
    )

    def fake_capture(command, **_kwargs):
        commands.append(command)
        output_path = command[command.index("--output-last-message") + 1]
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write("<answer>OK</answer>")
        return 0, "plain transcript\n", ""

    monkeypatch.setattr(codex_harness, "run_with_file_capture", fake_capture)

    response, raw = codex_harness._run_codex_cli_exec(
        work_dir=str(tmp_path),
        prompt="answer",
        model="test-model",
        timeout=10,
    )

    assert response == "<answer>OK</answer>"
    assert raw == "plain transcript\n"
    assert "--json" not in commands[0]
    assert recorded == [("rollout", 0, 0)]


def test_app_server_settings_preserve_none_effort_and_per_call_sandbox(
    monkeypatch,
):
    captured = {}

    class _Pool:
        def run_turn(self, **kwargs):
            captured.update(kwargs)
            return "OK", _usage()

    monkeypatch.setattr(
        codex_app_server,
        "_read_codex_cli_version",
        lambda _path, *, timeout: (0, 147, 0),
    )
    monkeypatch.setattr(
        codex_app_server,
        "_get_pool",
        lambda *_args, **_kwargs: _Pool(),
    )
    monkeypatch.setattr(
        "skillopt.model.backend_config.get_codex_exec_config",
        lambda: _config(),
    )

    codex_app_server.run_codex_app_turn(
        model="test",
        prompt="hello",
        attachments=[],
        output_schema=None,
        effort="none",
        timeout=10,
        cwd=".",
        sandbox="workspace-write",
    )

    assert captured["effort"] == "none"
    assert captured["sandbox"] == "workspace-write"
