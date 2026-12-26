"""JSON Lines must be split at newlines only.

`str.splitlines()` also splits at U+0085, U+2028 and U+2029. JSON allows these
characters unescaped in a string, and Node.js and Rust CLIs print them that way.
One of them in an answer cut the event in two, neither half was valid JSON, and
the whole answer was lost.
"""
from __future__ import annotations

import json
import subprocess

import pytest

from skillopt.datasets.base import _load_json_or_jsonl
from skillopt.envs.searchqa.dataloader import _load_items
from skillopt.model import claude_backend, codex_backend, codex_harness, copilot_backend
from skillopt.utils import json_utils
from skillopt_sleep.backend import CopilotCliBackend, CursorCliBackend, _parse_opencode_jsonl_events

ANSWER = "first\x85second\u2028third\u2029fourth"


def _jsonl(*records: dict) -> str:
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)


def _fake_cli(monkeypatch, module, *events: dict) -> None:
    """Make every subprocess of ``module`` print ``events``."""
    def run(cmd, **_kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=_jsonl(*events), stderr="")

    monkeypatch.setattr(module.subprocess, "run", run)


def test_jsonl_lines():
    assert json_utils.jsonl_lines(f' {{"a": "{ANSWER}"}} \r\n\n{{"b": 1}}') == [f'{{"a": "{ANSWER}"}}', '{"b": 1}']
    assert json_utils.jsonl_lines("") == json_utils.jsonl_lines(None) == []


@pytest.mark.parametrize("load", [_load_json_or_jsonl, _load_items])
def test_dataset_items(tmp_path, load):
    items = [{"id": 1, "question": ANSWER}, {"id": 2, "question": "plain"}]
    path = tmp_path / "items.jsonl"
    path.write_text(_jsonl(*items), encoding="utf-8")

    assert load(str(path)) == items


def test_claude_chat(monkeypatch):
    _fake_cli(monkeypatch, claude_backend, {"type": "system"}, {"type": "result", "result": ANSWER})

    text, _usage = claude_backend.chat_target("system", "user", retries=1)

    assert text == ANSWER


def test_claude_code_exec_chat(monkeypatch):
    _fake_cli(monkeypatch, codex_harness, {"type": "system"}, {"type": "result", "result": ANSWER})

    text, _usage = codex_harness._run_claude_code_cli_chat_exec(system="", prompt="p", model="", timeout=5)

    assert text == ANSWER


def test_codex(monkeypatch):
    _fake_cli(
        monkeypatch,
        codex_backend,
        {"type": "item.completed", "item": {"type": "agent_message", "text": ANSWER}},
        {"type": "turn.completed", "usage": {"input_tokens": 3, "output_tokens": 4}},
    )

    text, usage = codex_backend.chat_target("system", "user", retries=1)

    assert text == ANSWER
    assert usage["total_tokens"] == 7


def test_codex_error():
    stdout = _jsonl({"type": "turn.failed", "error": {"message": ANSWER}})

    assert codex_backend._extract_error(stdout, "") == ANSWER


@pytest.mark.parametrize(
    "parse", [copilot_backend.parse_copilot_jsonl, CopilotCliBackend._parse_jsonl_response]
)
def test_copilot(parse):
    assert parse(_jsonl({"type": "assistant.message", "data": {"content": ANSWER}})) == ANSWER


def test_cursor():
    raw = _jsonl({"type": "system", "subtype": "init"}, {"type": "result", "result": ANSWER})

    assert codex_harness._parse_cursor_terminal(raw) == (ANSWER, "")
    assert CursorCliBackend._terminal_result(raw) == {"type": "result", "result": ANSWER}


def test_cursor_returns_the_last_result():
    # an earlier result must not stand in for a later one that was cut in two
    raw = _jsonl({"type": "result", "result": "earlier"}, {"type": "result", "result": ANSWER})

    assert codex_harness._parse_cursor_terminal(raw) == (ANSWER, "")
    assert CursorCliBackend._terminal_result(raw) == {"type": "result", "result": ANSWER}


def test_cursor_trace():
    event = {"type": "system", "subtype": "init", "model": ANSWER}

    assert json.loads(codex_harness._sanitize_cursor_trace(_jsonl(event))) == event
    assert f"- model: {ANSWER}\n" in codex_harness._build_cursor_trace_summary(_jsonl(event), "")


def test_opencode():
    events = [
        {"type": "step_start", "sessionID": "s1", "part": {"type": "step-start"}},
        {"type": "text", "sessionID": "s1", "part": {"type": "text", "text": ANSWER}},
        {"type": "step_finish", "sessionID": "s1", "part": {"type": "step-finish", "reason": "stop"}},
    ]

    assert _parse_opencode_jsonl_events(_jsonl(*events)) == (ANSWER, [], "")
