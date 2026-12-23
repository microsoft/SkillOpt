"""Claude usage counts prompt-cache tokens as prompt tokens.

Claude results report ``input_tokens`` without the prompt tokens written to or
read from the cache, and Claude Code caches its system prompt when prompt
caching is on.
"""
from __future__ import annotations

import json
import sys
import types

from skillopt.model import claude_backend, codex_harness

USAGE = {
    "input_tokens": 4,
    "cache_creation_input_tokens": 6512,
    "cache_read_input_tokens": 14201,
    "output_tokens": 120,
    # Newer results also split cache writes by TTL. That is the same tokens
    # again, not extra input.
    "cache_creation": {"ephemeral_5m_input_tokens": 6512, "ephemeral_1h_input_tokens": 0},
}
EXPECTED = {"prompt_tokens": 20717, "completion_tokens": 120, "total_tokens": 20837}
ZERO = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _cli_result(*args, **kwargs):
    payload = {"type": "result", "result": "ok", "usage": USAGE}
    return types.SimpleNamespace(returncode=0, stdout=json.dumps(payload) + "\n", stderr="")


def test_claude_chat_counts_cached_prompt_tokens(monkeypatch) -> None:
    monkeypatch.setattr(claude_backend.subprocess, "run", _cli_result)

    _, _, usage = claude_backend._run_claude_print(
        system="system",
        prompt="prompt",
        model="",
        tools=None,
        tool_choice=None,
        return_message=False,
        timeout=10,
    )

    assert usage == EXPECTED


def test_claude_code_exec_cli_counts_cached_prompt_tokens(monkeypatch) -> None:
    monkeypatch.setattr(codex_harness.subprocess, "run", _cli_result)

    _, usage = codex_harness._run_claude_code_cli_chat_exec(
        system="sys",
        prompt="hi",
        model="claude-sonnet-4-6",
        timeout=10,
    )

    assert usage == EXPECTED


def test_claude_code_exec_sdk_counts_cached_prompt_tokens(monkeypatch) -> None:
    sdk = types.ModuleType("claude_agent_sdk")

    class _Options:
        def __init__(self, **kwargs):
            pass

    class _Client:
        def __init__(self, options):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def query(self, prompt):
            return None

        def receive_response(self):
            async def gen():
                yield types.SimpleNamespace(result="ok", content=None, usage=USAGE)

            return gen()

    sdk.ClaudeAgentOptions = _Options
    sdk.ClaudeSDKClient = _Client
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)

    _, usage = codex_harness._run_claude_code_sdk_chat_exec(
        system="sys",
        prompt="hi",
        model="claude-sonnet-4-6",
        timeout=10,
        schema=None,
    )

    assert usage == EXPECTED


def test_usage_without_cache_fields_is_counted_as_before() -> None:
    plain = {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
    for usage in (
        {"input_tokens": 2, "output_tokens": 3},
        {"input_tokens": 2, "cache_read_input_tokens": None, "output_tokens": 3},
        {"input_tokens": 2, "cache_read_input_tokens": "n/a", "output_tokens": 3},
        {"input_tokens": 2, "cache_read_input_tokens": float("inf"), "output_tokens": 3},
    ):
        assert claude_backend._usage_from_result({"usage": usage}) == plain
        assert codex_harness._claude_chat_usage_from_event({"usage": usage}) == plain
    sdk_usage = types.SimpleNamespace(input_tokens=2, output_tokens=3)
    assert codex_harness._claude_chat_usage_from_event(types.SimpleNamespace(usage=sdk_usage)) == plain
    for empty in (None, {}, {"usage": None}):
        assert claude_backend._usage_from_result(empty) == ZERO
        assert codex_harness._claude_chat_usage_from_event(empty) == ZERO
    assert codex_harness._claude_chat_usage_from_event(types.SimpleNamespace(usage=None)) == ZERO
