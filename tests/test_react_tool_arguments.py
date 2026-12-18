"""A tool call whose arguments are valid JSON but not an object ends no attempt.

``_react_loop`` read the tool arguments with ``json.loads`` and only handled
``JSONDecodeError``. Arguments such as ``["echo hello"]``, ``"echo hello"`` or
``null`` parse, and the next line called ``.get`` on them and raised
AttributeError. The rollout then recorded ``agent-error`` as the failure reason.
Such arguments are now treated like unparsable ones: an empty dict, and the
loop continues with a normal tool observation.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from skillopt.envs.spreadsheetbench import react_agent as ra


def _scripted_chat(replies):
    remaining = iter(replies)

    def fake_chat(**kwargs):
        content, tool_calls = next(remaining)
        return SimpleNamespace(content=content, tool_calls=tool_calls), None

    return fake_chat


def _bash_call(arguments):
    return [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": arguments}}]


@pytest.fixture
def recorded_commands(monkeypatch):
    """Replace the shell runner so the tests record commands and run nothing."""
    commands: list[str] = []

    def fake_run_bash(cmd, work_dir, timeout=60):
        commands.append(cmd)
        return "[fake shell output]"

    monkeypatch.setattr(ra, "_run_bash", fake_run_bash)
    return commands


@pytest.mark.parametrize("arguments", ['["echo hello"]', '"echo hello"', "null", "42"])
def test_non_object_arguments_do_not_end_the_loop(monkeypatch, tmp_path, recorded_commands, arguments):
    monkeypatch.setattr(
        ra,
        "chat_target_messages",
        _scripted_chat([("", _bash_call(arguments)), ("done", None)]),
    )

    result = ra._react_loop("system", "user", str(tmp_path), max_turns=3, max_output_tokens=100)

    assert result["n_turns"] == 1
    assert recorded_commands == [""]
    assert result["conversation"][-1]["type"] == "message"


def test_object_arguments_still_reach_the_shell(monkeypatch, tmp_path, recorded_commands):
    monkeypatch.setattr(
        ra,
        "chat_target_messages",
        _scripted_chat([("", _bash_call('{"cmd": "python -V"}')), ("done", None)]),
    )

    result = ra._react_loop("system", "user", str(tmp_path), max_turns=3, max_output_tokens=100)

    assert recorded_commands == ["python -V"]
    assert result["n_turns"] == 1


def test_unparsable_arguments_still_run_an_empty_command(monkeypatch, tmp_path, recorded_commands):
    monkeypatch.setattr(
        ra,
        "chat_target_messages",
        _scripted_chat([("", _bash_call("echo hello")), ("done", None)]),
    )

    ra._react_loop("system", "user", str(tmp_path), max_turns=3, max_output_tokens=100)

    assert recorded_commands == [""]
