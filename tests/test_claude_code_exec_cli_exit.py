"""A failed `claude -p` run must not become the target's answer.

In text mode the Claude Code CLI prints an error result to stdout (for example
"API Error: 529 ..." or "Execution error") and exits 1. The claude_code_exec
target returned that text as the final answer, so it was scored as a wrong
answer and fed to reflection as a model trajectory.
"""

from __future__ import annotations

import types

import pytest

from skillopt.model import backend_config, codex_harness

API_ERROR = 'API Error: 529 {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}'


@pytest.fixture
def cli_mode(monkeypatch):
    monkeypatch.setattr(backend_config, "CLAUDE_CODE_EXEC_USE_SDK", "cli")
    monkeypatch.setattr(backend_config, "CLAUDE_CODE_EXEC_PATH", "claude")
    monkeypatch.setattr(backend_config, "EXEC_EMPTY_RESPONSE_RETRIES", 1)


def _fake_claude(monkeypatch, *, returncode: int, stdout: str, stderr: str = "") -> list:
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(codex_harness.subprocess, "run", fake_run)
    return calls


def _work_dir(tmp_path) -> str:
    work_dir = tmp_path / "q1" / "claude_exec"
    work_dir.mkdir(parents=True)
    return str(work_dir)


def test_nonzero_exit_raises_instead_of_answering(tmp_path, monkeypatch, cli_mode):
    # An unrelated notice on stderr must not hide the error result on stdout.
    calls = _fake_claude(monkeypatch, returncode=1, stdout=API_ERROR + "\n", stderr="Plugin foo is not installed\n")
    work_dir = _work_dir(tmp_path)

    with pytest.raises(RuntimeError, match="exit code 1.*API Error: 529"):
        codex_harness.run_claude_code_exec(work_dir=work_dir, prompt="Answer.", model="", timeout=10)

    assert len(calls) == 1  # a failed run is not retried, as for codex and cursor
    raw = (tmp_path / "q1" / "claude_raw.txt").read_text(encoding="utf-8")
    assert "API Error: 529" in raw  # the trace is still kept for debugging


def test_failed_cli_keeps_the_earlier_sdk_attempt_in_the_trace(tmp_path, monkeypatch, cli_mode):
    monkeypatch.setattr(backend_config, "CLAUDE_CODE_EXEC_USE_SDK", "auto")

    def failing_sdk(**kwargs):
        raise RuntimeError("Credit balance is too low")

    monkeypatch.setattr(codex_harness, "_run_claude_code_sdk_exec", failing_sdk)
    _fake_claude(monkeypatch, returncode=1, stdout=API_ERROR + "\n")

    with pytest.raises(RuntimeError, match="API Error: 529"):
        codex_harness.run_claude_code_exec(work_dir=_work_dir(tmp_path), prompt="Answer.", model="", timeout=10)

    raw = (tmp_path / "q1" / "claude_raw.txt").read_text(encoding="utf-8")
    assert "Credit balance is too low" in raw
    assert "API Error: 529" in raw


def test_successful_run_is_unchanged(tmp_path, monkeypatch, cli_mode):
    _fake_claude(monkeypatch, returncode=0, stdout="<answer>42</answer>\n")

    response, _raw = codex_harness.run_claude_code_exec(
        work_dir=_work_dir(tmp_path), prompt="Answer.", model="", timeout=10
    )

    assert response == "<answer>42</answer>"
